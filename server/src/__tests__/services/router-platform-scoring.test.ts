import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import {
  refreshStatsCache, getRoutingScores, getPlatformStats,
  setMinReliabilityFloor, applyReliabilityFloor,
  routeRequest, setRoutingStrategy, setExploreEnabled,
} from '../../services/router.js';
import { speedScore } from '../../services/scoring.js';
import { endpointScopeForBaseUrl } from '../../lib/endpoint-scope.js';
import { getDb, initDb } from '../../db/index.js';
import { addToActiveChain } from '../helpers/chain.js';
import * as ratelimit from '../../services/ratelimit.js';

vi.mock('../../lib/crypto.js', async () => {
  const actual = await vi.importActual('../../lib/crypto.js');
  return { ...actual, decrypt: vi.fn(() => 'mocked-api-key') };
});

vi.mock('../../services/ratelimit.js', async () => {
  const actual = await vi.importActual('../../services/ratelimit.js');
  return {
    ...actual,
    canMakeRequest: vi.fn(() => true),
    canUseTokens: vi.fn(() => true),
    isOnCooldown: vi.fn(() => false),
  };
});

const ORIGINAL_DEV_MODE = process.env.DEV_MODE;
const ORIGINAL_NODE_ENV = process.env.NODE_ENV;

// Phase 1 (OpenLLM #307): RELIABILITY is pooled per PLATFORM, not per model.
// A model inherits its platform's failure history — including its siblings'
// failures — so one model's 429/5xx demotes the whole platform instead of
// each model re-learning it from a fresh Beta(1,1) prior. Speed stays
// per-model (see the 'speed stays per-model' test below).

function addModel(opts: {
  platform: string; modelId: string; name: string; priority: number; endpointScope?: string;
  intelligenceRank?: number; sizeLabel?: string;
}): number {
  const db = getDb();
  db.prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, monthly_token_budget, enabled, endpoint_scope)
    VALUES (?, ?, ?, ?, 5, ?, '~50M', 1, ?)
  `).run(opts.platform, opts.modelId, opts.name, opts.intelligenceRank ?? 3, opts.sizeLabel ?? 'Large', opts.endpointScope ?? '');
  const id = (db.prepare('SELECT id FROM models WHERE platform = ? AND model_id = ?')
    .get(opts.platform, opts.modelId) as { id: number }).id;
  db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, 1)')
    .run(id, opts.priority);
  addToActiveChain(id, opts.priority);
  return id;
}

function addKey(platform: string, baseUrl?: string): number {
  const db = getDb();
  const r = db.prepare(`
    INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled, base_url)
    VALUES (?, 'k', 'enc', 'iv', 'tag', 'healthy', 1, ?)
  `).run(platform, baseUrl ?? null);
  return Number(r.lastInsertRowid);
}

// Fresh rows (age 0 → decay weight 1) so the arithmetic is exact.
function addRequests(platform: string, modelId: string, opts: {
  count: number; status: string; keyId?: number | null; outTokens?: number; latencyMs?: number;
  ttfbMs?: number | null; error?: string | null; failureAttribution?: string | null;
}) {
  const ins = getDb().prepare(`
    INSERT INTO requests (platform, model_id, key_id, status, input_tokens, output_tokens, latency_ms, error, ttfb_ms, failure_attribution)
    VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
  `);
  for (let i = 0; i < opts.count; i++) {
    ins.run(platform, modelId, opts.keyId === undefined ? 1 : opts.keyId, opts.status, opts.outTokens ?? 0,
      opts.latencyMs ?? 0, opts.error ?? null, opts.ttfbMs ?? null, opts.failureAttribution ?? null);
  }
}

function pickCounts(runs: number): Record<string, number> {
  const counts: Record<string, number> = {};
  for (let i = 0; i < runs; i++) {
    const r = routeRequest(100);
    counts[r.modelId] = (counts[r.modelId] ?? 0) + 1;
  }
  return counts;
}

function scoreOf(modelId: string) {
  const { scores } = getRoutingScores();
  const s = scores.find(x => x.modelId === modelId);
  expect(s).toBeDefined();
  return s!;
}

describe('platform-level scoring (Phase 1, OpenLLM #307)', () => {
  beforeEach(() => {
    process.env.DEV_MODE = 'true';
    process.env.NODE_ENV = 'test';
    initDb(':memory:');
    getDb().exec('DELETE FROM fallback_config; DELETE FROM api_keys; DELETE FROM models; DELETE FROM requests;');
    vi.clearAllMocks();
    (ratelimit.canMakeRequest as any).mockReturnValue(true);
    (ratelimit.canUseTokens as any).mockReturnValue(true);
    (ratelimit.isOnCooldown as any).mockReturnValue(false);
  });

  afterEach(() => {
    if (ORIGINAL_DEV_MODE === undefined) delete process.env.DEV_MODE; else process.env.DEV_MODE = ORIGINAL_DEV_MODE;
    if (ORIGINAL_NODE_ENV === undefined) delete process.env.NODE_ENV; else process.env.NODE_ENV = ORIGINAL_NODE_ENV;
    setMinReliabilityFloor(null);
  });

  it('a model with no history inherits its platform reliability (not the 0.5 cold start)', () => {
    addModel({ platform: 'plat-a', modelId: 'a1', name: 'A1', priority: 1 });
    addModel({ platform: 'plat-a', modelId: 'a2', name: 'A2', priority: 2 });
    addRequests('plat-a', 'a1', { count: 10, status: 'success' });
    refreshStatsCache(getDb(), true);
    // Pooled 10 succ / 0 fail → expected (10+1)/(10+0+2) = 11/12 for BOTH.
    expect(scoreOf('a1').reliability).toBeCloseTo(11 / 12, 9);
    expect(scoreOf('a2').reliability).toBeCloseTo(11 / 12, 9);
    expect(scoreOf('a1').totalRequests).toBe(10);
    expect(scoreOf('a2').totalRequests).toBe(10);
  });

  it("one sibling's failures drag the healthy sibling down", () => {
    addModel({ platform: 'plat-b', modelId: 'b1', name: 'B1', priority: 1 });
    addModel({ platform: 'plat-b', modelId: 'b2', name: 'B2', priority: 2 });
    addModel({ platform: 'plat-c', modelId: 'c1', name: 'C1', priority: 3 });
    addRequests('plat-b', 'b1', { count: 10, status: 'success' });
    addRequests('plat-b', 'b2', { count: 10, status: 'error', error: 'boom' });
    addRequests('plat-c', 'c1', { count: 10, status: 'success' });
    refreshStatsCache(getDb(), true);
    // plat-b pooled 10/10 → (10+1)/(10+10+2) = 0.5 for both siblings.
    expect(scoreOf('b1').reliability).toBeCloseTo(0.5, 9);
    expect(scoreOf('b2').reliability).toBeCloseTo(0.5, 9);
    // plat-c pooled 10/0 → 11/12, and it sorts above both plat-b models.
    expect(scoreOf('c1').reliability).toBeCloseTo(11 / 12, 9);
    const { scores } = getRoutingScores();
    expect(scores[0].modelId).toBe('c1');
  });

  it('speed stays per-model: a model with no samples keeps the exploration prior', () => {
    // Deliberate (Phase 1): only reliability pools. Speed is a property of
    // the model — pooling it would erase the real 15s-vs-0.4s difference
    // between two models on one provider (fusion-chain-decision.test.ts pins
    // the 'fastest' preset picking the fast sibling).
    addModel({ platform: 'plat-d', modelId: 'd1', name: 'D1', priority: 1 });
    addModel({ platform: 'plat-d', modelId: 'd2', name: 'D2', priority: 2 });
    addRequests('plat-d', 'd1', { count: 5, status: 'success', outTokens: 100, latencyMs: 1000, ttfbMs: 100 });
    refreshStatsCache(getDb(), true);
    expect(scoreOf('d1').speed).toBeCloseTo(speedScore(100, 100), 9); // 100 tok/s, 100ms TTFB
    expect(scoreOf('d2').speed).toBeCloseTo(0.6, 9); // SPEED_PRIOR, no samples of its own
    expect(scoreOf('d2').speed).not.toBeCloseTo(scoreOf('d1').speed, 2);
  });

  it('key_scoped rows stay out of the platform books too (#2271)', () => {
    // Same failure definition as the per-model aggregate: a dead wallet says
    // nothing about the model OR the platform's other keys — that evidence
    // lives in the per-key aggregate. A platform with only key_scoped rows
    // has no effective observations at all.
    addModel({ platform: 'plat-e', modelId: 'e1', name: 'E1', priority: 1 });
    addRequests('plat-e', 'e1', {
      count: 2, status: 'error', error: 'API error 402: Payment required',
      failureAttribution: 'key_scoped',
    });
    refreshStatsCache(getDb(), true);
    expect(getPlatformStats('plat-e')).toBeUndefined();
    // Display reliability stays at the cold-start 0.5, not dragged down by key rows.
    expect(scoreOf('e1').reliability).toBeCloseTo(0.5, 9);
    expect(scoreOf('e1').totalRequests).toBe(0);
  });

  it('custom relays pool per endpoint scope, never across relays', () => {
    const keyA = addKey('custom', 'https://relay-a.example/v1');
    const keyB = addKey('custom', 'https://relay-b.example/v1');
    addModel({ platform: 'custom', modelId: 'm-a', name: 'MA', priority: 1, endpointScope: endpointScopeForBaseUrl('https://relay-a.example/v1') });
    addModel({ platform: 'custom', modelId: 'm-b', name: 'MB', priority: 2, endpointScope: endpointScopeForBaseUrl('https://relay-b.example/v1') });
    addRequests('custom', 'm-a', { count: 5, status: 'error', keyId: keyA, error: 'boom' });
    addRequests('custom', 'm-b', { count: 5, status: 'success', keyId: keyB });
    refreshStatsCache(getDb(), true);
    const scopeA = endpointScopeForBaseUrl('https://relay-a.example/v1');
    const scopeB = endpointScopeForBaseUrl('https://relay-b.example/v1');
    expect(getPlatformStats('custom', scopeA)?.failures).toBe(5);
    expect(getPlatformStats('custom', scopeA)?.successes).toBe(0);
    expect(getPlatformStats('custom', scopeB)?.successes).toBe(5);
    expect(getPlatformStats('custom', scopeB)?.failures).toBe(0);
    // The relay-B model keeps its healthy reliability; relay-A's failures do not leak.
    expect(scoreOf('m-b').reliability).toBeCloseTo(6 / 7, 9);
    expect(scoreOf('m-a').reliability).toBeCloseTo(1 / 7, 9);
  });

  it('an unmeasured platform scores like a cold model used to (Beta(1,1) prior)', () => {
    addModel({ platform: 'plat-f', modelId: 'f1', name: 'F1', priority: 1 });
    refreshStatsCache(getDb(), true);
    expect(getPlatformStats('plat-f')).toBeUndefined();
    expect(scoreOf('f1').reliability).toBeCloseTo(0.5, 9);
    expect(scoreOf('f1').totalRequests).toBe(0);
  });

  it('reliability floor judges the platform, but never-tried models are always kept', () => {
    // P1-1: the floor judges platforms, but a model with no observations of
    // its own is exempt — otherwise a bad platform could never rehabilitate
    // through a new model, and exploration (which filters per-model, after
    // the floor) would never see it.
    addModel({ platform: 'plat-g', modelId: 'g1', name: 'G1', priority: 1 });
    addModel({ platform: 'plat-g', modelId: 'g2', name: 'G2', priority: 2 });
    addModel({ platform: 'plat-g', modelId: 'g3', name: 'G3', priority: 3 });
    addModel({ platform: 'plat-h', modelId: 'h1', name: 'H1', priority: 4 });
    addModel({ platform: 'plat-i', modelId: 'i1', name: 'I1', priority: 5 });
    addRequests('plat-g', 'g1', { count: 10, status: 'error', error: 'boom' });
    // g2 has no history of its own → exempt, even though its platform is 0/16.
    addRequests('plat-g', 'g3', { count: 6, status: 'error', error: 'boom' });
    addRequests('plat-h', 'h1', { count: 10, status: 'success' });
    addRequests('plat-i', 'i1', { count: 2, status: 'error', error: 'boom' }); // under-observed
    setMinReliabilityFloor(0.6);
    refreshStatsCache(getDb(), true);
    const chain = [
      { platform: 'plat-g', model_id: 'g1', endpoint_scope: '' },
      { platform: 'plat-g', model_id: 'g2', endpoint_scope: '' },
      { platform: 'plat-g', model_id: 'g3', endpoint_scope: '' },
      { platform: 'plat-h', model_id: 'h1', endpoint_scope: '' },
      { platform: 'plat-i', model_id: 'i1', endpoint_scope: '' },
    ] as any[];
    const survivors = applyReliabilityFloor(chain).map(e => e.model_id);
    expect(survivors).not.toContain('g1'); // observed, platform 0/16 below floor
    expect(survivors).toContain('g2'); // never tried → exempt
    expect(survivors).not.toContain('g3'); // observed, same bad platform
    expect(survivors).toContain('h1');
    expect(survivors).toContain('i1'); // under-observed → never dropped
  });

  it('sampled routing (the live path) orders the healthy platform first', () => {
    // P1-3a: the earlier tests only assert the display path (sampled=false).
    // This one drives routeRequest, where reliability is Thompson-sampled.
    // Real provider names: routeRequest rejects unknown platforms.
    addModel({ platform: 'groq', modelId: 'j1', name: 'J1', priority: 1 });
    addModel({ platform: 'google', modelId: 'k1', name: 'K1', priority: 2 });
    addKey('groq');
    addKey('google');
    addRequests('groq', 'j1', { count: 40, status: 'error', error: 'boom' });
    addRequests('google', 'k1', { count: 40, status: 'success' });
    setRoutingStrategy('balanced');
    refreshStatsCache(getDb(), true);
    const counts = pickCounts(300);
    expect(counts['k1'] ?? 0).toBeGreaterThan((counts['j1'] ?? 0) * 3);
  });

  it('a new model on a well-measured platform is still an exploration candidate', () => {
    // P1-3b: exploration filters per-model, not per-platform. The new model
    // loses every ordinary draw (Small tier, rank 1000, vs the measured
    // Frontier model on the same healthy platform), so any pick it gets must
    // come from the ~10% exploration draws.
    setExploreEnabled(true);
    addModel({ platform: 'groq', modelId: 'l-old', name: 'LOld', priority: 1, intelligenceRank: 1, sizeLabel: 'Frontier' });
    addModel({ platform: 'groq', modelId: 'l-new', name: 'LNew', priority: 2, intelligenceRank: 1000, sizeLabel: 'Small' });
    addKey('groq');
    addRequests('groq', 'l-old', { count: 500, status: 'success' });
    setRoutingStrategy('balanced');
    refreshStatsCache(getDb(), true);
    const counts = pickCounts(2000);
    expect(counts['l-new'] ?? 0).toBeGreaterThan(100); // ~10% explore draws
    expect(counts['l-old'] ?? 0).toBeGreaterThan(1000);
  }, 15_000);

  it('failures pool across models on the same custom relay', () => {
    // P1-3c, positive pooling (the earlier custom test only proved isolation).
    const scopeA = endpointScopeForBaseUrl('https://relay-a.example/v1');
    const keyA1 = addKey('custom', 'https://relay-a.example/v1');
    const keyA2 = addKey('custom', 'https://relay-a.example/v1');
    addModel({ platform: 'custom', modelId: 'm-a1', name: 'MA1', priority: 1, endpointScope: scopeA });
    addModel({ platform: 'custom', modelId: 'm-a2', name: 'MA2', priority: 2, endpointScope: scopeA });
    addRequests('custom', 'm-a1', { count: 5, status: 'error', keyId: keyA1, error: 'boom' });
    addRequests('custom', 'm-a2', { count: 1, status: 'success', keyId: keyA2 });
    refreshStatsCache(getDb(), true);
    expect(getPlatformStats('custom', scopeA)?.failures).toBe(5);
    // Both siblings share the pooled 1/5 → (1+1)/(1+5+2) = 0.25.
    expect(scoreOf('m-a1').reliability).toBeCloseTo(0.25, 9);
    expect(scoreOf('m-a2').reliability).toBeCloseTo(0.25, 9);
  });

  it('rows from a deleted or missing key land in the unscoped custom bucket', () => {
    // P1-3c: a row whose key is gone (or was never recorded) has no scope, so
    // it must not pollute a scoped relay's pool.
    const scopeA = endpointScopeForBaseUrl('https://relay-a.example/v1');
    addModel({ platform: 'custom', modelId: 'm-a', name: 'MA', priority: 1, endpointScope: scopeA });
    addRequests('custom', 'm-a', { count: 3, status: 'error', keyId: 99999, error: 'boom' });
    addRequests('custom', 'm-a', { count: 1, status: 'error', keyId: null, error: 'boom' });
    refreshStatsCache(getDb(), true);
    expect(getPlatformStats('custom')?.failures).toBe(4);
    expect(getPlatformStats('custom', scopeA)).toBeUndefined();
  });
});

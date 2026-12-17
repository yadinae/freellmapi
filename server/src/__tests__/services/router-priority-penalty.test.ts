import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import {
  routeRequest, refreshStatsCache, setRoutingStrategy,
  recordRateLimitHit, recordSuccess, getAllPenalties,
} from '../../services/router.js';
import { getDb, initDb } from '../../db/index.js';
import { addToActiveChain } from '../helpers/chain.js';

vi.mock('../../services/ratelimit.js', async () => {
  const actual = await vi.importActual('../../services/ratelimit.js');
  return {
    ...actual,
    canMakeRequest: vi.fn(() => true),
    canUseTokens: vi.fn(() => true),
    isOnCooldown: vi.fn(() => false),
  };
});

vi.mock('../../lib/crypto.js', async () => {
  const actual = await vi.importActual('../../lib/crypto.js');
  return { ...actual, decrypt: vi.fn(() => 'mocked-api-key') };
});

const ORIGINAL_DEV_MODE = process.env.DEV_MODE;
const ORIGINAL_NODE_ENV = process.env.NODE_ENV;

// Track every model we penalize so afterEach can drain it: the penalty map is
// module-level state that outlives the in-memory db, and ids restart at 1 for
// each fresh db — a leaked penalty would land on an unrelated model next test.
const penalized: number[] = [];

function penalize(modelDbId: number, hits: number) {
  for (let i = 0; i < hits; i++) recordRateLimitHit(modelDbId);
  penalized.push(modelDbId);
}

function addModel(opts: { platform: string; modelId: string; priority: number }): number {
  const db = getDb();
  db.prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, monthly_token_budget, enabled, supports_vision, supports_tools)
    VALUES (?, ?, ?, 3, 1, 'Large', '~50M', 1, 0, 1)
  `).run(opts.platform, opts.modelId, opts.modelId.toUpperCase());
  const id = (db.prepare('SELECT id FROM models WHERE platform = ? AND model_id = ?')
    .get(opts.platform, opts.modelId) as { id: number }).id;
  db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, 1)').run(id, opts.priority);
  addToActiveChain(id, opts.priority);
  db.prepare(`
    INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
    VALUES (?, 'k', 'enc', 'iv', 'tag', 'healthy', 1)
  `).run(opts.platform);
  return id;
}

// Phase 7: priority (manual) mode is strictly the operator's stored order.
// The 429/failure penalty used to reorder the chain (dense-ranked, capped at
// 10 positions) — which could never reorder chains spaced wider than that,
// so a 429-ing model stayed pinned at the head while the panel claimed a
// demotion. The penalty is now recorded but NOT applied to priority ordering:
// OpenLLM manual walks the chain top to bottom, and a penalized model stays
// where the operator put it until cooldown skips the whole row.
describe('priority-mode routing ignores the penalty (Phase 7)', () => {
  beforeEach(() => {
    process.env.DEV_MODE = 'true';
    process.env.NODE_ENV = 'test';
    initDb(':memory:');
    getDb().exec('DELETE FROM fallback_config; DELETE FROM api_keys; DELETE FROM models; DELETE FROM requests;');
    vi.clearAllMocks();
    setRoutingStrategy('priority');
  });

  afterEach(() => {
    // MAX_PENALTY is 10 and recordSuccess decrements by 1, so 12 drains any entry.
    for (const id of penalized) for (let i = 0; i < 12; i++) recordSuccess(id);
    penalized.length = 0;
    if (ORIGINAL_DEV_MODE === undefined) delete process.env.DEV_MODE; else process.env.DEV_MODE = ORIGINAL_DEV_MODE;
    if (ORIGINAL_NODE_ENV === undefined) delete process.env.NODE_ENV; else process.env.NODE_ENV = ORIGINAL_NODE_ENV;
  });

  // The old behavior demoted the head model here (rank 1 + 3 = 4, behind b's
  // 2). Phase 7: the penalty no longer moves anything in priority mode — the
  // model stays at the head until cooldown skips the whole row.
  it('keeps a penalized model at the head even when priorities are spaced 10/20/30', () => {
    const a = addModel({ platform: 'google', modelId: 'a', priority: 10 });
    addModel({ platform: 'groq', modelId: 'b', priority: 20 });
    addModel({ platform: 'cerebras', modelId: 'c', priority: 30 });
    refreshStatsCache(getDb(), true);

    expect(routeRequest(100).modelId).toBe('a');

    // One 429 costs PENALTY_PER_429 = 3 positions in the books — and the
    // books still record it (bandit modes and the panel read it) — but the
    // priority walk ignores it.
    penalize(a, 1);
    expect(getAllPenalties().find(p => p.modelDbId === a)?.penalty).toBe(3);
    expect(routeRequest(100).modelId).toBe('a');
  });

  it('keeps a penalized model at the head when the enabled subset leaves holes in the sequence', () => {
    // The realistic shape: the catalog was numbered 1..N densely, then most
    // models were switched off, leaving the survivors far apart.
    const a = addModel({ platform: 'google', modelId: 'a', priority: 3 });
    addModel({ platform: 'groq', modelId: 'b', priority: 87 });
    refreshStatsCache(getDb(), true);

    expect(routeRequest(100).modelId).toBe('a');
    penalize(a, 1);
    expect(routeRequest(100).modelId).toBe('a');
  });

  it('leaves an unpenalized chain in exactly the order the user arranged', () => {
    addModel({ platform: 'google', modelId: 'a', priority: 30 });
    addModel({ platform: 'groq', modelId: 'b', priority: 10 });
    addModel({ platform: 'cerebras', modelId: 'c', priority: 20 });
    refreshStatsCache(getDb(), true);

    expect(routeRequest(100).modelId).toBe('b');
  });

  it('keeps a penalized model first on a dense chain too', () => {
    const a = addModel({ platform: 'google', modelId: 'a', priority: 1 });
    addModel({ platform: 'groq', modelId: 'b', priority: 2 });
    refreshStatsCache(getDb(), true);

    expect(routeRequest(100).modelId).toBe('a');
    penalize(a, 1);
    expect(routeRequest(100).modelId).toBe('a');
  });

  it('ignores penalties on every model: the stored order wins', () => {
    const a = addModel({ platform: 'google', modelId: 'a', priority: 10 });
    const b = addModel({ platform: 'groq', modelId: 'b', priority: 20 });
    addModel({ platform: 'cerebras', modelId: 'c', priority: 30 });
    refreshStatsCache(getDb(), true);

    penalize(a, 1);  // rank 1 + 3 = 4 in the books
    penalize(b, 3);  // rank 2 + 9 = 11 in the books
    // c is unpenalized — under the old rule it would win. Phase 7: a stays.
    expect(routeRequest(100).modelId).toBe('a');
  });
});

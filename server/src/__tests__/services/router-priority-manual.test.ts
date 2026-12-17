import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import {
  routeRequest, refreshStatsCache, setRoutingStrategy,
} from '../../services/router.js';
import { toolCapabilityKey, noteToolRejection, resetToolCapability } from '../../lib/tool-capability.js';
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

function addModel(opts: { platform: string; modelId: string; priority: number; contextWindow?: number }): number {
  const db = getDb();
  db.prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, monthly_token_budget, enabled, supports_vision, supports_tools, context_window)
    VALUES (?, ?, ?, 3, 1, 'Large', '~50M', 1, 0, 1, ?)
  `).run(opts.platform, opts.modelId, opts.modelId.toUpperCase(), opts.contextWindow ?? null);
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

function benchForTools(platform: string, modelId: string): void {
  const key = toolCapabilityKey(platform, modelId, '');
  for (let i = 0; i < 3; i++) noteToolRejection(key);
}

function routeErrorDiagnostics(fn: () => unknown): string[] {
  try {
    fn();
  } catch (err: any) {
    return (err?.diagnostics ?? []) as string[];
  }
  throw new Error('expected routeRequest to throw');
}

// Phase 7: in priority (manual) mode the margin/tool deferrals become skips —
// the manual walk never reorders, so a deferred row would still be tried
// before the next hop. Balanced mode keeps the old defer-to-the-back behavior.
describe('priority-mode margin/tool skips (Phase 7)', () => {
  beforeEach(() => {
    process.env.DEV_MODE = 'true';
    process.env.NODE_ENV = 'test';
    initDb(':memory:');
    getDb().exec('DELETE FROM fallback_config; DELETE FROM api_keys; DELETE FROM models; DELETE FROM requests;');
    vi.clearAllMocks();
    resetToolCapability();
  });

  afterEach(() => {
    resetToolCapability();
    if (ORIGINAL_DEV_MODE === undefined) delete process.env.DEV_MODE; else process.env.DEV_MODE = ORIGINAL_DEV_MODE;
    if (ORIGINAL_NODE_ENV === undefined) delete process.env.NODE_ENV; else process.env.NODE_ENV = ORIGINAL_NODE_ENV;
  });

  it('carries the resolved strategy on the returned route', () => {
    addModel({ platform: 'google', modelId: 'a', priority: 1 });
    refreshStatsCache(getDb(), true);
    setRoutingStrategy('priority');
    expect(routeRequest(100).strategy).toBe('priority');
    setRoutingStrategy('balanced');
    expect(routeRequest(100).strategy).toBe('balanced');
  });

  it('skips a margin-violating model in priority mode but still serves it in balanced mode', () => {
    // 7000 estimated tokens against an 8192 window: raw fits (7000 <= 8192)
    // so the hard context-strict skip does not fire, but the 1.25x safety
    // margin fails (7000 * 1.25 = 8750 > 8192).
    addModel({ platform: 'google', modelId: 'small', priority: 1, contextWindow: 8192 });
    refreshStatsCache(getDb(), true);

    setRoutingStrategy('balanced');
    expect(routeRequest(7000).modelId).toBe('small');

    setRoutingStrategy('priority');
    const diag = routeErrorDiagnostics(() => routeRequest(7000));
    expect(diag.join('\n')).toContain('below the safety margin, skipped in priority mode');
  });

  it('walks past a margin-violating head model to the next row in priority mode', () => {
    addModel({ platform: 'google', modelId: 'small', priority: 1, contextWindow: 8192 });
    addModel({ platform: 'groq', modelId: 'large', priority: 2, contextWindow: 131072 });
    refreshStatsCache(getDb(), true);

    setRoutingStrategy('priority');
    expect(routeRequest(7000).modelId).toBe('large');
  });

  it('an explicit pin is exempt from the priority margin skip', () => {
    const small = addModel({ platform: 'google', modelId: 'small', priority: 1, contextWindow: 8192 });
    refreshStatsCache(getDb(), true);

    setRoutingStrategy('priority');
    // preferredModelDbId = the pin: the margin is a soft preference, and the
    // client named that model.
    expect(routeRequest(7000, undefined, small).modelId).toBe('small');
  });

  it('skips a tool-benched model in priority mode but still serves it in balanced mode', () => {
    addModel({ platform: 'google', modelId: 'benched', priority: 1, contextWindow: 131072 });
    benchForTools('google', 'benched');
    refreshStatsCache(getDb(), true);

    setRoutingStrategy('balanced');
    expect(routeRequest(100, undefined, undefined, false, true).modelId).toBe('benched');

    setRoutingStrategy('priority');
    const diag = routeErrorDiagnostics(() => routeRequest(100, undefined, undefined, false, true));
    expect(diag.join('\n')).toContain('tool-benched, skipped in priority mode');
  });

  it('walks past a tool-benched head model to the next row in priority mode', () => {
    addModel({ platform: 'google', modelId: 'benched', priority: 1, contextWindow: 131072 });
    addModel({ platform: 'groq', modelId: 'clean', priority: 2, contextWindow: 131072 });
    benchForTools('google', 'benched');
    refreshStatsCache(getDb(), true);

    setRoutingStrategy('priority');
    expect(routeRequest(100, undefined, undefined, false, true).modelId).toBe('clean');
  });
});

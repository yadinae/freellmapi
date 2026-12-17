import { describe, it, expect, beforeAll } from 'vitest';
import { initDb, getDb } from '../../db/index.js';
import {
  DOCUMENTED_CONTEXT_WINDOWS,
  documentedContextWindow,
} from '../../lib/documented-context-windows.js';
import { runDocumentedContextWindowBackfill } from '../../services/documented-context-window-backfill.js';
import { runContextWindowSourceBackfill } from '../../services/context-window-source-backfill.js';
import { applyCatalog } from '../../services/catalog-sync.js';

describe('documentedContextWindow table', () => {
  it('carries the 87 high/medium-confidence rows from OpenLLM #304/#329', () => {
    expect(DOCUMENTED_CONTEXT_WINDOWS.length).toBe(87);
    const byPlatform = new Map<string, number>();
    for (const e of DOCUMENTED_CONTEXT_WINDOWS) {
      byPlatform.set(e.platform, (byPlatform.get(e.platform) ?? 0) + 1);
    }
    expect(byPlatform.get('nvidia')).toBe(21);
    expect(byPlatform.get('google')).toBe(19);
    expect(byPlatform.get('anthropic')).toBe(12);
    expect(byPlatform.get('cloudflare')).toBe(24);
    expect(byPlatform.get('aihorde')).toBe(1);
    expect(byPlatform.get('radeon')).toBe(10);
  });

  it('matches exactly on (platform, model id), lower-cased', () => {
    expect(documentedContextWindow('nvidia', 'z-ai/glm-5.3-flash')).toBe(1048576);
    expect(documentedContextWindow('NVIDIA', 'Z-AI/GLM-5.3-Flash')).toBe(1048576);
    // Same id on another platform is a different deployment: no match.
    expect(documentedContextWindow('groq', 'z-ai/glm-5.3-flash')).toBeUndefined();
    expect(documentedContextWindow('nvidia', 'z-ai/glm-5.3-flash-free')).toBeUndefined();
  });
});

describe('runDocumentedContextWindowBackfill', () => {
  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    // initDb seeds the baseline catalog; clear it so the scope counts are
    // exactly the rows this test inserts.
    // FKs point at models (fallback_config, profile_models): switch them
    // off for the clear, then back on.
    getDb().prepare('PRAGMA foreign_keys = OFF').run();
    getDb().prepare('DELETE FROM models').run();
    getDb().prepare('PRAGMA foreign_keys = ON').run();
  });

  function insertModel(platform: string, modelId: string, contextWindow: number | null, source: string | null = null): number {
    const info = getDb().prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source)
       VALUES (?, ?, 'M', 50, 50, ?, ?)`,
    ).run(platform, modelId, contextWindow, source);
    return info.lastInsertRowid as number;
  }
  const rowOf = (id: number) =>
    getDb().prepare('SELECT context_window, context_window_source FROM models WHERE id = ?').get(id) as {
      context_window: number | null;
      context_window_source: string | null;
    };

  it('dryRun counts and lists repairs without writing', () => {
    const nullRow = insertModel('nvidia', 'minimaxai/minimax-m3.1-flash', null);
    const stampRow = insertModel('cloudflare', '@cf/openai/gpt-oss-120b', 131072);
    const correctRow = insertModel('cloudflare', '@cf/meta/llama-guard-3-8b', 131072);
    const learnedRow = insertModel('cloudflare', '@cf/qwen/qwen3.8-27b', 24000, 'error-exact');
    insertModel('groq', 'not-in-table', null);
    // A row whose source is outside the known three values must not be
    // counted: the UPDATE predicate (source IS NULL OR 'documented')
    // would never write it, so counting it would make total > updated
    // with no error (review R1 P2-1).
    insertModel('nvidia', 'stepfun-ai/step-5-preview', 999999, 'weird-source');
    // A stored value that is neither NULL nor a known platform stamp
    // may be a live measurement learned before provenance tracking
    // (source NULL cannot tell it apart): never repaired, even though
    // the table disagrees (review R2 P0).
    const nonStampRow = insertModel('cloudflare', '@cf/google/gemma-4-26b-a4b-it', 262144);
    // Google 32768 is NOT a platform stamp (review R2 P1): a google
    // gemma row stored at 32768 is not a repair candidate either.
    const googleRow = insertModel('google', 'gemma-4-26b-a4b-it', 32768);

    const result = runDocumentedContextWindowBackfill({ dryRun: true });
    expect(result.dryRun).toBe(true);
    expect(result.total).toBe(2);
    expect(result.updated).toBe(0);
    expect(result.samples).toEqual([
      expect.objectContaining({ platform: 'nvidia', modelId: 'minimaxai/minimax-m3.1-flash', from: null, to: 1048576 }),
      expect.objectContaining({ platform: 'cloudflare', modelId: '@cf/openai/gpt-oss-120b', from: 131072, to: 128000 }),
    ]);
    // Nothing written: the NULL row is still NULL, the stamp still stands,
    // and the error-learned row was never in scope.
    expect(rowOf(nullRow).context_window).toBeNull();
    expect(rowOf(stampRow).context_window).toBe(131072);
    expect(rowOf(correctRow).context_window).toBe(131072);
    expect(rowOf(learnedRow)).toEqual({ context_window: 24000, context_window_source: 'error-exact' });
    expect(rowOf(nonStampRow)).toEqual({ context_window: 262144, context_window_source: null });
    expect(rowOf(googleRow)).toEqual({ context_window: 32768, context_window_source: null });
  });

  it('apply writes window + documented source, and a re-run finds an empty scope', () => {
    const result = runDocumentedContextWindowBackfill({ dryRun: false });
    expect(result.total).toBe(2);
    expect(result.updated).toBe(2);
    // The non-stamp row (cloudflare gemma-4-26b at 262144) is not a
    // repair candidate: it keeps its stored value and NULL source.
    const nonStamp = getDb().prepare(
      'SELECT context_window, context_window_source FROM models WHERE platform = ? AND model_id = ?',
    ).get('cloudflare', '@cf/google/gemma-4-26b-a4b-it') as {
      context_window: number | null;
      context_window_source: string | null;
    };
    expect(nonStamp).toEqual({ context_window: 262144, context_window_source: null });
    // Same for the google gemma row at 32768 (not a stamp).
    const google = getDb().prepare(
      'SELECT context_window, context_window_source FROM models WHERE platform = ? AND model_id = ?',
    ).get('google', 'gemma-4-26b-a4b-it') as {
      context_window: number | null;
      context_window_source: string | null;
    };
    expect(google).toEqual({ context_window: 32768, context_window_source: null });
    const again = runDocumentedContextWindowBackfill({ dryRun: true });
    expect(again.total).toBe(0);
    expect(again.updated).toBe(0);
  });
});

describe('runContextWindowSourceBackfill', () => {
  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    // initDb seeds the baseline catalog; clear it so the scope counts are
    // exactly the rows this test inserts.
    // FKs point at models (fallback_config, profile_models): switch them
    // off for the clear, then back on.
    getDb().prepare('PRAGMA foreign_keys = OFF').run();
    getDb().prepare('DELETE FROM models').run();
    getDb().prepare('PRAGMA foreign_keys = ON').run();
    const db = getDb();
    const insert = db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source)
       VALUES (?, ?, 'M', 50, 50, ?, ?)`,
    );
    // Not in the documented table at all: provenance unknown, stays NULL.
    insert.run('groq', 'legacy-a', 8192, null);
    insert.run('groq', 'legacy-b', null, null);
    // Already at its documented value (llama-guard-3-8b is 131072): the
    // only row this backfill may honestly label 'documented'.
    insert.run('cloudflare', '@cf/meta/llama-guard-3-8b', 131072, null);
    // Looks exactly like a pre-provenance error-learned row (stored
    // 24000, source NULL, documented 262144): stamping it 'documented'
    // would strip the sync/backfill protection from a live measurement
    // (review R1 P0-2). It must stay NULL.
    insert.run('cloudflare', '@cf/qwen/qwen3.8-27b', 24000, null);
    insert.run('groq', 'learned-c', 24000, 'error-exact');
  });

  it('dryRun counts only rows whose stored window equals the documented value', () => {
    const result = runContextWindowSourceBackfill({ dryRun: true });
    expect(result.total).toBe(1);
    expect(result.updated).toBe(0);
    expect(result.samples).toEqual([
      { platform: 'cloudflare', modelId: '@cf/meta/llama-guard-3-8b', contextWindow: 131072, from: null, to: 'documented' },
    ]);
  });

  it('apply stamps only the matching row and leaves windows untouched', () => {
    const result = runContextWindowSourceBackfill({ dryRun: false });
    expect(result.updated).toBe(1);
    const db = getDb();
    const rows = db.prepare('SELECT model_id, context_window, context_window_source FROM models ORDER BY model_id').all() as {
      model_id: string;
      context_window: number | null;
      context_window_source: string | null;
    }[];
    expect(rows).toEqual([
      { model_id: '@cf/meta/llama-guard-3-8b', context_window: 131072, context_window_source: 'documented' },
      { model_id: '@cf/qwen/qwen3.8-27b', context_window: 24000, context_window_source: null },
      { model_id: 'learned-c', context_window: 24000, context_window_source: 'error-exact' },
      { model_id: 'legacy-a', context_window: 8192, context_window_source: null },
      { model_id: 'legacy-b', context_window: null, context_window_source: null },
    ]);
    expect(runContextWindowSourceBackfill({ dryRun: true }).total).toBe(0);
  });
});

describe('catalog sync keeps documented values (sync-fill)', () => {
  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    // initDb seeds the baseline catalog; clear it so the sync test starts
    // from exactly the row it inserts.
    // FKs point at models (fallback_config, profile_models): switch them
    // off for the clear, then back on.
    getDb().prepare('PRAGMA foreign_keys = OFF').run();
    getDb().prepare('DELETE FROM models').run();
    getDb().prepare('PRAGMA foreign_keys = ON').run();
  });

  type AnyCatalog = Parameters<typeof applyCatalog>[1];

  function syncOne(
    platform: string,
    modelId: string,
    feedWindow: number | null,
    storedWindow: number | null,
    storedSource: string | null,
  ): { context_window: number | null; context_window_source: string | null } {
    const db = getDb();
    // Tests in this describe share one in-memory DB; a previous test's
    // row for the same (platform, model_id) survives its own sync (it
    // was in that catalog, so the prune kept it). Reset it in place
    // instead of re-inserting — a DELETE would trip the
    // fallback_config / profile_models FKs.
    const existing = db.prepare(
      'SELECT id FROM models WHERE platform = ? AND model_id = ?',
    ).get(platform, modelId) as { id: number } | undefined;
    if (existing) {
      db.prepare(
        `UPDATE models SET context_window = ?, context_window_source = ?, enabled = 1, source = 'catalog' WHERE id = ?`,
      ).run(storedWindow, storedSource, existing.id);
    } else {
      db.prepare(
        `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source, enabled, source)
         VALUES (?, ?, 'M', 50, 50, ?, ?, 1, 'catalog')`,
      ).run(platform, modelId, storedWindow, storedSource);
    }
    const catalog: AnyCatalog = {
      version: '2099.01.01',
      generatedAt: new Date().toISOString(),
      tier: 'live',
      models: [
        {
          platform,
          modelId,
          displayName: 'M',
          intelligenceRank: 50,
          speedRank: 50,
          sizeLabel: 'Large',
          limits: { rpm: null, rpd: null, tpm: null, tpd: null },
          monthlyTokenBudget: '~1M',
          contextWindow: feedWindow,
          enabled: true,
          supportsVision: false,
          supportsTools: false,
        },
      ],
      quirks: [],
    };
    applyCatalog(db, catalog);
    return db.prepare(
      'SELECT context_window, context_window_source FROM models WHERE platform = ? AND model_id = ?',
    ).get(platform, modelId) as { context_window: number | null; context_window_source: string | null };
  }

  it('does not let the feed platform stamp overwrite a documented value', () => {
    const row = syncOne('cloudflare', '@cf/openai/gpt-oss-120b', 131072, 131072, null);
    expect(row.context_window).toBe(128000);
  });

  it('never overwrites a window learned from a provider error (review R1 P0-1)', () => {
    // Learned 24000 from a real rejection; the feed still says 131072.
    // The old code wrote the feed value back while leaving the source
    // 'error-exact' — a self-contradictory row the backfill would then
    // skip forever.
    const row = syncOne('cloudflare', '@cf/qwen/qwq-32b', 131072, 24000, 'error-exact');
    expect(row).toEqual({ context_window: 24000, context_window_source: 'error-exact' });
  });

  it('keeps an error-learned NULL window NULL through the sync (review R3 P2-1)', () => {
    // A NULL window with an error source must never be filled from the
    // feed: the row would claim a measurement it does not hold.
    const row = syncOne('cloudflare', '@cf/qwen/qwq-32b', 131072, null, 'error-exact');
    expect(row).toEqual({ context_window: null, context_window_source: 'error-exact' });
  });

  it('keeps an adapter-reported feed value over the documented table (review R1 P1-1)', () => {
    // Feed 100000 is neither NULL nor the cloudflare stamp (131072):
    // it is treated as adapter-reported and wins over documented 128000.
    const row = syncOne('cloudflare', '@cf/openai/gpt-oss-120b', 100000, 131072, null);
    expect(row.context_window).toBe(100000);
  });

  it('fills a missing window from the documented table when the feed is NULL', () => {
    const row = syncOne('cloudflare', '@cf/openai/gpt-oss-120b', null, null, null);
    expect(row.context_window).toBe(128000);
  });

  it('never overwrites a pre-provenance row through the sync (review R2 P0)', () => {
    // Stored 24000 with source NULL may be a window a provider error
    // taught us before the column existed. The feed still says
    // 131072 — the sync must keep the stored value, not the feed's.
    const row = syncOne('cloudflare', '@cf/qwen/qwen3.8-27b', 131072, 24000, null);
    expect(row).toEqual({ context_window: 24000, context_window_source: null });
  });

  it('keeps a non-stamp stored value when the feed is NULL', () => {
    const row = syncOne('cloudflare', '@cf/openai/gpt-oss-120b', null, 100000, null);
    expect(row).toEqual({ context_window: 100000, context_window_source: null });
  });

  it('does not treat google 32768 as a stamp (review R2 P1)', () => {
    // 32768 is a generic value across 9 platforms, not a google
    // platform stamp: the row keeps its stored value.
    const row = syncOne('google', 'gemma-4-26b-a4b-it', 32768, 32768, null);
    expect(row).toEqual({ context_window: 32768, context_window_source: null });
    // A google gap is still filled from the table when the feed is NULL.
    const gap = syncOne('google', 'gemini-flash-latest', null, null, null);
    expect(gap.context_window).toBe(1048576);
  });
});

describe('backfill order + sync preserves pre-provenance measurements (review R2 P0)', () => {
  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    getDb().prepare('PRAGMA foreign_keys = OFF').run();
    getDb().prepare('DELETE FROM models').run();
    getDb().prepare('PRAGMA foreign_keys = ON').run();
    const insert = getDb().prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source, enabled, source)
       VALUES (?, ?, 'M', 50, 50, ?, ?, 1, 'catalog')`,
    );
    // Pre-provenance error-learned row: stored 24000, source NULL.
    insert.run('cloudflare', '@cf/qwen/qwen3.8-27b', 24000, null);
    // Genuine platform stamp.
    insert.run('cloudflare', '@cf/openai/gpt-oss-120b', 131072, null);
    // Gap.
    insert.run('nvidia', 'minimaxai/minimax-m3.1-flash', null, null);
    // Already at its documented value with source NULL: the documented
    // backfill skips it (from == to), and the source backfill's job is
    // to stamp it 'documented' (review R3 P2-4).
    insert.run('nvidia', 'z-ai/glm-5.3-flash', 1048576, null);
  });

  const rowOf = (platform: string, modelId: string) =>
    getDb().prepare(
      'SELECT context_window, context_window_source FROM models WHERE platform = ? AND model_id = ?',
    ).get(platform, modelId) as { context_window: number | null; context_window_source: string | null };

  it('documented backfill, then source backfill, then sync — the 24000 row survives all three', () => {
    const backfill = runDocumentedContextWindowBackfill({ dryRun: false });
    // Only the stamp and the gap are repairs; the 24000 row is not.
    expect(backfill.total).toBe(2);
    expect(backfill.updated).toBe(2);
    expect(rowOf('cloudflare', '@cf/qwen/qwen3.8-27b')).toEqual({ context_window: 24000, context_window_source: null });

    const source = runContextWindowSourceBackfill({ dryRun: false });
    // Exactly one row qualifies: the glm row already at its documented
    // value with source NULL. The 24000 row does not (24000 != 262144).
    expect(source.total).toBe(1);
    expect(source.updated).toBe(1);
    expect(rowOf('nvidia', 'z-ai/glm-5.3-flash')).toEqual({ context_window: 1048576, context_window_source: 'documented' });
    expect(rowOf('cloudflare', '@cf/qwen/qwen3.8-27b')).toEqual({ context_window: 24000, context_window_source: null });

    type AnyCatalog = Parameters<typeof applyCatalog>[1];
    const catalog: AnyCatalog = {
      version: '2099.01.01',
      generatedAt: new Date().toISOString(),
      tier: 'live',
      models: [
        { platform: 'cloudflare', modelId: '@cf/qwen/qwen3.8-27b', displayName: 'M', intelligenceRank: 50, speedRank: 50, sizeLabel: 'Large', limits: { rpm: null, rpd: null, tpm: null, tpd: null }, monthlyTokenBudget: '~1M', contextWindow: 131072, enabled: true, supportsVision: false, supportsTools: false },
        { platform: 'cloudflare', modelId: '@cf/openai/gpt-oss-120b', displayName: 'M', intelligenceRank: 50, speedRank: 50, sizeLabel: 'Large', limits: { rpm: null, rpd: null, tpm: null, tpd: null }, monthlyTokenBudget: '~1M', contextWindow: 131072, enabled: true, supportsVision: false, supportsTools: false },
        { platform: 'nvidia', modelId: 'minimaxai/minimax-m3.1-flash', displayName: 'M', intelligenceRank: 50, speedRank: 50, sizeLabel: 'Large', limits: { rpm: null, rpd: null, tpm: null, tpd: null }, monthlyTokenBudget: '~1M', contextWindow: 8192, enabled: true, supportsVision: false, supportsTools: false },
        { platform: 'nvidia', modelId: 'z-ai/glm-5.3-flash', displayName: 'M', intelligenceRank: 50, speedRank: 50, sizeLabel: 'Large', limits: { rpm: null, rpd: null, tpm: null, tpd: null }, monthlyTokenBudget: '~1M', contextWindow: 1000000, enabled: true, supportsVision: false, supportsTools: false },
      ],
      quirks: [],
    };
    applyCatalog(getDb(), catalog);
    expect(rowOf('cloudflare', '@cf/qwen/qwen3.8-27b')).toEqual({ context_window: 24000, context_window_source: null });
    expect(rowOf('cloudflare', '@cf/openai/gpt-oss-120b')).toEqual({ context_window: 128000, context_window_source: 'documented' });
    expect(rowOf('nvidia', 'minimaxai/minimax-m3.1-flash')).toEqual({ context_window: 1048576, context_window_source: 'documented' });
    expect(rowOf('nvidia', 'z-ai/glm-5.3-flash')).toEqual({ context_window: 1048576, context_window_source: 'documented' });
  });
});

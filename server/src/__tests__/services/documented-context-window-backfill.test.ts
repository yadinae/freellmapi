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
  });

  it('apply writes window + documented source, and a re-run finds an empty scope', () => {
    const result = runDocumentedContextWindowBackfill({ dryRun: false });
    expect(result.total).toBe(2);
    expect(result.updated).toBe(2);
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
    db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source)
       VALUES ('groq', 'legacy-a', 'M', 50, 50, 8192, NULL)`,
    ).run();
    db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source)
       VALUES ('groq', 'legacy-b', 'M', 50, 50, NULL, NULL)`,
    ).run();
    db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source)
       VALUES ('groq', 'learned-c', 'M', 50, 50, 24000, 'error-exact')`,
    ).run();
  });

  it('dryRun counts only rows with a stored window and NULL source', () => {
    const result = runContextWindowSourceBackfill({ dryRun: true });
    expect(result.total).toBe(1);
    expect(result.updated).toBe(0);
    expect(result.samples).toEqual([
      { platform: 'groq', modelId: 'legacy-a', contextWindow: 8192, from: null, to: 'documented' },
    ]);
  });

  it('apply stamps the legacy label and leaves windows untouched', () => {
    const result = runContextWindowSourceBackfill({ dryRun: false });
    expect(result.updated).toBe(1);
    const db = getDb();
    const rows = db.prepare('SELECT model_id, context_window, context_window_source FROM models ORDER BY model_id').all() as {
      model_id: string;
      context_window: number | null;
      context_window_source: string | null;
    }[];
    expect(rows).toEqual([
      { model_id: 'learned-c', context_window: 24000, context_window_source: 'error-exact' },
      { model_id: 'legacy-a', context_window: 8192, context_window_source: 'documented' },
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

  it('does not let the feed platform stamp overwrite a documented value', () => {
    const db = getDb();
    db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, enabled, source)
       VALUES ('cloudflare', '@cf/openai/gpt-oss-120b', 'M', 50, 50, 131072, 1, 'catalog')`,
    ).run();
    const catalog: AnyCatalog = {
      version: '2099.01.01',
      generatedAt: new Date().toISOString(),
      tier: 'live',
      models: [
        {
          platform: 'cloudflare',
          modelId: '@cf/openai/gpt-oss-120b',
          displayName: 'M',
          intelligenceRank: 50,
          speedRank: 50,
          sizeLabel: 'Large',
          limits: { rpm: null, rpd: null, tpm: null, tpd: null },
          monthlyTokenBudget: '~1M',
          contextWindow: 131072,
          enabled: true,
          supportsVision: false,
          supportsTools: false,
        },
      ],
      quirks: [],
    };
    applyCatalog(db, catalog);
    const row = db.prepare(
      'SELECT context_window FROM models WHERE platform = ? AND model_id = ?',
    ).get('cloudflare', '@cf/openai/gpt-oss-120b') as { context_window: number };
    expect(row.context_window).toBe(128000);
  });
});

import { describe, it, expect, beforeEach } from 'vitest';
import { getDb, initDb } from '../../db/index.js';
import { registerDiscoveredModels } from '../../services/builtin-model-discovery.js';
import { familySeedForModel } from '../../services/model-family-seed.js';
import { up as backfillUp, down as backfillDown } from '../../db/migrations/20261231_000001_discovered_family_backfill.js';

// Discovered rows used to seed at the catalog median (Medium / rank ~79),
// so a strong model the catalog had not listed yet (radeon
// DeepSeek-V4.1-Flash) displayed ~35 on the intelligence axis while its
// catalog siblings sat at Large/Frontier. Registration now inherits the
// tier+rank of a same-family catalog row when one exists, and a migration
// backfills rows still carrying the median-seed shape.

function catalogRow(platform: string, modelId: string, rank: number, sizeLabel: string, speed = 3): void {
  getDb().prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, source)
    VALUES (?, ?, ?, ?, ?, ?, 'catalog')
  `).run(platform, modelId, modelId, rank, speed, sizeLabel);
}

function discoveredRow(platform: string, modelId: string, rank: number, sizeLabel: string): void {
  getDb().prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, source)
    VALUES (?, ?, ?, ?, 10, ?, 'discovered')
  `).run(platform, modelId, modelId, rank, sizeLabel);
}

function rowOf(platform: string, modelId: string) {
  return getDb().prepare(
    'SELECT intelligence_rank, speed_rank, size_label, source FROM models WHERE platform = ? AND model_id = ?',
  ).get(platform, modelId) as { intelligence_rank: number; speed_rank: number; size_label: string; source: string };
}

describe('discovered model family seed', () => {
  beforeEach(() => {
    initDb(':memory:');
    // Isolate from the seeded baseline catalog; each test rates its own family.
    getDb().prepare('PRAGMA foreign_keys = OFF').run();
    getDb().prepare("DELETE FROM models WHERE source = 'catalog'").run();
    getDb().prepare('PRAGMA foreign_keys = ON').run();
  });

  it('inherits Large from the V4 Flash family for a discovered V4.1-Flash', () => {
    catalogRow('radeon', 'DeepSeek-V4-Flash', 59, 'Large', 1);
    catalogRow('bazaarlink', 'deepseek/deepseek-v4-flash-0731free:free', 38, 'Frontier', 1);
    catalogRow('modelscope', 'deepseek-ai/DeepSeek-V4-Pro', 46, 'Frontier', 1);
    // Filler rows push the median speed seed to 9, away from the family's 1.
    for (const n of [1, 2, 3, 4]) catalogRow('filler', `filler-model-${n}`, 100, 'Small', 9);
    // Gateway-labelled rows carry no tier opinion and must not block inheritance.
    catalogRow('zro', 'deepseek-v4.1-flash', 50, 'Gateway', 9);

    const result = registerDiscoveredModels(getDb(), 'radeon', [{ modelId: 'DeepSeek-V4.1-Flash' }], { explicit: false });
    expect(result.created).toEqual(['DeepSeek-V4.1-Flash']);
    // Conservative pick: lower-median tier among family matches (Large, not Frontier).
    expect(rowOf('radeon', 'DeepSeek-V4.1-Flash')).toMatchObject({ size_label: 'Large', intelligence_rank: 59 });
    // speed_rank is per-platform and never inherited: family rows carry 1,
    // the discovered row keeps the median speed seed (9).
    expect(rowOf('radeon', 'DeepSeek-V4.1-Flash').speed_rank).toBe(9);
  });

  it('a single Small outlier does not veto the family tier', () => {
    catalogRow('a', 'acme/acme-v9-flash', 20, 'Frontier');
    catalogRow('b', 'acme-v9-flash', 25, 'Frontier');
    catalogRow('c', 'acme-v9-flash', 99, 'Small');
    expect(familySeedForModel(getDb(), 'acme-v9.1-flash')).toEqual({ sizeLabel: 'Frontier', intelligenceRank: 25 });
  });

  it('exact family match wins over the minor-version fallback', () => {
    catalogRow('ovh', 'Qwen3.8-27B', 39, 'Frontier');
    catalogRow('ovh', 'Qwen3-27B', 90, 'Small');
    expect(familySeedForModel(getDb(), 'Qwen/Qwen3.8-27B')).toEqual({ sizeLabel: 'Frontier', intelligenceRank: 39 });
  });

  it('does not confuse Flash with Pro or drop parameter sizes', () => {
    catalogRow('modelscope', 'acme/Acme-V9-Pro', 46, 'Frontier');
    expect(familySeedForModel(getDb(), 'Acme-V9.1-Flash')).toBeNull();
    catalogRow('kilo', 'liquid/lfm-3-7b', 40, 'Large');
    expect(familySeedForModel(getDb(), 'liquid/lfm-3-1.7b:free')).toBeNull();
  });

  it('strips date and free/fp variant suffixes for exact matches', () => {
    catalogRow('electronhub', 'deepseek-v4-flash', 59, 'Large');
    expect(familySeedForModel(getDb(), 'deepseek-ai/DeepSeek-V4-Flash-0731'))
      .toEqual({ sizeLabel: 'Large', intelligenceRank: 59 });
    catalogRow('unorouter', 'glm-5.3-flash:free', 23, 'Frontier');
    expect(familySeedForModel(getDb(), 'GLM-5.3-Flash'))
      .toEqual({ sizeLabel: 'Frontier', intelligenceRank: 23 });
  });

  it('falls back to the catalog median when no family row exists', () => {
    catalogRow('a', 'alpha-1', 10, 'Large');
    catalogRow('b', 'beta-2', 90, 'Small');
    registerDiscoveredModels(getDb(), 'radeon', [{ modelId: 'Totally-New-Model' }], { explicit: false });
    // Exact median seed of the two catalog rows (lower median on each axis);
    // a wrong family match to alpha-1 would read Large/10 instead.
    expect(rowOf('radeon', 'Totally-New-Model')).toMatchObject({
      source: 'discovered', size_label: 'Small', intelligence_rank: 10,
    });
  });

  it('backfill updates only median-shaped discovered rows', () => {
    catalogRow('radeon', 'DeepSeek-V4-Flash', 59, 'Large');
    discoveredRow('radeon', 'DeepSeek-V4.1-Flash', 79, 'Medium'); // median shape → updated
    discoveredRow('radeon', 'DeepSeek-V4.2-Flash', 30, 'Large'); // hand-tuned → untouched
    discoveredRow('kilo', 'unknown/model-x', 80, 'Medium'); // no family → untouched

    backfillUp(getDb());

    expect(rowOf('radeon', 'DeepSeek-V4.1-Flash')).toMatchObject({ size_label: 'Large', intelligence_rank: 59 });
    expect(rowOf('radeon', 'DeepSeek-V4.2-Flash')).toMatchObject({ size_label: 'Large', intelligence_rank: 30 });
    expect(rowOf('kilo', 'unknown/model-x')).toMatchObject({ size_label: 'Medium', intelligence_rank: 80 });

    // down restores exactly the rows up changed; up again re-applies.
    backfillDown(getDb());
    expect(rowOf('radeon', 'DeepSeek-V4.1-Flash')).toMatchObject({ size_label: 'Medium', intelligence_rank: 79 });
    expect(rowOf('radeon', 'DeepSeek-V4.2-Flash')).toMatchObject({ size_label: 'Large', intelligence_rank: 30 });
    backfillUp(getDb());
    expect(rowOf('radeon', 'DeepSeek-V4.1-Flash')).toMatchObject({ size_label: 'Large', intelligence_rank: 59 });
  });

  it('registration re-seeds median-shaped rows whose family was rated later', () => {
    discoveredRow('radeon', 'Acme-V9.1-Flash', 79, 'Medium');
    catalogRow('a', 'acme/acme-v9-flash', 42, 'Large');
    registerDiscoveredModels(getDb(), 'kilo', [{ modelId: 'unrelated-model' }], { explicit: false });
    expect(rowOf('radeon', 'Acme-V9.1-Flash')).toMatchObject({ size_label: 'Large', intelligence_rank: 42 });
  });
});

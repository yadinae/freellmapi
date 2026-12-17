import { describe, it, expect, beforeEach } from 'vitest';
import { initDb, getDb } from '../../db/index.js';
import { buildModelListing, asContextWindowSource } from '../../services/model-listing.js';

// Phase 3 (review R1 P2-2 / P2-6): the unify group's advertised window
// takes its provenance from the member that provided the median window.
// On a tie (several members share that window with different sources)
// the live measurement wins over the vendor document, and a stored
// value outside the three known sources reads as null.

describe('buildModelListing contextWindowSource', () => {
  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
  });

  function seedModel(platform: string, modelId: string, contextWindow: number | null, source: string | null) {
    getDb().prepare(`
      INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, context_window_source, enabled)
      VALUES (?, ?, ?, 5, 5, ?, ?, 1)
    `).run(platform, modelId, modelId, contextWindow, source);
  }

  it('prefers an error-learned source over documented on a unify tie', () => {
    // Documented row inserted FIRST (lower id): a naive find() would
    // return it. The tie-break must still pick the error-learned one.
    seedModel('groq', 'tie-model', 131072, 'documented');
    seedModel('nvidia', 'tie-model', 131072, 'error-exact');
    const entry = buildModelListing().models.find((m) => m.id === 'tie-model');
    expect(entry).toBeDefined();
    expect(entry!.contextWindowSource).toBe('error-exact');
  });

  it('ranks error-exact above error-approx above documented on a tie (review R2 P2)', () => {
    seedModel('groq', 'tie-model-2', 131072, 'documented');
    seedModel('nvidia', 'tie-model-2', 131072, 'error-approx');
    const entry = buildModelListing().models.find((m) => m.id === 'tie-model-2');
    expect(entry).toBeDefined();
    expect(entry!.contextWindowSource).toBe('error-approx');
  });

  it('ranks error-exact above error-approx when both share the window', () => {
    // Approx row inserted FIRST: under the old equal rank the first
    // row won; exact must win now.
    seedModel('groq', 'tie-model-3', 131072, 'error-approx');
    seedModel('nvidia', 'tie-model-3', 131072, 'error-exact');
    const entry = buildModelListing().models.find((m) => m.id === 'tie-model-3');
    expect(entry).toBeDefined();
    expect(entry!.contextWindowSource).toBe('error-exact');
  });

  it('reads an unknown stored source as null', () => {
    seedModel('groq', 'weird-source-model', 8192, 'weird');
    const entry = buildModelListing().models.find((m) => m.id === 'weird-source-model');
    expect(entry).toBeDefined();
    expect(entry!.contextWindowSource).toBeNull();
  });

  it('asContextWindowSource passes the three known values and nulls the rest', () => {
    expect(asContextWindowSource('documented')).toBe('documented');
    expect(asContextWindowSource('error-exact')).toBe('error-exact');
    expect(asContextWindowSource('error-approx')).toBe('error-approx');
    expect(asContextWindowSource(null)).toBeNull();
    expect(asContextWindowSource(undefined)).toBeNull();
    expect(asContextWindowSource('weird')).toBeNull();
    expect(asContextWindowSource(128000)).toBeNull();
  });
});

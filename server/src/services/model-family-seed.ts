import { tierValue, TIER_VALUE } from './scoring.js';
import type { Db } from '../db/types.js';

// ── Family seed for discovered models ───────────────────────────────────────
// A discovered row (source='discovered') has no catalog metadata, so it used
// to seed at the catalog median (custom-model-seed.ts): Medium / rank ~79,
// ~35 on the normalized intelligence axis, whatever the model actually is.
// radeon's DeepSeek-V4.1-Flash displayed 35 while its catalog siblings
// (V4 Flash Large/59, V4 Pro Frontier/46) sat far above it.
//
// When the catalog already rates the same model family on another platform,
// inherit that rating instead. Matching is deliberately conservative — a
// wrong inheritance (Flash rated as Pro) is worse than the median:
//
//  1. Normalize both ids: last path segment (org prefix dropped), lowercase,
//     '_'/' ' → '-', and variant suffixes stripped (:free, -free, :fp8,
//     -fp4, trailing -MMDD date stamps like -0731, incl. the fused -0731free).
//  2. Exact normalized match against catalog rows with a recognized tier
//     label (Frontier/Large/Medium/Small). 'Gateway'/'Community'/'' rows
//     carry no tier opinion and never count as a match.
//  3. Only if exact misses, a minor-version fallback: version tokens lose
//     their fraction (v4.1 → v4, qwen3.5 → qwen3, step-3.5 → step-3) on both
//     sides. Parameter sizes are not versions and are never touched
//     (lfm-3-1.7b does not become lfm-3-1b), and tier words (flash/pro/
//     mini/…) stay in the key, so Flash never inherits from Pro.
//  4. Among matches take the lower-median tier, then the upper-median rank
//     inside it. A single outlier row (one platform's Small mislabel among
//     Frontier siblings) must not veto the family rating down below the
//     median seed this replaces, and the rank pick never over-claims.
//
// speed_rank is NOT inherited: serving speed is a property of the platform
// serving the model, not of the model family, and catalog speed ranks are
// calibrated per provider. Discovered rows keep the median speed seed.

export interface FamilySeed {
  sizeLabel: string;
  intelligenceRank: number;
}

export interface CatalogRatingRow {
  model_id: string;
  intelligence_rank: number;
  size_label: string;
}

const VARIANT_SUFFIX = /(?::free|-free|:fp8|-fp8|:fp4|-fp4|:bf16|-bf16)$/;
/** Trailing -MMDD date stamp (0731, 1017); -2507 is a YYMM snapshot, not stripped. */
const DATE_SUFFIX = /-(\d{2})(\d{2})(free)?$/;

export function normalizeModelId(modelId: string): string {
  let id = modelId.trim().toLowerCase().replace(/^~/, '');
  id = id.slice(id.lastIndexOf('/') + 1);
  id = id.replace(/[_\s]+/g, '-').replace(/-+/g, '-').replace(/^-|-$/g, '');
  for (;;) {
    if (VARIANT_SUFFIX.test(id)) { id = id.replace(VARIANT_SUFFIX, ''); continue; }
    const date = DATE_SUFFIX.exec(id);
    if (date && Number(date[1]) >= 1 && Number(date[1]) <= 12 && Number(date[2]) >= 1 && Number(date[2]) <= 31) {
      id = id.slice(0, date.index);
      continue;
    }
    return id;
  }
}

/** Drop the fraction from version tokens; parameter sizes keep theirs. */
function dropMinorVersion(normalized: string): string {
  return normalized.split('-').map((token) => {
    if (/^\d+(?:\.\d+)?[bm]$/.test(token)) return token; // 1.7b, 35b, 0.3b
    const fused = /^([a-z]+)(\d+)\.\d+$/.exec(token); // qwen3.5, v4.1, xing4.0
    if (fused) return `${fused[1]}${fused[2]}`;
    const pure = /^(\d+)\.\d+$/.exec(token); // step-3.5-flash, ernie-4.5-21b
    if (pure) return pure[1]!;
    return token;
  }).join('-');
}

function pickConservative(rows: CatalogRatingRow[]): FamilySeed | null {
  if (rows.length === 0) return null;
  const tiers = rows.map(r => tierValue(r.size_label)).sort((a, b) => a - b);
  const medianTier = tiers[Math.floor((tiers.length - 1) / 2)]!;
  const inTier = rows.filter(r => tierValue(r.size_label) === medianTier);
  const ranks = inTier.map(r => r.intelligence_rank).sort((a, b) => a - b);
  return {
    sizeLabel: inTier[0]!.size_label,
    intelligenceRank: ranks[Math.floor(ranks.length / 2)]!,
  };
}

/** Family rating for `modelId` from a pre-loaded catalog rating list. */
export function familySeedFromCatalog(catalog: CatalogRatingRow[], modelId: string): FamilySeed | null {
  const tiered = catalog.filter(r => r.size_label in TIER_VALUE);
  const target = normalizeModelId(modelId);
  if (target.length < 4) return null; // generic basename: collision-prone
  const exact = tiered.filter(r => normalizeModelId(r.model_id) === target);
  if (exact.length > 0) return pickConservative(exact);
  const family = dropMinorVersion(target);
  if (family === target) return null;
  return pickConservative(tiered.filter(r => dropMinorVersion(normalizeModelId(r.model_id)) === family));
}

export function loadCatalogRatings(db: Db): CatalogRatingRow[] {
  return db.prepare(`
    SELECT model_id, intelligence_rank, size_label FROM models WHERE source = 'catalog'
  `).all() as CatalogRatingRow[];
}

export function familySeedForModel(db: Db, modelId: string): FamilySeed | null {
  return familySeedFromCatalog(loadCatalogRatings(db), modelId);
}

/** The catalog-median seed shape a discovered row carries until rated. */
export const MEDIAN_SEED_RANKS = [79, 80] as const;

/**
 * Re-seed discovered rows still carrying the median shape whose family the
 * catalog has since rated. The one-time backfill migration can miss rows
 * (catalog empty at upgrade, sibling listed later), and registration is
 * INSERT-only, so without this those rows keep the median forever. Rows an
 * operator tuned no longer match the shape and are never touched.
 * Returns how many rows were re-seeded.
 */
export function reseedMedianDiscoveredRows(db: Db, catalog: CatalogRatingRow[]): number {
  const rows = db.prepare(`
    SELECT id, model_id FROM models
     WHERE source = 'discovered' AND size_label = 'Medium'
       AND intelligence_rank IN (${MEDIAN_SEED_RANKS.join(', ')})
  `).all() as Array<{ id: number; model_id: string }>;
  const update = db.prepare(
    'UPDATE models SET size_label = ?, intelligence_rank = ? WHERE id = ?',
  );
  let reseeded = 0;
  for (const row of rows) {
    const seed = familySeedFromCatalog(catalog, row.model_id);
    if (!seed) continue;
    update.run(seed.sizeLabel, seed.intelligenceRank, row.id);
    reseeded++;
  }
  return reseeded;
}

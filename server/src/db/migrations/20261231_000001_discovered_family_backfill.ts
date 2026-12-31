// Migration: backfill family ratings onto median-seeded discovered rows
// Created: 2026-12-31
//
// DOWN: reversible. up() stashes the prior (size_label, intelligence_rank)
// of every row it changes in settings under SETTING_KEY; down() restores
// them and deletes the setting. Rows tuned after the backfill keep their
// tuned values only if down() is never run — running it is an explicit
// rollback to the median seed for exactly the rows up() changed.
//
// Discovered rows registered before family inheritance existed carry the
// catalog-median seed (Medium / intelligence_rank 79 or 80, the median at
// registration time) whatever the model is — radeon DeepSeek-V4.1-Flash
// displayed ~35 on the intelligence axis next to Large/Frontier siblings.
// This one-time backfill applies the same conservative family match as
// registerDiscoveredModels (services/model-family-seed.ts) to rows still
// carrying that exact seed shape. A discovered row an operator tuned by
// hand no longer matches the shape and is left alone; a row with no
// same-family catalog rating keeps the median seed. speed_rank is never
// touched (serving speed is per-platform, not per-family).

import type { Db } from '../types.js';
import { familySeedFromCatalog, loadCatalogRatings, MEDIAN_SEED_RANKS } from '../../services/model-family-seed.js';

/** The median-seed shape: Medium tier at the registration-time median rank.
 *  79/80 fits the observed catalog median at backfill time; rows seeded
 *  under a different historical median are caught by the ongoing re-seed
 *  only if they match this shape — see reseedMedianDiscoveredRows. */

interface DiscoveredRow {
  id: number;
  model_id: string;
  intelligence_rank: number;
  size_label: string;
}

const SETTING_KEY = 'discovered_family_backfill_prior';

export function up(db: Db): void {
  const catalog = loadCatalogRatings(db);
  const rows = db.prepare(`
    SELECT id, model_id, intelligence_rank, size_label FROM models
     WHERE source = 'discovered' AND size_label = 'Medium'
       AND intelligence_rank IN (${MEDIAN_SEED_RANKS.join(', ')})
  `).all() as DiscoveredRow[];
  const update = db.prepare(
    'UPDATE models SET size_label = ?, intelligence_rank = ? WHERE id = ?',
  );
  const prior: Array<{ id: number; size_label: string; intelligence_rank: number }> = [];
  for (const row of rows) {
    const seed = familySeedFromCatalog(catalog, row.model_id);
    if (!seed) continue;
    prior.push({ id: row.id, size_label: row.size_label, intelligence_rank: row.intelligence_rank });
    update.run(seed.sizeLabel, seed.intelligenceRank, row.id);
  }
  db.prepare(`
    INSERT INTO settings (key, value) VALUES (?, ?)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value
  `).run(SETTING_KEY, JSON.stringify(prior));
}

export function down(db: Db): void {
  const row = db.prepare('SELECT value FROM settings WHERE key = ?').get(SETTING_KEY) as { value: string } | undefined;
  const prior = row ? JSON.parse(row.value) as Array<{ id: number; size_label: string; intelligence_rank: number }> : [];
  const restore = db.prepare(
    "UPDATE models SET size_label = ?, intelligence_rank = ? WHERE id = ? AND source = 'discovered'",
  );
  for (const entry of prior) restore.run(entry.size_label, entry.intelligence_rank, entry.id);
  db.prepare('DELETE FROM settings WHERE key = ?').run(SETTING_KEY);
}

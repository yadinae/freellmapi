// Migration: last-seen tracking for discovered models (Phase 6 review P1-4)
// Created: 2026-12-17
//
// DOWN: reversible (drops the column; staleness tracking is lost and every
// discovered row reads as never-prunable again — the retirement exemption
// returns to immortal until the column is re-added and a pass re-touches
// the rows it still lists)
//
// `last_seen_at` records when a discovery pass last saw a discovered row in
// its platform's live upstream list (SQLite `datetime('now')` text). The
// discovery pass touches it for every fetched id and deletes supplement
// rows unseen for DISCOVERED_STALE_AFTER_DAYS (14) — without this, the
// catalog-sync retirement exemption made supplement rows immortal and
// Kilo's churn accumulated dead rows in the chain forever.
//
// The column arrives empty (NULL) for every existing row; NULL means "never
// prune" (pre-tracking rows are not deleted on the first pass after deploy).
// New discovered rows are inserted with datetime('now') by
// registerDiscoveredModels, and every successful pass re-touches the rows
// it lists.

import type { Db } from '../types.js';

function hasColumn(db: Db, table: string, column: string): boolean {
  const columns = db.prepare(`PRAGMA table_info(${table})`).all() as { name: string }[];
  return columns.some((candidate) => candidate.name === column);
}

export function up(db: Db): void {
  if (!hasColumn(db, 'models', 'last_seen_at')) {
    db.prepare('ALTER TABLE models ADD COLUMN last_seen_at TEXT').run();
  }
}

export function down(db: Db): void {
  if (hasColumn(db, 'models', 'last_seen_at')) {
    db.prepare('ALTER TABLE models DROP COLUMN last_seen_at').run();
  }
}

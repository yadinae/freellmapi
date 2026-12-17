// Migration: provenance for models.context_window (Phase 3, OpenLLM #314)
// Created: 2026-12-17
//
// DOWN: reversible (drops the column; windows keep their values, provenance
// is lost and re-derives as NULL on the next backfill)
//
// `context_window_source` records where a stored window came from:
//   'documented'  — vendor-documented served value (documented table /
//                    documented backfill, or the legacy stamp applied by
//                    the source backfill to pre-provenance rows)
//   'error-exact' — a provider rejection named the window
//                     (learnContextWindowFromError, exact pattern match)
//   'error-approx' — a provider rejection named no window; recorded as
//                     0.9x the refused request size
// NULL means the value predates provenance tracking.
//
// The column arrives empty (NULL) for every existing row; the two
// backfill endpoints fill it (documented backfill first, source backfill
// second — order matters, see the service files).

import type { Db } from '../types.js';

function hasColumn(db: Db, table: string, column: string): boolean {
  const columns = db.prepare(`PRAGMA table_info(${table})`).all() as { name: string }[];
  return columns.some((candidate) => candidate.name === column);
}

export function up(db: Db): void {
  if (!hasColumn(db, 'models', 'context_window_source')) {
    db.prepare('ALTER TABLE models ADD COLUMN context_window_source TEXT').run();
  }
}

export function down(db: Db): void {
  if (hasColumn(db, 'models', 'context_window_source')) {
    db.prepare('ALTER TABLE models DROP COLUMN context_window_source').run();
  }
}

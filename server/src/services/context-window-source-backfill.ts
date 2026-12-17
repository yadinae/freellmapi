// Context-window source backfill (Phase 3, ported from OpenLLM r25).
//
// Stamps the provenance of the stored window onto rows that predate
// provenance tracking. Run AFTER the documented backfill — order matters:
// the documented backfill corrects wrong values first; this one only
// labels what is left.
//
// Scope: every row with a stored context_window whose
// context_window_source is still NULL. Those rows were written before the
// source column existed — by the documented backfill, the sync (documented
// table / upstream discovery), or the router's learnContextWindowFromError
// — so the stamp is a legacy label, not a per-row audit: it means "value
// predates provenance tracking, treated as documented". A small unknown
// subset was in fact learned from a provider error (learn wrote windows
// without a source before this column existed); there is no audit trail to
// separate them, and the label is the honest legacy default.
//
// Safety: manual trigger only, never a migration; {dryRun: true} (the
// default) only counts and samples the in-scope rows; writes are guarded
// by the same scope predicate, so a re-run finds an empty scope and writes
// nothing. Rows the probe or the router learn after this column exists
// already carry their source at write time and are never in scope.

import { getDb } from '../db/index.js';

/** Samples are a look at the scope, not the whole list. */
export const CONTEXT_WINDOW_SOURCE_BACKFILL_SAMPLE_LIMIT = 50;

export interface ContextWindowSourceBackfillSample {
  platform: string;
  modelId: string;
  /** Stored window (unchanged by this backfill — only the source is stamped). */
  contextWindow: number;
  /** Stored source before the run (always null in scope). */
  from: null;
  /** The legacy label stamped onto pre-provenance rows. */
  to: 'documented';
}

export interface ContextWindowSourceBackfillResult {
  dryRun: boolean;
  /** Rows in scope (stored window, source still NULL). */
  total: number;
  /** Rows actually written (0 on a dry run). */
  updated: number;
  /** First in-scope rows (at most CONTEXT_WINDOW_SOURCE_BACKFILL_SAMPLE_LIMIT). */
  samples: ContextWindowSourceBackfillSample[];
}

export function runContextWindowSourceBackfill({
  dryRun,
}: {
  dryRun: boolean;
}): ContextWindowSourceBackfillResult {
  const db = getDb();
  const cols = db.prepare('PRAGMA table_info(models)').all() as { name: string }[];
  if (cols.length > 0 && !cols.some((c) => c.name === 'context_window_source')) {
    throw new Error(
      'models.context_window_source column missing — the migration did not apply',
    );
  }

  const rows = db.prepare(
    'SELECT platform, model_id, context_window FROM models WHERE context_window IS NOT NULL AND context_window_source IS NULL ORDER BY platform, model_id',
  ).all() as { platform: string; model_id: string; context_window: number }[];
  const samples: ContextWindowSourceBackfillSample[] = rows
    .slice(0, CONTEXT_WINDOW_SOURCE_BACKFILL_SAMPLE_LIMIT)
    .map((row) => ({
      platform: row.platform,
      modelId: row.model_id,
      contextWindow: Number(row.context_window),
      from: null,
      to: 'documented' as const,
    }));

  let updated = 0;
  if (!dryRun) {
    const update = db.prepare(
      `UPDATE models SET context_window_source = 'documented'
       WHERE platform = ? AND model_id = ? AND context_window IS NOT NULL AND context_window_source IS NULL`,
    );
    const write = db.transaction(() => {
      for (const row of rows) {
        updated += update.run(row.platform, row.model_id).changes;
      }
    });
    write();
  }

  return { dryRun, total: rows.length, updated, samples };
}

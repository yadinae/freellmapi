// Context-window source backfill (Phase 3, ported from OpenLLM r25,
// adapted: see the scope note below).
//
// Stamps the provenance of the stored window onto rows that predate
// provenance tracking. Run AFTER the documented backfill — order
// matters: the documented backfill corrects wrong values first and
// stamps them 'documented' itself; this one only labels rows that
// already sit at their documented value.
//
// Scope: a row is stamped ONLY when its stored window equals the
// vendor-documented window for its (platform, model). That is the
// only claim the stamp can honestly make without an audit trail:
// "this value is consistent with the vendor's own page". Every other
// pre-provenance row keeps source NULL — unknown provenance, not
// documented. The order is safe because the documented backfill and
// the sync never touch a NULL-source row whose stored value is neither
// NULL nor a known platform stamp: such a row survives both before
// this endpoint runs, and keeps NULL (unprotected but unlabelled)
// after it — the stamp only ever labels rows whose value the vendor
// page already agrees with.
//
// Why not stamp everything (the OpenLLM shape): OpenLLM's sync only
// fills a MISSING window, so a mislabelled row is harmless there. This
// install's sync overwrites stored windows, and protection now keys on
// the STORED VALUE, not on the source column: the documented backfill
// and the sync only ever repair a NULL window or a known platform
// stamp, and preserve any other stored value whatever its source.
// Stamping an error-learned row 'documented' would still be wrong —
// it would lie about provenance — but the value itself is what the
// sync and the documented backfill protect, so the stamp's job is
// only to label rows whose value the vendor page already agrees
// with. A NULL-source non-stamp row is therefore protected (its
// value is preserved by the sync and the documented backfill) even
// though it stays unlabelled: protection and labelling are separate
// concerns, and this endpoint only does the labelling.
//
// Safety: manual trigger only, never a migration; {dryRun: true} (the
// default) only counts and samples the in-scope rows; writes are
// guarded by the same scope predicate (stored == documented AND
// source NULL), so a re-run finds an empty scope and writes nothing.
// Rows the probe or the router learn after this column exists already
// carry their source at write time and are never in scope.

import { getDb } from '../db/index.js';
import { documentedContextWindow } from '../lib/documented-context-windows.js';

/** Samples are a look at the scope, not the whole list. */
export const CONTEXT_WINDOW_SOURCE_BACKFILL_SAMPLE_LIMIT = 50;

export interface ContextWindowSourceBackfillSample {
  platform: string;
  modelId: string;
  /** Stored window (unchanged by this backfill — only the source is stamped). */
  contextWindow: number;
  /** Stored source before the run (always null in scope). */
  from: null;
  /** Stamped only when the stored window equals the documented value. */
  to: 'documented';
}

export interface ContextWindowSourceBackfillResult {
  dryRun: boolean;
  /** Rows in scope (stored window equals the documented value, source still NULL). */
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
  // Only rows whose stored window already equals the vendor-documented
  // value may be labelled 'documented'. Everything else keeps NULL:
  // its provenance is unknown, and stamping it would strip the
  // error-learned protection in the sync and the documented backfill.
  const inScope = rows.filter(
    (row) => documentedContextWindow(row.platform, row.model_id) === Number(row.context_window),
  );
  const samples: ContextWindowSourceBackfillSample[] = inScope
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
       WHERE platform = ? AND model_id = ? AND context_window = ? AND context_window_source IS NULL`,
    );
    const write = db.transaction(() => {
      for (const row of inScope) {
        updated += update.run(row.platform, row.model_id, Number(row.context_window)).changes;
      }
    });
    write();
  }

  return { dryRun, total: inScope.length, updated, samples };
}

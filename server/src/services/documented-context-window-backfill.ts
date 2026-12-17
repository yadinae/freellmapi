// Documented context-window backfill (Phase 3, ported from OpenLLM #304/#329).
//
// One-time repair for rows whose stored window the vendor documents but the
// sync never learned: the stored value is either NULL or a known platform
// stamp (nvidia's 8192 default, cloudflare's 131072, google's 32768, the
// 1000000 rounded value) that the vendor's own page contradicts. Values
// come from DOCUMENTED_CONTEXT_WINDOWS (lib/documented-context-windows.ts),
// researched 2026-12-13 / 2026-12-16 from the vendor's own pages; every
// entry carries its source URL.
//
// Scope guard: a row is in scope only when it matches a table entry AND its
// stored value is NULL or differs from the documented value AND its source
// is NULL or 'documented' (pre-provenance, or stamped by this same backfill
// on an earlier run). A row whose window was learned from a provider error
// (source 'error-exact' / 'error-approx') is never overwritten — the live
// measurement outranks the document. A row already at its documented value
// is skipped too (same-value pairs are not repairs — without this, re-runs
// keep "finding" them).
//
// Safety: manual trigger only, never a migration; {dryRun: true} (the
// default) only counts and lists the before/after pairs; writes are guarded
// by the same scope predicate, so a re-run finds an empty scope and writes
// nothing. The catalog sync fills a missing window from the same table
// (feed NULL or a platform stamp) and never lets the feed's platform
// stamp overwrite a documented value, so a repair is not undone by the
// next sync. Production runs need a separate operator go-ahead — this
// endpoint is the mechanism, not the authorization.

import { getDb } from '../db/index.js';
import {
  DOCUMENTED_CONTEXT_WINDOWS,
  type DocumentedContextWindow,
} from '../lib/documented-context-windows.js';

export interface DocumentedContextWindowBackfillSample {
  platform: string;
  modelId: string;
  /** Stored value before the run (null when unknown). */
  from: number | null;
  /** Vendor-documented served window. */
  to: number;
  source: string;
}

export interface DocumentedContextWindowBackfillResult {
  dryRun: boolean;
  /** Rows in scope (a table row whose stored value is NULL or differs). */
  total: number;
  /** Rows actually written (0 on a dry run). */
  updated: number;
  /** Every in-scope row with its before/after pair. */
  samples: DocumentedContextWindowBackfillSample[];
}

interface StoredRow {
  platform: string;
  model_id: string;
  context_window: number | null;
  context_window_source: string | null;
}

export function runDocumentedContextWindowBackfill({
  dryRun,
}: {
  dryRun: boolean;
}): DocumentedContextWindowBackfillResult {
  const db = getDb();
  // The source column arrives via the migration; if it did not apply, fail
  // loudly instead of writing into a missing column.
  const cols = db.prepare('PRAGMA table_info(models)').all() as { name: string }[];
  if (cols.length > 0 && !cols.some((c) => c.name === 'context_window_source')) {
    throw new Error(
      'models.context_window_source column missing — the migration did not apply',
    );
  }

  const rows = db.prepare(
    'SELECT platform, model_id, context_window, context_window_source FROM models',
  ).all() as StoredRow[];
  const byKey = new Map<string, StoredRow>();
  for (const row of rows) {
    byKey.set(`${row.platform.toLowerCase()}\n${row.model_id.toLowerCase()}`, row);
  }

  const samples: DocumentedContextWindowBackfillSample[] = [];
  for (const entry of DOCUMENTED_CONTEXT_WINDOWS as readonly DocumentedContextWindow[]) {
    const key = `${entry.platform.toLowerCase()}\n${entry.modelId.toLowerCase()}`;
    const row = byKey.get(key);
    if (!row) continue;
    // Live error-learned values outrank the document.
    if (row.context_window_source === 'error-exact' || row.context_window_source === 'error-approx') continue;
    // The UPDATE below also requires (source IS NULL OR source =
    // 'documented'); the scope must say the same, or a row with any
    // other source value would be counted in `total` and never written.
    if (row.context_window_source !== null && row.context_window_source !== 'documented') continue;
    const from = row.context_window == null ? null : Number(row.context_window);
    if (from === entry.window) continue;
    samples.push({
      platform: row.platform,
      modelId: row.model_id,
      from,
      to: entry.window,
      source: entry.source,
    });
  }

  let updated = 0;
  if (!dryRun) {
    const update = db.prepare(
      `UPDATE models SET context_window = ?, context_window_source = 'documented'
       WHERE platform = ? AND model_id = ?
         AND (context_window IS NULL OR context_window != ?)
         AND (context_window_source IS NULL OR context_window_source = 'documented')`,
    );
    const write = db.transaction(() => {
      for (const s of samples) {
        updated += update.run(s.to, s.platform, s.modelId, s.to).changes;
      }
    });
    write();
  }

  return { dryRun, total: samples.length, updated, samples };
}

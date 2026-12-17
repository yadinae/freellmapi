// Documented context-window backfill (Phase 3, ported from OpenLLM #304/#329).
//
// One-time repair for rows whose stored window the vendor documents but the
// sync never learned. Values come from DOCUMENTED_CONTEXT_WINDOWS
// (lib/documented-context-windows.ts), researched 2026-12-13 / 2026-12-16
// from the vendor's own pages; every entry carries its source URL.
//
// Scope guard (the OpenLLM rule, kept verbatim): a row is in scope only
// when its stored value is NULL or a known platform stamp for its
// platform (isKnownPlatformStamp — nvidia 8192, cloudflare 131072,
// anthropic 200000). A row already holding any other value is never
// overwritten — the documented value corrects a missing/wrong value, it
// does not outrank a live measurement. That matters most for rows whose
// source is still NULL: source NULL predates provenance tracking, so a
// stored 24000 may be a window a provider error taught us before the
// column existed, and no audit trail can tell it apart from a feed
// value. (Review R2 P0: the R1 version repaired "NULL or differs",
// which destroyed exactly those rows — the documented backfill runs
// BEFORE the source backfill, so narrowing only the source backfill
// protected nothing.) Rows in scope also need source NULL or
// 'documented' (pre-provenance, or stamped by this same backfill on an
// earlier run); a row whose window was learned from a provider error
// (source 'error-exact' / 'error-approx') is never overwritten. A row
// already at its documented value is skipped too (same-value pairs are
// not repairs — without this, re-runs keep "finding" them).
//
// Consequence, stated plainly: rows whose stored value is neither NULL
// nor a stamp are left alone even when the table disagrees — on the
// 2026-12-17 live snapshot that drops 5 of the 18 candidate repairs
// (nvidia glm-5.3-flash 1000000, google gemma-4-26b/31b 32768,
// cloudflare gemma-4-26b 262144, cloudflare mistral-7b-lora 32768).
// An oversized survivor self-heals downward through error learning
// when the endpoint rejects; an undersized one does not heal upward
// and needs an operator's hand. That is the price of never destroying
// a measurement without an audit trail.
//
// Repairing a frozen row by hand (review R3 P2-9 — there is no
// endpoint for it, by design: an override flag would re-open the
// hole this rule closes): verify the served limit against the
// vendor's own page first, then run, in one transaction,
//   UPDATE models SET context_window = <verified>, context_window_source = 'documented'
//    WHERE platform = '<platform>' AND model_id = '<id>'
//      AND context_window = <currently stored>;
// and confirm the row count is 1. The `context_window = <stored>`
// predicate is the audit trail: if someone else changed the value
// first, the statement writes 0 rows instead of clobbering it.
// Never use this to raise a row whose source is 'error-exact' /
// 'error-approx' — a live measurement outranks the document, and
// raising it re-creates the oversized-request failures the learner
// already fixed.
//
// Safety: manual trigger only, never a migration; {dryRun: true} (the
// default) only counts and lists the before/after pairs; writes are
// guarded by the same scope predicate (the UPDATE re-checks the stored
// value the apply's own scope pass saw, via `context_window IS ?`, so
// a row that changed between that scope pass and the UPDATE is not
// written — it does NOT re-check the value an earlier dryRun saw; a
// separate apply call re-scopes from the current DB, so always re-run
// dryRun immediately before apply), and a re-run finds an empty scope
// and writes nothing. The catalog sync repairs gaps and stamps from
// the same table and never overwrites a non-stamp stored value, so a
// repair is not undone by the next sync.
// Production runs need a separate operator go-ahead — this endpoint is
// the mechanism, not the authorization.

import { getDb } from '../db/index.js';
import {
  DOCUMENTED_CONTEXT_WINDOWS,
  isKnownPlatformStamp,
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
    // NULL or a known platform stamp only. Any other stored value may
    // be a live measurement learned before provenance tracking existed
    // (source NULL cannot tell it apart from a feed value) — never
    // overwrite it, even when the table disagrees.
    if (from != null && !isKnownPlatformStamp(entry.platform, from)) continue;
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
    // The UPDATE re-checks the exact stored value the scope saw
    // (`context_window IS ?` — IS, not =, so a NULL `from` binds as
    // IS NULL): a row that changed between dryRun and apply is not
    // written, and the scope predicate is enforced by the statement
    // itself, not just by the loop above.
    const update = db.prepare(
      `UPDATE models SET context_window = ?, context_window_source = 'documented'
       WHERE platform = ? AND model_id = ?
         AND context_window IS ?
         AND (context_window_source IS NULL OR context_window_source = 'documented')`,
    );
    const write = db.transaction(() => {
      for (const s of samples) {
        updated += update.run(s.to, s.platform, s.modelId, s.from).changes;
      }
    });
    write();
  }

  return { dryRun, total: samples.length, updated, samples };
}

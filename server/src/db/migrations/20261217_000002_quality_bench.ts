// Migration: quality micro-benchmark tables (Phase 4, OpenLLM quality-bench)
//
// DOWN: reversible (drops both tables; bench history is lost, routing is
// unaffected — bench results never feed routing, scoring or cooldowns).
//
// Two tables, mirroring OpenLLM's D1 quality_bench_runs /
// quality_bench_results:
//
//   quality_bench_runs — one row per weekly run. status 'running' while a
//     run is in flight, 'done' when it closes, 'error' when a DB failure
//     aborts it. A run killed mid-flight (timeout/deploy) stays 'running';
//     the weekly dispatch guard treats that as this week's run, so the
//     reader only trusts 'done' runs (see quality-bench.ts).
//   quality_bench_results — one row per (run, model, task). `passed` is
//     1/0; `error` holds the call failure (null when the call succeeded,
//     even when the answer failed the mechanical scorer — a wrong answer
//     is a fail, not an error).

import type { Db } from '../types.js';

export function up(db: Db): void {
  db.prepare(`
    CREATE TABLE IF NOT EXISTS quality_bench_runs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      started_at TEXT NOT NULL DEFAULT (datetime('now')),
      finished_at TEXT,
      model_count INTEGER NOT NULL DEFAULT 0,
      task_count INTEGER NOT NULL DEFAULT 0,
      pass_count INTEGER NOT NULL DEFAULT 0,
      status TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'done', 'error'))
    )
  `).run();
  db.prepare(`
    CREATE TABLE IF NOT EXISTS quality_bench_results (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id INTEGER NOT NULL REFERENCES quality_bench_runs(id) ON DELETE CASCADE,
      platform TEXT NOT NULL,
      model_id TEXT NOT NULL,
      task TEXT NOT NULL,
      passed INTEGER NOT NULL DEFAULT 0,
      latency_ms INTEGER,
      error TEXT,
      requests INTEGER NOT NULL DEFAULT 0
    )
  `).run();
  db.prepare(`
    CREATE INDEX IF NOT EXISTS idx_quality_bench_results_run_id
      ON quality_bench_results (run_id)
  `).run();
}

export function down(db: Db): void {
  db.prepare('DROP TABLE IF EXISTS quality_bench_results').run();
  db.prepare('DROP TABLE IF EXISTS quality_bench_runs').run();
}

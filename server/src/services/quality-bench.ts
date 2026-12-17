// quality-bench — weekly quality micro-benchmark (Phase 4, OpenLLM
// quality-bench, free-model-rotation B).
//
// The one signal the gateway's latency/error/intelligence metrics cannot
// see — answer quality drift on the models that actually serve auto
// traffic.
//
// Mechanism (ported from OpenLLM worker/src/services/quality-bench.ts):
// three frozen micro-tasks run against the Top-10 chat models by served
// calls in the last 7 days and write pass/fail + latency per (run, model,
// task) to SQLite. A read endpoint reports the latest runs and flags
// models that failed every task two runs in a row. Results never change
// routing by themselves — a flagged model is reported for a human to
// review.
//
// Differences from OpenLLM (recorded, not silent):
//   - Served calls come from request_attempts (outcome='ok') joined to
//     requests, not from a D1 call-analytics rollup. Upstream's
//     requests.served_model is NULL on most rows, so the attempts join is
//     the reliable source. Chat traffic only (requests.request_type =
//     'chat').
//   - Upstream models have no `kind` column (Phase 3 finding), so the
//     chat-capability filter uses the provider adapter's supportsChat
//     flag instead of `kind = 'chat' OR kind IS NULL`.
//   - Paid gate reuses the Phase 3 rule: a model is benched only when
//     paid_input_per_m / paid_output_per_m are both NULL or 0.
//   - Calls go through the probe path (provider-direct, like
//     model-probe.ts), never through the router — so bench traffic writes
//     no requests/request_attempts rows and cannot pollute next week's
//     Top-10 or the Phase 1 platform reliability pool. One honest
//     exception, same as model-probe traffic: adapters record quota
//     observations from provider responses (rate-limit headers) into
//     provider_quota_observations, and a header observation at confidence
//     1 can enter the router's headroom. Any response carrying
//     rate-limit headers writes such an observation — including an
//     ordinary successful call — so bench traffic can enter headroom on
//     successful calls too, bounded at ≤30 calls/week; the effect is
//     negligible, but the claim is "no requests/attempts rows, no
//     cooldowns, no fallback, no reliability-pool writes", not "zero
//     observable side effects". (The `origin: 'bench'` quota context is
//     currently unconsumed by the quota service, exactly like
//     model-probe's `origin: 'probe'`; threading it through the record
//     path would touch every provider call site and is out of scope.)
//   - Scheduling is an hourly in-process tick checking the Monday
//     02:00–03:00 UTC window (OpenLLM used the Workers cron tick in the
//     02:00–02:10 window). OFF by default: QUALITY_BENCH_ENABLED=1 turns
//     it on (same convention as MODEL_PROBE_ENABLED).
//
// Tasks are frozen: changing a prompt, an expected value, or a scorer is
// a diff with a reason, never a mid-flight tweak (a benchmark whose
// yardstick moves mid-series measures nothing).
//
// Cost ceiling: 10 models x 3 tasks = 30 calls per run, each prompt ~100
// input tokens, max_tokens 512. Worst case ~3k input + ~15k output
// tokens, all on free models.

import { getDb } from '../db/index.js';
import type { Db } from '../db/types.js';
import type { Scheduler } from '../lib/scheduler.js';
import { resolveProvider } from '../providers/index.js';
import { decrypt } from '../lib/crypto.js';
import { decryptProxyUrl } from '../lib/key-proxy.js';
import { withKeyProxy, withModelEgress } from '../lib/proxy.js';
import { getModelEgress } from './model-egress.js';
import { inferQuotaPoolKey } from './provider-quota.js';
import { sanitizeProviderErrorMessage } from '../lib/error-redaction.js';
import { providerLog } from '../lib/server-logs.js';

/** Weekly window: Monday 02:00–03:00 UTC. The hourly tick fires once
 * inside it; the once-per-week guard below decides whether that tick
 * runs, so a restart inside the window cannot double-run the week. */
export const QUALITY_BENCH_WEEKDAY = 1; // Monday (UTC)
export const QUALITY_BENCH_WINDOW_HOUR = 2;
export const QUALITY_BENCH_WINDOW_MINUTES = 60;

/** True when `now` falls in the weekly bench window. */
export function isQualityBenchWindow(now = Date.now()): boolean {
  const d = new Date(now);
  return (
    d.getUTCDay() === QUALITY_BENCH_WEEKDAY &&
    d.getUTCHours() === QUALITY_BENCH_WINDOW_HOUR &&
    d.getUTCMinutes() < QUALITY_BENCH_WINDOW_MINUTES
  );
}

/** Monday 00:00 UTC of the week `now` falls in, as a SQLite datetime
 * string ("YYYY-MM-DD HH:MM:SS", the same shape datetime('now')
 * writes into quality_bench_runs.started_at). */
export function qualityBenchWeekStart(now = Date.now()): string {
  const d = new Date(now);
  const monday = new Date(
    Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate() - ((d.getUTCDay() + 6) % 7), 0, 0, 0),
  );
  return monday.toISOString().replace('T', ' ').slice(0, 19);
}

/** True when a run already finished (status 'done') or is still in
 * flight (status 'running') this week. An 'error' run does not block a
 * retry — the next in-window tick (or a manual trigger) may run again.
 * A 'running' run does block: a run killed mid-flight stays 'running'
 * and a second concurrent run would duplicate ~30 upstream calls. */
export function hasQualityBenchRunThisWeek(db: Db, now = Date.now()): boolean {
  const row = db.prepare(
    "SELECT id FROM quality_bench_runs WHERE started_at >= ? AND status IN ('done', 'running') LIMIT 1",
  ).get(qualityBenchWeekStart(now)) as { id: unknown } | undefined;
  return row !== undefined;
}

/** How many Top-N models one run covers. */
export const QUALITY_BENCH_TOP_N = 10;

/** Output ceiling per task call (OpenLLM bound; floor is 64). */
export const QUALITY_BENCH_MAX_TOKENS = 512;

/** Per-call timeout: a bench call that takes longer reads as a failed
 * task, not as evidence about the model. Mirrors the probe posture. */
export const QUALITY_BENCH_TIMEOUT_MS = 60 * 1000;

export type QualityBenchTaskId = 'amount' | 'arithmetic' | 'json';

export interface QualityBenchTask {
  id: QualityBenchTaskId;
  prompt: string;
}

/**
 * Frozen task set (2026-12-09, verbatim from OpenLLM so scores stay
 * comparable with its round 2, 18/30). amount: extract a figure from a
 * Chinese sentence. arithmetic: one Chinese word problem with a unique
 * numeric answer. json: summarise a Chinese paragraph as JSON only,
 * with a keyword the summary must contain.
 */
export const QUALITY_BENCH_TASKS: QualityBenchTask[] = [
  {
    id: 'amount',
    prompt:
      '从下面这句话中抽取金额数字，只输出数字，不要其他文字：\n“本次订单总计人民币 1,234.56 元，已含税。”',
  },
  {
    id: 'arithmetic',
    prompt:
      '一个水池每分钟进水 12 升，同时每分钟排水 5 升，10 分钟后水池多了多少升？只输出数字，不要其他文字。',
  },
  {
    id: 'json',
    prompt:
      '请用 JSON 格式总结下面这段话，只输出 JSON，不要其他文字。JSON 须含 summary 字段。\n“2026 年 12 月 9 日，openllm 的 kind 回填重跑更新了 229 行，unknown 从 4507 降到 4278，image 从 154 升到 338。”',
  },
];

const QUALITY_BENCH_EXPECTED: Record<QualityBenchTaskId, number | string> = {
  amount: 1234.56,
  arithmetic: 70,
  json: '229',
};

/** First numeric token in text (commas allowed), or null when none. */
export function extractFirstNumber(text: string): number | null {
  const m = /-?\d[\d,]*(\.\d+)?/.exec(text);
  if (!m) return null;
  const n = Number(m[0].replace(/,/g, ''));
  return Number.isFinite(n) ? n : null;
}

/**
 * Mechanical scorers — no LLM judge. amount/arithmetic: the first
 * number in the reply must equal the expected value exactly. json: the
 * first {...} block must parse and its summary must contain the
 * expected keyword.
 */
export function scoreBenchTask(taskId: QualityBenchTaskId, text: string): boolean {
  const expected = QUALITY_BENCH_EXPECTED[taskId];
  if (taskId === 'json') {
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start < 0 || end <= start) return false;
    try {
      const parsed = JSON.parse(text.slice(start, end + 1)) as Record<string, unknown>;
      const summary = parsed.summary;
      return typeof summary === 'string' && summary.includes(String(expected));
    } catch {
      return false;
    }
  }
  const got = extractFirstNumber(text);
  return got !== null && got === (expected as number);
}

export interface QualityBenchModel {
  platform: string;
  modelId: string;
  modelDbId: number;
  keyId: number | null;
  requests: number;
}

interface ServedRow {
  platform: string;
  model_id: string;
  served: number;
}

interface CandidateRow {
  modelDbId: number;
  platform: string;
  modelId: string;
  boundKeyId: number | null;
  keyId: number;
  keyBaseUrl: string | null;
  served: number;
}

/**
 * Top-N chat models by served calls in the last 7 days: successful
 * attempts (request_attempts outcome='ok', chat requests only), most
 * served first, then kept only when the catalog row says the model is
 * enabled and free-priced, the provider adapter serves chat, and the
 * platform has an enabled healthy/unknown key.
 *
 * 2x overfetch window: the filters below may drop candidates, so the
 * top `limit` served models are not necessarily the top `limit`
 * benchable ones. If the window is mostly filtered out, the run benches
 * fewer models — visible in the run row's model_count, not silently
 * padded. A model with no usable key, a paid price, or a non-chat
 * adapter is skipped, not benched.
 */
export function selectQualityBenchModels(db: Db, limit: number = QUALITY_BENCH_TOP_N): QualityBenchModel[] {
  const served = db.prepare(`
    SELECT a.platform, a.model_id, COUNT(*) AS served
      FROM request_attempts a
      JOIN requests r ON r.id = a.request_id
     WHERE a.outcome = 'ok' AND r.request_type = 'chat'
       AND r.created_at >= datetime('now', '-7 days')
     GROUP BY a.platform, a.model_id
     ORDER BY served DESC, a.platform ASC, a.model_id ASC
     LIMIT ?
  `).all(limit * 2) as ServedRow[];
  if (served.length === 0) return [];

  // One lookup per served candidate (OpenLLM shape): enabled + free
  // catalog row, then the bound key when one is set and usable, else
  // the first enabled healthy/unknown key of the platform. The bound
  // key sorts first so a model bound to a specific key benches on it.
  const picked: QualityBenchModel[] = [];
  const seen = new Set<string>();
  for (const row of served) {
    if (picked.length >= limit) break;
    const key = `${row.platform}|${row.model_id}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const candidates = db.prepare(`
      SELECT m.id AS modelDbId, m.platform, m.model_id AS modelId,
             m.key_id AS boundKeyId, k.id AS keyId, k.base_url AS keyBaseUrl
        FROM models m
        JOIN api_keys k ON k.platform = m.platform
                       AND k.enabled = 1 AND k.status IN ('healthy', 'unknown')
       WHERE m.platform = ? AND m.model_id = ? AND m.enabled = 1
         AND (m.paid_input_per_m IS NULL OR m.paid_input_per_m = 0)
         AND (m.paid_output_per_m IS NULL OR m.paid_output_per_m = 0)
       ORDER BY (k.id = m.key_id) DESC, k.id ASC
       LIMIT 1
    `).all(row.platform, row.model_id) as CandidateRow[];
    if (candidates.length === 0) continue;
    const candidate = candidates[0];
    // No `kind` column upstream: chat capability comes from the
    // provider adapter (search/speech/decision adapters refuse chat).
    const provider = resolveProvider(candidate.platform as never, candidate.keyBaseUrl ?? undefined);
    if (!provider || !provider.supportsChat) continue;
    // The candidate query already orders the bound key first when it is
    // usable (healthy + enabled), so candidate.keyId IS the bound key in
    // that case — and the first healthy key otherwise. Never take
    // models.key_id directly: a bound key that has since been disabled
    // or gone error would otherwise be benched and fail every task.
    picked.push({
      platform: candidate.platform,
      modelId: candidate.modelId,
      modelDbId: candidate.modelDbId,
      keyId: candidate.keyId,
      requests: row.served,
    });
  }
  return picked;
}

export interface BenchCallOutcome {
  ok: boolean;
  latencyMs: number;
  text?: string;
  error?: string;
}

/** One task call against one model through the probe path. */
export type BenchCallFn = (
  model: QualityBenchModel,
  task: QualityBenchTask,
) => Promise<BenchCallOutcome>;

/** Plain text out of a chat completion: string content as-is, part
 * lists joined on their text parts. */
export function extractBenchText(response: unknown): string | null {
  const content = (response as { choices?: Array<{ message?: { content?: unknown } }> } | null)
    ?.choices?.[0]?.message?.content;
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    const parts = content
      .filter((p): p is { type: string; text?: unknown } => typeof p === 'object' && p !== null)
      .filter((p) => p.type === 'text' && typeof p.text === 'string')
      .map((p) => p.text as string);
    return parts.length > 0 ? parts.join('') : null;
  }
  return null;
}

async function defaultCallModel(
  model: QualityBenchModel,
  task: QualityBenchTask,
  resolveProviderFn: typeof resolveProvider = resolveProvider,
): Promise<BenchCallOutcome> {
  const started = Date.now();
  const db = getDb();
  // The key row is re-read per call (same as model-probe's probeChat):
  // a key disabled mid-run must not keep serving bench calls.
  const keyRow = db.prepare(
    'SELECT * FROM api_keys WHERE id = ? AND enabled = 1',
  ).get(model.keyId) as
    | { id: number; platform: string; encrypted_key?: string; iv?: string; auth_tag?: string; base_url?: string | null }
    | undefined;
  if (!keyRow) return { ok: false, latencyMs: Date.now() - started, error: 'key not found or disabled' };
  const provider = resolveProviderFn(model.platform as never, keyRow.base_url ?? undefined);
  if (!provider) return { ok: false, latencyMs: Date.now() - started, error: `no provider adapter for ${model.platform}` };
  if (!provider.supportsChat) return { ok: false, latencyMs: Date.now() - started, error: `provider ${model.platform} does not serve chat` };
  try {
    // Decrypt inside the try: a corrupt credential must surface as a
    // sanitized call error, never as a raw exception (the run loop
    // stores call errors verbatim in quality_bench_results.error).
    // Keyless providers store encrypt('no-key') as the sentinel row
    // (all three credential columns are NOT NULL); decrypting it
    // yields 'no-key' and the adapter omits the Authorization header
    // (lib/credential.ts isAnonymousCredential) — there is no
    // no-credential-data row shape to special-case.
    const apiKey = decrypt(keyRow.encrypted_key as string, keyRow.iv as string, keyRow.auth_tag as string);
    // Probe path, mirroring model-probe.ts probeChat: through the key's
    // own proxy and the model's own egress route, never through the
    // router — bench traffic must not write requests/request_attempts
    // rows or touch scoring, cooldowns or fallback.
    const response = await withModelEgress(getModelEgress(db, model.modelDbId), () =>
      withKeyProxy(decryptProxyUrl(keyRow as never), () =>
        provider.chatCompletion(
          apiKey,
          [{ role: 'user', content: task.prompt }],
          model.modelId,
          {
            max_tokens: QUALITY_BENCH_MAX_TOKENS,
            // temperature 0: frozen tasks + mechanical scoring only
            // compare week over week when decoding is deterministic.
            temperature: 0,
            timeoutMs: QUALITY_BENCH_TIMEOUT_MS,
          },
          {
            platform: model.platform as never,
            keyId: keyRow.id,
            quotaPoolKey: inferQuotaPoolKey(model.platform as never, null),
            endpoint: 'chat',
            origin: 'bench',
          },
        ),
      ),
    );
    const text = extractBenchText(response);
    if (text === null) return { ok: false, latencyMs: Date.now() - started, error: 'empty completion' };
    return { ok: true, latencyMs: Date.now() - started, text };
  } catch (err) {
    const message = sanitizeProviderErrorMessage(err instanceof Error ? err.message : String(err));
    return { ok: false, latencyMs: Date.now() - started, error: message };
  }
}

/** Test seam: the provider-direct call above, exported so tests can
 * exercise the keyless/decrypt paths with a stubbed adapter. */
export { defaultCallModel };

export interface QualityBenchModelResult {
  platform: string;
  modelId: string;
  requests: number;
  passed: number;
  total: number;
  results: Array<{
    task: QualityBenchTaskId;
    passed: boolean;
    latencyMs: number | null;
    error?: string;
  }>;
}

export interface QualityBenchRunResult {
  dryRun: boolean;
  runId: number | null;
  models: number;
  tasks: number;
  calls: number;
  passed: number;
  perModel: QualityBenchModelResult[];
}

/**
 * One bench run. Dry-run only selects the models and reports what
 * would be called — no model calls, no writes. A real run creates a
 * run row, calls every (model, task) in order (a failure in one call
 * is recorded as an error row and never aborts the run), writes each
 * result row as soon as its call finishes (a run killed mid-way keeps
 * its partial results instead of losing the whole round), and closes
 * the run row with the actual counts. A DB failure marks the run
 * 'error' (best effort) and throws — on the DB-failure path a run never
 * stays 'running' forever. (A run killed mid-flight by a timeout or
 * deploy stays 'running' — the dispatch guard treats that as this
 * week's run. The reader only trusts 'done' runs.)
 */
export async function runQualityBench(opts: {
  dryRun: boolean;
  callModel?: BenchCallFn;
  /** Test seam: stub the adapter lookup used by the default call path. */
  resolveProvider?: typeof resolveProvider;
}): Promise<QualityBenchRunResult> {
  const { dryRun } = opts;
  const callModel =
    opts.callModel ?? ((m, t) => defaultCallModel(m, t, opts.resolveProvider ?? resolveProvider));
  const db = getDb();
  const models = selectQualityBenchModels(db);
  const tasks = QUALITY_BENCH_TASKS;
  if (dryRun) {
    return {
      dryRun: true,
      runId: null,
      models: models.length,
      tasks: tasks.length,
      calls: models.length * tasks.length,
      passed: 0,
      perModel: models.map((m) => ({
        platform: m.platform,
        modelId: m.modelId,
        requests: m.requests,
        passed: 0,
        total: tasks.length,
        results: [],
      })),
    };
  }
  const inserted = db
    .prepare('INSERT INTO quality_bench_runs (model_count, task_count) VALUES (?, ?)')
    .run(models.length, tasks.length);
  const runId = Number(inserted.lastInsertRowid);
  if (!runId) throw new Error('quality_bench_runs insert returned no id');
  const perModel: QualityBenchModelResult[] = [];
  let passed = 0;
  try {
    for (const m of models) {
      const results: QualityBenchModelResult['results'] = [];
      let modelPassed = 0;
      for (const task of tasks) {
        let outcome: BenchCallOutcome;
        try {
          outcome = await callModel(m, task);
        } catch (e) {
          outcome = {
            ok: false,
            latencyMs: 0,
            error: e instanceof Error ? e.message : String(e),
          };
        }
        const taskPassed = outcome.ok && outcome.text !== undefined && scoreBenchTask(task.id, outcome.text);
        if (taskPassed) {
          modelPassed++;
          passed++;
        }
        results.push({
          task: task.id,
          passed: taskPassed,
          latencyMs: outcome.latencyMs ?? null,
          ...(outcome.ok ? {} : { error: outcome.error ?? 'call failed' }),
        });
        db.prepare(
          'INSERT INTO quality_bench_results (run_id, platform, model_id, task, passed, latency_ms, error, requests) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
        ).run(
          runId,
          m.platform,
          m.modelId,
          task.id,
          taskPassed ? 1 : 0,
          outcome.latencyMs ?? null,
          outcome.ok ? null : (outcome.error ?? 'call failed'),
          m.requests,
        );
      }
      perModel.push({
        platform: m.platform,
        modelId: m.modelId,
        requests: m.requests,
        passed: modelPassed,
        total: tasks.length,
        results,
      });
    }
    // Inside the try: if this closing UPDATE itself fails, the catch
    // below marks the run 'error' instead of leaving it 'running'
    // forever.
    db.prepare(
      "UPDATE quality_bench_runs SET finished_at = datetime('now'), pass_count = ?, status = 'done' WHERE id = ?",
    ).run(passed, runId);
  } catch (e) {
    // DB failure mid-run: mark the run 'error' so it never masquerades
    // as an in-progress run for the reader; best effort, then rethrow.
    try {
      db.prepare(
        "UPDATE quality_bench_runs SET finished_at = datetime('now'), pass_count = ?, status = 'error' WHERE id = ?",
      ).run(passed, runId);
    } catch {
      // The DB is down — nothing more can be recorded.
    }
    throw e;
  }
  return {
    dryRun: false,
    runId,
    models: models.length,
    tasks: tasks.length,
    calls: models.length * tasks.length,
    passed,
    perModel,
  };
}

export interface QualityBenchReadResult {
  runs: Array<{
    id: number;
    startedAt: string;
    finishedAt: string | null;
    modelCount: number;
    taskCount: number;
    passCount: number;
    status: string;
  }>;
  latest: QualityBenchModelResult[] | null;
  /** The run id `latest` came from (null when no DONE run exists).
   * The header must display this run, not runs[0]: when the newest
   * runs are all non-done, runs[0] is a running/error run while the
   * table shows an older done run. */
  latestRunId: number | null;
  /** Models that failed every task in the latest DONE run AND the done
   * run before it — the "2 weeks in a row" flag, reported for review,
   * never auto-applied. */
  allFailStreak: Array<{ platform: string; modelId: string; runs: number }>;
}

/**
 * Latest runs + the latest DONE run's per-model detail + all-fail
 * streaks. A 'running' (killed) or 'error' run is listed in `runs`
 * but never supplies `latest` or the streak — otherwise a stuck run
 * would silently swallow a week of flags.
 */
export function readQualityBench(opts: { runs?: number } = {}): QualityBenchReadResult {
  const db = getDb();
  const limit = Math.min(Math.max(opts.runs ?? 4, 1), 12);
  const runRows = db.prepare(
    'SELECT id, started_at, finished_at, model_count, task_count, pass_count, status FROM quality_bench_runs ORDER BY id DESC LIMIT ?',
  ).all(limit) as Array<Record<string, unknown>>;
  const runs = runRows.map((r) => ({
    id: Number(r.id),
    startedAt: String(r.started_at),
    finishedAt: r.finished_at == null ? null : String(r.finished_at),
    modelCount: Number(r.model_count),
    taskCount: Number(r.task_count),
    passCount: Number(r.pass_count),
    status: String(r.status),
  }));
  if (runs.length === 0) return { runs: [], latest: null, latestRunId: null, allFailStreak: [] };
  // Latest DONE run only; 'running'/'error' runs never stand in.
  // Queried separately from the run list: when the latest `limit` runs
  // are all non-done, an older done run still supplies `latest`.
  const doneRows = db.prepare(
    "SELECT id FROM quality_bench_runs WHERE status = 'done' ORDER BY id DESC LIMIT 2",
  ).all() as Array<{ id: number }>;
  if (doneRows.length === 0) return { runs, latest: null, latestRunId: null, allFailStreak: [] };
  const latestId = doneRows[0].id;
  const detailRows = db.prepare(
    'SELECT platform, model_id, task, passed, latency_ms, error, requests FROM quality_bench_results WHERE run_id = ? ORDER BY platform, model_id, task',
  ).all(latestId) as Array<Record<string, unknown>>;
  const byModel = new Map<string, QualityBenchModelResult>();
  for (const r of detailRows) {
    const key = `${String(r.platform)}|${String(r.model_id)}`;
    let entry = byModel.get(key);
    if (!entry) {
      entry = {
        platform: String(r.platform),
        modelId: String(r.model_id),
        requests: Number(r.requests ?? 0),
        passed: 0,
        total: 0,
        results: [],
      };
      byModel.set(key, entry);
    }
    const passedRow = Number(r.passed) === 1;
    if (passedRow) entry.passed++;
    entry.total++;
    entry.results.push({
      task: String(r.task) as QualityBenchTaskId,
      passed: passedRow,
      latencyMs: r.latency_ms == null ? null : Number(r.latency_ms),
      ...(r.error != null ? { error: String(r.error) } : {}),
    });
  }
  const latest = [...byModel.values()];
  const allFailStreak: QualityBenchReadResult['allFailStreak'] = [];
  if (doneRows.length >= 2) {
    const prevId = doneRows[1].id;
    const prevRows = db.prepare(
      'SELECT platform, model_id, SUM(passed) AS p, COUNT(*) AS n FROM quality_bench_results WHERE run_id = ? GROUP BY platform, model_id',
    ).all(prevId) as Array<Record<string, unknown>>;
    const prevAllFail = new Set(
      prevRows
        .filter((r) => Number(r.p) === 0 && Number(r.n) > 0)
        .map((r) => `${String(r.platform)}|${String(r.model_id)}`),
    );
    for (const m of latest) {
      if (m.total > 0 && m.passed === 0 && prevAllFail.has(`${m.platform}|${m.modelId}`)) {
        allFailStreak.push({ platform: m.platform, modelId: m.modelId, runs: 2 });
      }
    }
  }
  return { runs, latest, latestRunId: latestId, allFailStreak };
}

// ── Scheduling ───────────────────────────────────────────────────────────────

// Overlap guard, same shape as model-probe's runGuardedPass: a second
// trigger while a run is in flight joins the in-flight run instead of
// duplicating ~30 upstream calls. Split by dryRun: a dry run only
// selects models (no calls, no writes), so it must not block — or be
// mistaken for — a real run. Without the split, a tick firing during a
// dryRun POST would join the dry run and log a bogus "weekly run #null
// done", and a real POST during a dry run would 409 for no reason.
let runInFlight: Promise<QualityBenchRunResult> | null = null;
let dryRunInFlight: Promise<QualityBenchRunResult> | null = null;

function runGuardedBench(
  dryRun = false,
  callModel?: BenchCallFn,
  resolveProviderFn?: typeof resolveProvider,
): Promise<QualityBenchRunResult> {
  if (dryRun) {
    if (dryRunInFlight) return dryRunInFlight;
    dryRunInFlight = runQualityBench({ dryRun, callModel, resolveProvider: resolveProviderFn }).finally(() => {
      dryRunInFlight = null;
    });
    return dryRunInFlight;
  }
  if (runInFlight) return runInFlight;
  runInFlight = runQualityBench({ dryRun, callModel, resolveProvider: resolveProviderFn }).finally(() => {
    runInFlight = null;
  });
  return runInFlight;
}

/** Exported so the manual trigger route shares the scheduler's guard:
 * a POST while a real run is in flight joins that run (409 fast-path in
 * the route answers first). Without this the route's
 * isQualityBenchRunning() check would be a race — two parallel POSTs
 * would both see "not running" and both start a run. */
export { runGuardedBench };

/** True when a real (non-dryRun) bench run is currently in flight
 * (manual trigger guard). A dry run in flight does not block a real
 * trigger: it makes no calls and writes nothing. */
export function isQualityBenchRunning(): boolean {
  return runInFlight !== null;
}

const QUALITY_BENCH_TICK_MS = 60 * 60 * 1000;

let cancelBenchJob: (() => void) | null = null;

export function startQualityBench(scheduler: Scheduler): void {
  if (cancelBenchJob) return;
  if (process.env.QUALITY_BENCH_ENABLED !== '1') return;
  console.log('[QualityBench] starting weekly quality micro-benchmark (Mondays 02:00–03:00 UTC)');
  cancelBenchJob = scheduler.every(
    QUALITY_BENCH_TICK_MS,
    async () => {
      if (!isQualityBenchWindow()) return;
      const db = getDb();
      if (hasQualityBenchRunThisWeek(db)) return;
      try {
        const result = await runGuardedBench(false);
        providerLog('info', `[QualityBench] weekly run #${result.runId} done: ${result.passed}/${result.calls} passed`, {
          event: 'quality_bench_done',
        });
      } catch (err) {
        console.error('[QualityBench] weekly run failed:', err);
      }
    },
    { name: 'quality-bench' },
  );
}

export function stopQualityBench(): void {
  if (cancelBenchJob) {
    cancelBenchJob();
    cancelBenchJob = null;
  }
}

/** Test seam: drop the in-flight guard state. */
export function resetQualityBenchState(): void {
  runInFlight = null;
  dryRunInFlight = null;
}

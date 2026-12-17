// Quality micro-benchmark (Phase 4, OpenLLM quality-bench).
//
// Covers the frozen scorers (verbatim OpenLLM expectations), the weekly
// window + once-per-week guard, Top-N selection from served attempts,
// and the run/read flow with a stubbed call — no network. The default
// provider-direct call path is NOT exercised here (it needs a live key);
// the acceptance runs on Altare cover it.

import { describe, it, expect, beforeAll } from 'vitest';
import { initDb, getDb } from '../../db/index.js';
import { encrypt } from '../../lib/crypto.js';
import {
  QUALITY_BENCH_TASKS,
  extractFirstNumber,
  scoreBenchTask,
  extractBenchText,
  selectQualityBenchModels,
  runQualityBench,
  runGuardedBench,
  resetQualityBenchState,
  defaultCallModel,
  readQualityBench,
  hasQualityBenchRunThisWeek,
  isQualityBenchWindow,
  qualityBenchWeekStart,
  type BenchCallFn,
  type QualityBenchModel,
} from '../../services/quality-bench.js';

describe('extractFirstNumber', () => {
  it('finds the first number, commas allowed', () => {
    expect(extractFirstNumber('Total: 1,234.56 yuan')).toBe(1234.56);
    expect(extractFirstNumber('70 liters')).toBe(70);
    expect(extractFirstNumber('-3.5 degrees')).toBe(-3.5);
  });

  it('returns null when there is no number', () => {
    expect(extractFirstNumber('no digits here')).toBeNull();
    expect(extractFirstNumber('')).toBeNull();
  });
});

describe('scoreBenchTask', () => {
  it('amount: the first number must equal 1234.56 exactly', () => {
    expect(scoreBenchTask('amount', '1234.56')).toBe(true);
    expect(scoreBenchTask('amount', 'Total: 1,234.56 yuan')).toBe(true);
    expect(scoreBenchTask('amount', '1234.57')).toBe(false);
    expect(scoreBenchTask('amount', 'no number')).toBe(false);
  });

  it('arithmetic: the first number must equal 70 exactly', () => {
    expect(scoreBenchTask('arithmetic', '70')).toBe(true);
    expect(scoreBenchTask('arithmetic', '70 liters')).toBe(true);
    expect(scoreBenchTask('arithmetic', '75')).toBe(false);
    expect(scoreBenchTask('arithmetic', 'The answer is 70.')).toBe(true);
  });

  it('json: the first {...} block must parse and its summary must contain 229', () => {
    expect(scoreBenchTask('json', '{"summary": "kind 回填更新了 229 行"}')).toBe(true);
    expect(scoreBenchTask('json', 'Here it is: {"summary": "更新了 229 行"} done')).toBe(true);
    expect(scoreBenchTask('json', '{"summary": "更新了 100 行"}')).toBe(false);
    expect(scoreBenchTask('json', '{"other": "229"}')).toBe(false);
    expect(scoreBenchTask('json', 'not json at all')).toBe(false);
    expect(scoreBenchTask('json', '{"summary": "229",}')).toBe(false);
  });

  it('the frozen task set is 3 tasks with the OpenLLM prompts', () => {
    expect(QUALITY_BENCH_TASKS.map((t) => t.id)).toEqual(['amount', 'arithmetic', 'json']);
    expect(QUALITY_BENCH_TASKS[0].prompt).toContain('1,234.56');
    expect(QUALITY_BENCH_TASKS[1].prompt).toContain('12 升');
    expect(QUALITY_BENCH_TASKS[2].prompt).toContain('summary');
  });

  it('locks the first-number / substring edges (P2-1: not bugs, pinned behavior)', () => {
    // Malformed thousands separators still parse as a number.
    expect(extractFirstNumber('1,2,34.56')).toBe(1234.56);
    expect(scoreBenchTask('amount', '1,2,34.56')).toBe(true);
    // json checks a substring, so 2290 / 1229 contain '229'.
    expect(scoreBenchTask('json', '{"summary": "更新了 2290 行"}')).toBe(true);
    expect(scoreBenchTask('json', '{"summary": "更新了 1229 行"}')).toBe(true);
  });
});

describe('extractBenchText', () => {
  it('takes string content as-is', () => {
    expect(extractBenchText({ choices: [{ message: { content: '70' } }] })).toBe('70');
  });

  it('joins text parts', () => {
    expect(
      extractBenchText({ choices: [{ message: { content: [{ type: 'text', text: '12' }, { type: 'text', text: '34' }] } }] }),
    ).toBe('1234');
  });

  it('returns null when there is no usable content', () => {
    expect(extractBenchText({ choices: [] })).toBeNull();
    expect(extractBenchText({ choices: [{ message: { content: null } }] })).toBeNull();
    expect(extractBenchText(null)).toBeNull();
  });
});

describe('weekly window and guard', () => {
  it('isQualityBenchWindow covers Monday 02:00–03:00 UTC only', () => {
    // 2026-12-14 is a Monday.
    expect(isQualityBenchWindow(Date.UTC(2026, 11, 14, 2, 0))).toBe(true);
    expect(isQualityBenchWindow(Date.UTC(2026, 11, 14, 2, 59))).toBe(true);
    expect(isQualityBenchWindow(Date.UTC(2026, 11, 14, 3, 0))).toBe(false);
    expect(isQualityBenchWindow(Date.UTC(2026, 11, 14, 1, 59))).toBe(false);
    expect(isQualityBenchWindow(Date.UTC(2026, 11, 15, 2, 30))).toBe(false);
  });

  it('qualityBenchWeekStart is the Monday 00:00 UTC of the same week', () => {
    expect(qualityBenchWeekStart(Date.UTC(2026, 11, 16, 15, 0))).toBe('2026-12-14 00:00:00');
    expect(qualityBenchWeekStart(Date.UTC(2026, 11, 14, 2, 30))).toBe('2026-12-14 00:00:00');
  });
});

describe('selectQualityBenchModels + run + read', () => {
  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    const db = getDb();
    const insertKey = db.prepare(
      `INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled, base_url)
       VALUES (?, 'k', 'enc', 'iv', 'tag', 'healthy', 1, NULL)`,
    );
    for (const p of ['nvidia', 'groq', 'kilo', 'radeon']) insertKey.run(p);
    // A disabled key on its own platform: models there have no usable key.
    db.prepare(
      `INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled, base_url)
       VALUES ('ovh', 'k', 'enc', 'iv', 'tag', 'healthy', 0, NULL)`,
    ).run();
    // A disabled nvidia key (id 6) that model-a is bound to: selection
    // must fall back to the healthy nvidia key, not bench the dead one.
    db.prepare(
      `INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled, base_url)
       VALUES ('nvidia', 'k-dead', 'enc', 'iv', 'tag', 'healthy', 0, NULL)`,
    ).run();
    // A keyless kilo sentinel row (id 7): encrypt('no-key'), the same
    // row the Keys page's keyless "Enable" creates — credential columns
    // are NOT NULL, so there is no NULL-credential row shape.
    const noKey = encrypt('no-key');
    db.prepare(
      `INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled, base_url)
       VALUES ('kilo', 'k-keyless', ?, ?, ?, 'healthy', 1, NULL)`,
    ).run(noKey.encrypted, noKey.iv, noKey.authTag);
    // freetts (id 8): healthy key, but the adapter refuses chat.
    insertKey.run('freetts');

    const insertModel = db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, paid_output_per_m, enabled)
       VALUES (?, ?, 'M', 50, 50, NULL, ?, ?, 1)`,
    );
    insertModel.run('nvidia', 'model-a', null, null);
    insertModel.run('groq', 'model-b', null, null);
    insertModel.run('kilo', 'model-c', null, null);
    insertModel.run('radeon', 'model-paid', 0.01, 0.01);
    insertModel.run('ovh', 'model-nokey', null, null);
    insertModel.run('freetts', 'model-voice', null, null);
    db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, paid_output_per_m, enabled)
       VALUES ('nvidia', 'model-disabled', 'M', 50, 50, NULL, NULL, NULL, 0)`,
    ).run();
    db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, paid_output_per_m, enabled, key_id)
       VALUES ('kilo', 'model-keyless', 'M', 50, 50, NULL, NULL, NULL, 1, 7)`,
    ).run();
    // model-a is bound to the dead nvidia key (id 6); model-b is bound
    // to its healthy groq key (id 2).
    db.prepare('UPDATE models SET key_id = 6 WHERE model_id = ?').run('model-a');
    db.prepare('UPDATE models SET key_id = 2 WHERE model_id = ?').run('model-b');

    // Served history: model-a 8 ok, model-b 6 ok, model-c 4 ok, paid 10
    // ok (must be skipped despite the most calls), disabled 5 ok
    // (skipped), nokey 5 ok (skipped — no usable key), plus error-only
    // attempts for model-a (must not count toward served).
    const insertRequest = db.prepare(
      `INSERT INTO requests (platform, model_id, status, input_tokens, output_tokens, latency_ms, request_type, created_at)
       VALUES (?, ?, 'success', 1, 1, 10, 'chat', datetime('now'))`,
    );
    const insertAttempt = db.prepare(
      `INSERT INTO request_attempts (request_id, ordinal, platform, model_id, key_ordinal, outcome, start_offset_ms, duration_ms)
       VALUES (?, 0, ?, ?, 0, ?, 0, 10)`,
    );
    const serve = (platform: string, modelId: string, ok: number, errors = 0) => {
      for (let i = 0; i < ok + errors; i++) {
        const req = insertRequest.run(platform, modelId);
        insertAttempt.run(Number(req.lastInsertRowid), platform, modelId, i < ok ? 'ok' : 'rate_limited');
      }
    };
    serve('nvidia', 'model-a', 8, 2);
    serve('groq', 'model-b', 6);
    serve('kilo', 'model-c', 4);
    serve('radeon', 'model-paid', 10);
    serve('nvidia', 'model-disabled', 5);
    serve('ovh', 'model-nokey', 5);
    // 7 served calls on a non-chat adapter: must be skipped even though
    // it would rank second by volume.
    serve('freetts', 'model-voice', 7);
    // One stale success (>7 days) for model-c: must not count.
    const stale = db.prepare(
      `INSERT INTO requests (platform, model_id, status, input_tokens, output_tokens, latency_ms, request_type, created_at)
       VALUES ('kilo', 'model-c', 'success', 1, 1, 10, 'chat', datetime('now', '-8 days'))`,
    ).run();
    insertAttempt.run(Number(stale.lastInsertRowid), 'kilo', 'model-c', 'ok');
  });

  it('selects Top-N by served calls, served order, skipping paid/disabled/keyless/non-chat', () => {
    const models = selectQualityBenchModels(getDb());
    expect(models.map((m) => `${m.platform}/${m.modelId}`)).toEqual([
      'nvidia/model-a',
      'groq/model-b',
      'kilo/model-c',
    ]);
    expect(models.map((m) => m.requests)).toEqual([8, 6, 4]);
    expect(models.every((m) => m.keyId !== null)).toBe(true);
  });

  it('a bound key that died falls back to the healthy platform key; a healthy bound key is used', () => {
    const models = selectQualityBenchModels(getDb());
    // model-a is bound to disabled nvidia key 6 → healthy nvidia key 1.
    expect(models.find((m) => m.modelId === 'model-a')!.keyId).toBe(1);
    // model-b is bound to healthy groq key 2 → the bound key itself.
    expect(models.find((m) => m.modelId === 'model-b')!.keyId).toBe(2);
  });

  it('hasQualityBenchRunThisWeek: done/running block, error and last week do not', () => {
    const db = getDb();
    expect(hasQualityBenchRunThisWeek(db)).toBe(false);
    db.prepare(
      `INSERT INTO quality_bench_runs (started_at, finished_at, model_count, task_count, pass_count, status)
       VALUES (datetime('now', '-8 days'), datetime('now', '-8 days'), 3, 3, 9, 'done')`,
    ).run();
    expect(hasQualityBenchRunThisWeek(db)).toBe(false);
    db.prepare(
      `INSERT INTO quality_bench_runs (started_at, finished_at, model_count, task_count, pass_count, status)
       VALUES (datetime('now'), datetime('now'), 3, 3, 0, 'error')`,
    ).run();
    expect(hasQualityBenchRunThisWeek(db)).toBe(false);
    db.prepare(
      `INSERT INTO quality_bench_runs (started_at, finished_at, model_count, task_count, pass_count, status)
       VALUES (datetime('now'), datetime('now'), 3, 3, 9, 'done')`,
    ).run();
    expect(hasQualityBenchRunThisWeek(db)).toBe(true);
    db.prepare("DELETE FROM quality_bench_runs WHERE status = 'done' AND started_at >= datetime('now', '-1 day')").run();
    expect(hasQualityBenchRunThisWeek(db)).toBe(false);
  });

  it('dryRun selects models and writes nothing', async () => {
    const db = getDb();
    let calls = 0;
    const stub: BenchCallFn = async () => {
      calls++;
      return { ok: true, latencyMs: 1, text: 'x' };
    };
    const result = await runQualityBench({ dryRun: true, callModel: stub });
    expect(result.dryRun).toBe(true);
    expect(result.runId).toBeNull();
    expect(result.models).toBe(3);
    expect(result.calls).toBe(9);
    expect(calls).toBe(0);
    expect((db.prepare('SELECT COUNT(*) AS c FROM quality_bench_runs').get() as { c: number }).c).toBe(2);
  });

  it('a real run scores per task, records failures, and closes done', async () => {
    const db = getDb();
    const stub: BenchCallFn = async (_model, task) => {
      // amount right, arithmetic wrong, json right.
      if (task.id === 'amount') return { ok: true, latencyMs: 100, text: '1234.56' };
      if (task.id === 'arithmetic') return { ok: true, latencyMs: 200, text: '75' };
      return { ok: true, latencyMs: 300, text: '{"summary": "kind 回填更新了 229 行"}' };
    };
    const result = await runQualityBench({ dryRun: false, callModel: stub });
    expect(result.dryRun).toBe(false);
    expect(result.runId).toBeGreaterThan(0);
    expect(result.models).toBe(3);
    expect(result.calls).toBe(9);
    expect(result.passed).toBe(6);
    expect(result.perModel.map((m) => m.passed)).toEqual([2, 2, 2]);
    const runRow = db.prepare('SELECT status, pass_count FROM quality_bench_runs WHERE id = ?').get(result.runId) as {
      status: string;
      pass_count: number;
    };
    expect(runRow.status).toBe('done');
    expect(runRow.pass_count).toBe(6);
    expect((db.prepare('SELECT COUNT(*) AS c FROM quality_bench_results WHERE run_id = ?').get(result.runId) as { c: number }).c).toBe(9);
    // A call failure is an error row, not an abort: the run still closes.
    const failing: BenchCallFn = async (_model, task) =>
      task.id === 'json' ? { ok: false, latencyMs: 5, error: 'boom 429' } : { ok: true, latencyMs: 5, text: '1234.56' };
    const result2 = await runQualityBench({ dryRun: false, callModel: failing });
    expect(result2.passed).toBe(3); // amount passes x3 models; arithmetic text is wrong; json errors
    const errorRows = db.prepare(
      "SELECT COUNT(*) AS c FROM quality_bench_results WHERE run_id = ? AND error IS NOT NULL",
    ).get(result2.runId) as { c: number };
    expect(errorRows.c).toBe(3);
  });

  it('readQualityBench returns the latest done run and the all-fail streak', async () => {
    // Two done runs where model-c fails every task both times.
    const allFail: BenchCallFn = async (model, task) => {
      if (model.modelId === 'model-c') return { ok: true, latencyMs: 5, text: 'wrong' };
      return { ok: true, latencyMs: 5, text: task.id === 'json' ? '{"summary": "229 行"}' : task.id === 'amount' ? '1234.56' : '70' };
    };
    await runQualityBench({ dryRun: false, callModel: allFail });
    await runQualityBench({ dryRun: false, callModel: allFail });
    const read = readQualityBench();
    expect(read.runs.length).toBeGreaterThanOrEqual(2);
    expect(read.runs[0].status).toBe('done');
    expect(read.latest).not.toBeNull();
    expect(read.latest!.find((m) => m.modelId === 'model-c')!.passed).toBe(0);
    expect(read.latest!.find((m) => m.modelId === 'model-a')!.passed).toBe(3);
    expect(read.allFailStreak).toEqual([{ platform: 'kilo', modelId: 'model-c', runs: 2 }]);
  });

  it('a stub that throws is recorded as an error row, not an abort', async () => {
    const throwing: BenchCallFn = async () => {
      throw new Error('network down');
    };
    const result = await runQualityBench({ dryRun: false, callModel: throwing });
    expect(result.passed).toBe(0);
    expect(result.calls).toBe(9);
    const read = readQualityBench();
    expect(read.runs[0].status).toBe('done');
    expect(read.latest!.every((m) => m.passed === 0)).toBe(true);
  });

  it('concurrent runGuardedBench calls share one run (P0-1)', async () => {
    resetQualityBenchState();
    const db = getDb();
    let calls = 0;
    const slow: BenchCallFn = async () => {
      calls++;
      await new Promise((r) => setTimeout(r, 30));
      return { ok: true, latencyMs: 1, text: '1234.56' };
    };
    const before = (db.prepare('SELECT COUNT(*) AS c FROM quality_bench_runs').get() as { c: number }).c;
    const [r1, r2] = await Promise.all([runGuardedBench(false, slow), runGuardedBench(false, slow)]);
    expect(r1.runId).toBeGreaterThan(0);
    expect(r2.runId).toBe(r1.runId);
    expect(calls).toBe(9);
    const after = (db.prepare('SELECT COUNT(*) AS c FROM quality_bench_runs').get() as { c: number }).c;
    expect(after - before).toBe(1);
    resetQualityBenchState();
  });

  it('dryRun and real run do not block each other (P2-3)', async () => {
    resetQualityBenchState();
    const db = getDb();
    let calls = 0;
    const slow: BenchCallFn = async () => {
      calls++;
      await new Promise((r) => setTimeout(r, 30));
      return { ok: true, latencyMs: 1, text: '1234.56' };
    };
    const before = (db.prepare('SELECT COUNT(*) AS c FROM quality_bench_runs').get() as { c: number }).c;
    // Real run starts first; the dry run must join nothing and return
    // immediately with runId null, while the real run still writes 1 row.
    const realP = runGuardedBench(false, slow);
    const dry = await runGuardedBench(true, slow);
    expect(dry.runId).toBeNull();
    const real = await realP;
    expect(real.runId).toBeGreaterThan(0);
    expect(calls).toBe(9);
    const after = (db.prepare('SELECT COUNT(*) AS c FROM quality_bench_runs').get() as { c: number }).c;
    expect(after - before).toBe(1);
    resetQualityBenchState();
  });

  it('readQualityBench trusts the latest DONE run when a newer run is still running', () => {
    const db = getDb();
    const doneBefore = readQualityBench();
    expect(doneBefore.latest).not.toBeNull();
    db.prepare(
      `INSERT INTO quality_bench_runs (started_at, model_count, task_count, pass_count, status)
       VALUES (datetime('now'), 3, 3, 0, 'running')`,
    ).run();
    const read = readQualityBench();
    expect(read.runs[0].status).toBe('running');
    expect(read.latest).toEqual(doneBefore.latest);
    // Header id must follow the table's run, not runs[0] (P2-2).
    expect(read.latestRunId).toBe(doneBefore.latestRunId);
    expect(read.latestRunId).toBe(read.runs.find((r) => r.status === 'done')!.id);
    // requests now come from the results rows, not a hardcoded 0.
    expect(read.latest!.find((m) => m.modelId === 'model-a')!.requests).toBe(8);
    expect(read.latest!.find((m) => m.modelId === 'model-b')!.requests).toBe(6);
  });

  it('defaultCallModel serves a keyless model with a stubbed adapter (P1-4)', async () => {
    const db = getDb();
    const modelDbId = (db.prepare('SELECT id FROM models WHERE model_id = ?').get('model-keyless') as { id: number }).id;
    let seenApiKey: unknown = null;
    const fakeKeyless = {
      supportsChat: true,
      keyless: true,
      chatCompletion: async (apiKey: unknown) => {
        seenApiKey = apiKey;
        return { choices: [{ message: { content: '1234.56' } }] };
      },
    };
    const model: QualityBenchModel = { platform: 'kilo', modelId: 'model-keyless', modelDbId, keyId: 7, requests: 0 };
    const outcome = await defaultCallModel(model, QUALITY_BENCH_TASKS[0], (() => fakeKeyless) as never);
    expect(outcome.ok).toBe(true);
    expect(outcome.text).toBe('1234.56');
    // The sentinel row decrypts to 'no-key'; the adapter (not the bench)
    // is what omits the Authorization header for it.
    expect(seenApiKey).toBe('no-key');
  });

  it('defaultCallModel turns a corrupt credential into a sanitized error, never a throw (P2-4)', async () => {
    const db = getDb();
    const modelDbId = (db.prepare('SELECT id FROM models WHERE model_id = ?').get('model-a') as { id: number }).id;
    const neverCalled = {
      supportsChat: true,
      keyless: false,
      chatCompletion: async () => {
        throw new Error('must not be called');
      },
    };
    const model: QualityBenchModel = { platform: 'nvidia', modelId: 'model-a', modelDbId, keyId: 1, requests: 8 };
    // Key 1 carries garbage 'enc'/'iv'/'tag' data: decrypt must fail
    // inside the try and surface as a call error.
    const outcome = await defaultCallModel(model, QUALITY_BENCH_TASKS[0], (() => neverCalled) as never);
    expect(outcome.ok).toBe(false);
    expect(typeof outcome.error).toBe('string');
    expect(outcome.error!.length).toBeGreaterThan(0);
  });
});

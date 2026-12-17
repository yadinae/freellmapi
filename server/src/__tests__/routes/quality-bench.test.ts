// Quality bench routes (Phase 4): auth gating, dryRun default, bad body,
// and the in-flight 409 — the last one via the shared guard, started
// from the service import so the test can hold a run open.
import { describe, it, expect, beforeAll, afterEach } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { getDb, initDb } from '../../db/index.js';
import { mintDashboardToken, isGatedApiPath } from '../helpers/auth.js';
import { runGuardedBench, resetQualityBenchState, type BenchCallFn } from '../../services/quality-bench.js';

let dashToken = '';

async function request(app: Express, method: string, path: string, body?: unknown, authed = true) {
  const server = app.listen(0, '127.0.0.1');
  if (!server.listening) await new Promise<void>((resolve) => server.once('listening', () => resolve()));
  const addr = server.address() as { port: number };
  const url = `http://127.0.0.1:${addr.port}${path}`;

  const res = await fetch(url, {
    method,
    headers: {
      ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      ...(authed && isGatedApiPath(path) ? { Authorization: `Bearer ${dashToken}` } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });

  const data = await res.json().catch(() => null);
  server.close();
  return { status: res.status, body: data };
}

describe('Quality bench API', () => {
  let app: Express;

  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    const db = getDb();
    db.prepare(
      `INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled, base_url)
       VALUES ('nvidia', 'k', 'enc', 'iv', 'tag', 'healthy', 1, NULL)`,
    ).run();
    db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, paid_output_per_m, enabled)
       VALUES ('nvidia', 'model-a', 'M', 50, 50, NULL, NULL, NULL, 1)`,
    ).run();
    const req = db.prepare(
      `INSERT INTO requests (platform, model_id, status, input_tokens, output_tokens, latency_ms, request_type, created_at)
       VALUES ('nvidia', 'model-a', 'success', 1, 1, 10, 'chat', datetime('now'))`,
    ).run();
    db.prepare(
      `INSERT INTO request_attempts (request_id, ordinal, platform, model_id, key_ordinal, outcome, start_offset_ms, duration_ms)
       VALUES (?, 0, 'nvidia', 'model-a', 0, 'ok', 0, 10)`,
    ).run(Number(req.lastInsertRowid));
    app = createApp();
    dashToken = mintDashboardToken();
  });

  afterEach(() => {
    resetQualityBenchState();
  });

  it('GET requires a dashboard session', async () => {
    const res = await request(app, 'GET', '/api/quality-bench', undefined, false);
    expect(res.status).toBe(401);
  });

  it('GET returns the empty shape before any run', async () => {
    const res = await request(app, 'GET', '/api/quality-bench');
    expect(res.status).toBe(200);
    expect(res.body).toEqual({ runs: [], latest: null, latestRunId: null, allFailStreak: [] });
  });

  it('POST with no body defaults to dryRun and writes nothing', async () => {
    const db = getDb();
    const before = (db.prepare('SELECT COUNT(*) AS c FROM quality_bench_runs').get() as { c: number }).c;
    const res = await request(app, 'POST', '/api/quality-bench/run', {});
    expect(res.status).toBe(200);
    expect(res.body.dryRun).toBe(true);
    expect(res.body.models).toBe(1);
    expect(res.body.calls).toBe(3);
    const after = (db.prepare('SELECT COUNT(*) AS c FROM quality_bench_runs').get() as { c: number }).c;
    expect(after).toBe(before);
  });

  it('POST with a bad body is a 400', async () => {
    const res = await request(app, 'POST', '/api/quality-bench/run', { dryRun: 'yes' });
    expect(res.status).toBe(400);
  });

  it('POST returns 409 while a run is in flight (P0-1)', async () => {
    const slow: BenchCallFn = async () => {
      await new Promise((r) => setTimeout(r, 300));
      return { ok: true, latencyMs: 1, text: '1234.56' };
    };
    const inFlight = runGuardedBench(false, slow);
    const res = await request(app, 'POST', '/api/quality-bench/run', { dryRun: false });
    expect(res.status).toBe(409);
    const done = await inFlight;
    expect(done.runId).toBeGreaterThan(0);
    // After the run closes, a dryRun trigger works again.
    const retry = await request(app, 'POST', '/api/quality-bench/run', { dryRun: true });
    expect(retry.status).toBe(200);
    expect(retry.body.dryRun).toBe(true);
  });
});

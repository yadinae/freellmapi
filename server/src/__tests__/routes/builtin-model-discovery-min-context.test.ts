import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { initDb, getDb, setSetting } from '../../db/index.js';
import { MIN_CONTEXT_WINDOW_SETTING } from '../../lib/min-context-window.js';
import { resetBuiltinDiscoveryThrottle } from '../../services/builtin-model-discovery.js';
import { mintDashboardToken, isGatedApiPath } from '../helpers/auth.js';

// Phase 8 (B): the import-time floor — a fresh discovery candidate whose
// advertised window is below the configured floor never enters the pool.
// Unknown windows are never filtered, existing rows are never touched, and
// the dry-run reports how many rows the floor kept out.

const BUILTIN_DISCOVERY = '/api/models/builtin-discovery';
const realFetch = globalThis.fetch;
let dashToken = '';

async function request(app: Express, method: string, path: string, body?: unknown) {
  const server = app.listen(0, '127.0.0.1');
  if (!server.listening) await new Promise<void>(resolve => server.once('listening', () => resolve()));
  const addr = server.address() as any;
  const res = await realFetch(`http://127.0.0.1:${addr.port}${path}`, {
    method,
    headers: {
      'Content-Type': 'application/json',
      ...(isGatedApiPath(path) ? { Authorization: `Bearer ${dashToken}` } : {}),
    },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const data = await res.json().catch(() => null);
  server.close();
  return { status: res.status, body: data as any };
}

const post = (app: Express, path: string, body: unknown) => request(app, 'POST', path, body);

function stubProvider(models: Array<{ id: string; context_length?: number }>) {
  const mock = vi.fn(async () => new Response(
    JSON.stringify({ object: 'list', data: models.map(m => ({ id: m.id, owned_by: 'upstream', ...(m.context_length !== undefined ? { context_length: m.context_length } : {}) })) }),
    { status: 200, headers: { 'content-type': 'application/json' } },
  ));
  globalThis.fetch = mock as any;
  return mock;
}

async function addKey(app: Express, platform: string, key = 'sk-test'): Promise<{ id: number }> {
  const { status, body } = await post(app, '/api/keys', { platform, key });
  expect(status).toBe(201);
  return body;
}

function modelRows(platform: string) {
  return getDb().prepare('SELECT model_id FROM models WHERE platform = ? ORDER BY model_id').all(platform) as
    Array<{ model_id: string }>;
}

const CANDIDATES = [
  { id: 'small-8k', context_length: 8_192 },
  { id: 'big-256k', context_length: 262_144 },
  { id: 'unknown-window' },
];

describe('built-in discovery import-time min-context floor (Phase 8)', () => {
  let app: Express;

  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    process.env.BUILTIN_MODEL_DISCOVERY = 'manual';
    initDb(':memory:');
    getDb().prepare(`DELETE FROM settings WHERE key = 'active_profile_id'`).run();
    resetBuiltinDiscoveryThrottle();
    app = createApp();
    dashToken = mintDashboardToken();
  });

  afterEach(() => {
    delete process.env.BUILTIN_MODEL_DISCOVERY;
    globalThis.fetch = realFetch;
    getDb().prepare('DELETE FROM settings WHERE key = ?').run(MIN_CONTEXT_WINDOW_SETTING);
    vi.restoreAllMocks();
  });

  it('dry-run reports the below-floor candidate as floor-filtered, not added', async () => {
    await addKey(app, 'siliconflow', 'sk-silicon');
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    stubProvider(CANDIDATES);
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'siliconflow' });
    expect(status).toBe(200);
    expect(body).toMatchObject({ dryRun: true, platforms: 1, added: 2, floorSkipped: 1 });
    expect(body.preview?.[0]?.wouldAdd).toEqual(['big-256k', 'unknown-window']);
    expect(body.preview?.[0]?.floorSkipped).toBe(1);
    expect(modelRows('siliconflow')).toEqual([]);
  });

  it('real run registers only the candidates at or above the floor (unknown windows pass)', async () => {
    await addKey(app, 'siliconflow', 'sk-silicon');
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    stubProvider(CANDIDATES);
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'siliconflow', dryRun: false });
    expect(status).toBe(200);
    expect(body).toMatchObject({ added: 2, floorSkipped: 1 });
    expect(modelRows('siliconflow').map(r => r.model_id)).toEqual(['big-256k', 'unknown-window']);
  });

  it('with the floor off, all three candidates are added (reverse control)', async () => {
    await addKey(app, 'siliconflow', 'sk-silicon');
    stubProvider(CANDIDATES);
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'siliconflow', dryRun: false });
    expect(status).toBe(200);
    expect(body).toMatchObject({ added: 3, floorSkipped: 0 });
    expect(modelRows('siliconflow').map(r => r.model_id)).toEqual(['big-256k', 'small-8k', 'unknown-window']);
  });
});

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { initDb, getDb, setSetting } from '../../db/index.js';
import { MIN_CONTEXT_WINDOW_SETTING } from '../../lib/min-context-window.js';
import { applyProxyUrl } from '../../lib/proxy.js';
import { resetBuiltinDiscoveryThrottle, runBuiltinModelDiscovery } from '../../services/builtin-model-discovery.js';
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
  // P2-1 boundary: exactly the 128k floor (131_072) — must be kept, not filtered.
  { id: 'edge-131072', context_length: 131_072 },
  { id: 'unknown-window' },
];

describe('built-in discovery import-time min-context floor (Phase 8)', () => {
  let app: Express;

  // Proxy setup adapted from
  // server/src/__tests__/services/builtin-model-discovery.test.ts (its
  // beforeEach/afterEach block) — but NOT copied verbatim, on purpose. This
  // VM exports ALL_PROXY et al., and proxyFetch routes through undici's
  // ProxyAgent instead of the global fetch stubbed here — without clearing
  // the proxy (and resetting the cached proxy state to direct) the stubs
  // never see the request and the tests hit the real upstreams (401s).
  // The one deliberate difference: NO_PROXY/no_proxy are NOT deleted.
  // This file's request helper issues real HTTP to 127.0.0.1 via the
  // unstubbed fetch, and with NODE_USE_ENV_PROXY=1 Node consults NO_PROXY
  // for the loopback bypass — deleting it sends the request to the ambient
  // egress proxy, which cannot reach the test process's loopback port and
  // does not fail fast, so every request hangs until the 5s timeout (4/4
  // timeouts). Keep the loopback bypass; the services test has no
  // localhost HTTP helper, so it can delete the whole list.
  const PROXY_ENV_VARS = ['ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy', 'PROXY_URL'] as const;
  const savedProxyEnv = new Map<string, string>();

  beforeEach(() => {
    for (const name of PROXY_ENV_VARS) {
      if (process.env[name] !== undefined) savedProxyEnv.set(name, process.env[name]!);
      delete process.env[name];
    }
    applyProxyUrl('');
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
    for (const name of PROXY_ENV_VARS) delete process.env[name];
    for (const [name, value] of savedProxyEnv) process.env[name] = value;
    savedProxyEnv.clear();
  });

  it('dry-run reports the below-floor candidate as floor-filtered, not added', async () => {
    await addKey(app, 'siliconflow', 'sk-silicon');
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    stubProvider(CANDIDATES);
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'siliconflow' });
    expect(status).toBe(200);
    expect(body).toMatchObject({ dryRun: true, platforms: 1, added: 3, floorSkipped: 1 });
    // P2-1 boundary: the exactly-at-floor candidate is in wouldAdd.
    expect(body.preview?.[0]?.wouldAdd).toEqual(['big-256k', 'edge-131072', 'unknown-window']);
    expect(body.preview?.[0]?.floorSkipped).toBe(1);
    expect(modelRows('siliconflow')).toEqual([]);
  });

  // P2-1 boundary, automatic path: a real AUTOMATIC pass (no explicit flag)
  // registers the exactly-at-floor candidate and keeps the below-floor one
  // out. (The dashboard real run below is explicit and bypasses the floor
  // by rule — see P2-4 — so the boundary registration is pinned here, on
  // the automatic path where the floor actually binds.)
  it('automatic real run registers the exactly-at-floor candidate, skips the below-floor one', async () => {
    await addKey(app, 'siliconflow', 'sk-silicon');
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    stubProvider(CANDIDATES);
    process.env.BUILTIN_MODEL_DISCOVERY = 'auto';
    const result = await runBuiltinModelDiscovery(getDb(), 'siliconflow');
    expect(result).toMatchObject({ added: 3, floorSkipped: 1 });
    expect(modelRows('siliconflow').map(r => r.model_id)).toEqual(['big-256k', 'edge-131072', 'unknown-window']);
  });

  // P2-4 rule: an explicit operator action bypasses the floor — the floor
  // constrains automatic paths only (routing, chain preview, automatic
  // discovery import). A dashboard real run (dryRun: false) is explicit, so
  // even the below-floor candidate is registered, matching the explicit
  // pick in POST /api/keys/.../discovered-models, which never had a floor.
  it('explicit dashboard real run bypasses the floor (below-floor candidate is registered)', async () => {
    await addKey(app, 'siliconflow', 'sk-silicon');
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    stubProvider(CANDIDATES);
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'siliconflow', dryRun: false });
    expect(status).toBe(200);
    expect(body).toMatchObject({ added: 4, floorSkipped: 0 });
    expect(modelRows('siliconflow').map(r => r.model_id)).toEqual(['big-256k', 'edge-131072', 'small-8k', 'unknown-window']);
  });

  it('with the floor off, all four candidates are added (reverse control)', async () => {
    await addKey(app, 'siliconflow', 'sk-silicon');
    stubProvider(CANDIDATES);
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'siliconflow', dryRun: false });
    expect(status).toBe(200);
    expect(body).toMatchObject({ added: 4, floorSkipped: 0 });
    expect(modelRows('siliconflow').map(r => r.model_id)).toEqual(['big-256k', 'edge-131072', 'small-8k', 'unknown-window']);
  });
});

describe('radeon roster at the live 200k floor (Phase 9)', () => {
  let app: Express;

  const PROXY_ENV_VARS = ['ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy', 'PROXY_URL'] as const;
  const savedProxyEnv = new Map<string, string>();

  beforeEach(() => {
    for (const name of PROXY_ENV_VARS) {
      if (process.env[name] !== undefined) savedProxyEnv.set(name, process.env[name]!);
      delete process.env[name];
    }
    applyProxyUrl('');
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
    for (const name of PROXY_ENV_VARS) delete process.env[name];
    for (const [name, value] of savedProxyEnv) process.env[name] = value;
    savedProxyEnv.clear();
  });

  // The live radeon roster as served (see the service test for the full
  // shape note): 12 chat models, 1 embedding, 3 decision endpoints.
  // At the live 200k floor, MiniCPM5-2B (131072) is the only chat model the
  // floor keeps out — and only on automatic paths; an explicit run admits it.
  const RADEON_ROSTER = [
    { id: 'Clef', output: ['decision'], context_length: 0, pricing: { prompt: '3.5e-8', completion: '0' } },
    { id: 'd3', output: ['decision'], context_length: 0, pricing: { prompt: '3.5e-8', completion: '0' } },
    { id: 'd3-flash', output: ['decision'], context_length: 0, pricing: { prompt: '3.5e-8', completion: '0' } },
    { id: 'DeepSeek-V4.1-Flash', output: ['text'], context_length: 1048576, pricing: { prompt: '2.8e-7', completion: '5.6e-7' } },
    { id: 'DeepSeek-V4-Flash', output: ['text'], context_length: 1048576, pricing: { prompt: '1.4e-7', completion: '2.8e-7' } },
    { id: 'Gemma-4-31B-IT', output: ['text'], context_length: 262144, pricing: { prompt: '3.5e-8', completion: '7e-8' } },
    { id: 'GLM-5.3-Flash', output: ['text'], context_length: 262144, pricing: { prompt: '1.4e-7', completion: '2.8e-7' } },
    { id: 'Hy4-flash', output: ['text'], context_length: 1048320, pricing: { prompt: '1.4e-7', completion: '2.8e-7' } },
    { id: 'MiMo-V2.6-Flash', output: ['text'], context_length: 1048576, pricing: { prompt: '1.4e-7', completion: '2.8e-7' } },
    { id: 'MiniCPM5-2B', output: ['text'], context_length: 131072, pricing: { prompt: '3.5e-8', completion: '7e-8' } },
    { id: 'MiniCPM-V-4.7-1B', output: ['text'], context_length: 200000, pricing: { prompt: '3.5e-8', completion: '7e-8' } },
    { id: 'MiniCPM-V-4.7-35B-A3B', output: ['text'], context_length: 262144, pricing: { prompt: '3.5e-8', completion: '7e-8' } },
    { id: 'Qwen3.8-27B', output: ['text'], context_length: 262144, pricing: { prompt: '3.5e-8', completion: '7e-8' } },
    { id: 'Qwen3.8-Flash-Next', output: ['text'], context_length: 262144, pricing: { prompt: '3.666e-8', completion: '7.333e-8' } },
    { id: 'Qwen3-Embedding-8B', output: ['embedding'], context_length: 0, pricing: { prompt: '3.5e-8', completion: '0' } },
    { id: 'Qwen4-35B-A3B', output: ['text'], context_length: 1048576, pricing: { prompt: '3.5e-8', completion: '7e-8' } },
  ];

  function stubRadeonRoster() {
    const mock = vi.fn(async () => new Response(
      JSON.stringify({ object: 'list', data: RADEON_ROSTER }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    ));
    globalThis.fetch = mock as any;
    return mock;
  }

  it('dry-run at floor 200k: wouldAdd 11, floorSkipped 1 (MiniCPM5-2B), paid 0', async () => {
    await addKey(app, 'radeon', 'sk-radeon');
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '200k');
    stubRadeonRoster();
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'radeon' });
    expect(status).toBe(200);
    expect(body).toMatchObject({ dryRun: true, platforms: 1, added: 11, floorSkipped: 1, paidSkipped: 0, nonChatSkipped: 1, routerSkipped: 3 });
    expect(body.preview?.[0]?.wouldAdd).not.toContain('MiniCPM5-2B');
    expect(body.preview?.[0]?.wouldAdd).toHaveLength(11);
    expect(modelRows('radeon')).toEqual([]);
  });

  it('automatic real run at floor 200k skips MiniCPM5-2B; explicit run admits it', async () => {
    await addKey(app, 'radeon', 'sk-radeon');
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '200k');
    stubRadeonRoster();
    process.env.BUILTIN_MODEL_DISCOVERY = 'auto';
    const auto = await runBuiltinModelDiscovery(getDb(), 'radeon');
    expect(auto).toMatchObject({ added: 11, floorSkipped: 1 });
    expect(modelRows('radeon').map(r => r.model_id)).not.toContain('MiniCPM5-2B');
    // Explicit dashboard run bypasses the floor (P2-4 rule) and admits it.
    stubRadeonRoster();
    const { status, body } = await post(app, BUILTIN_DISCOVERY, { platform: 'radeon', dryRun: false });
    expect(status).toBe(200);
    expect(body).toMatchObject({ added: 1, floorSkipped: 0 });
    expect(modelRows('radeon').map(r => r.model_id)).toContain('MiniCPM5-2B');
    expect(modelRows('radeon')).toHaveLength(12);
  });
});

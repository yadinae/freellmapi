import { describe, it, expect, beforeAll, afterEach } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { initDb, getDb, getSetting } from '../../db/index.js';
import { mintDashboardToken } from '../helpers/auth.js';
import { MIN_CONTEXT_WINDOW_SETTING, MIN_CONTEXT_WINDOW_PRESETS } from '../../lib/min-context-window.js';

async function request(app: Express, method: string, path: string, body: any, token: string) {
  const server = app.listen(0, '127.0.0.1');
  if (!server.listening) await new Promise<void>(resolve => server.once('listening', () => resolve()));
  const addr = server.address() as any;
  const res = await fetch(`http://127.0.0.1:${addr.port}${path}`, {
    method,
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const raw = await res.text();
  server.close();
  let json: any = null;
  try { json = JSON.parse(raw); } catch {}
  return { status: res.status, body: json };
}

// GET/PUT /api/settings/min-context-window (Phase 8): the settings-page
// control's backend. The endpoint itself shipped earlier; these tests pin
// its contract so the new control has a verified API to call.
describe('/api/settings/min-context-window', () => {
  let app: Express;
  let token: string;

  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    app = createApp();
    token = mintDashboardToken();
  });

  afterEach(() => {
    getDb().prepare('DELETE FROM settings WHERE key = ?').run(MIN_CONTEXT_WINDOW_SETTING);
  });

  it('reports off (disabled) before anything is configured', async () => {
    const { status, body } = await request(app, 'GET', '/api/settings/min-context-window', undefined, token);
    expect(status).toBe(200);
    expect(body.value).toBe('off');
    expect(body.presets).toEqual(MIN_CONTEXT_WINDOW_PRESETS);
  });

  it('stores and returns the configured preset', async () => {
    const put = await request(app, 'PUT', '/api/settings/min-context-window', { value: '128k' }, token);
    expect(put.status).toBe(200);
    expect(put.body.value).toBe('128k');
    expect(getSetting(MIN_CONTEXT_WINDOW_SETTING)).toBe('128k');

    const get = await request(app, 'GET', '/api/settings/min-context-window', undefined, token);
    expect(get.body.value).toBe('128k');
  });

  it("accepts the '200k' preset (decimal 200,000) and reports it in presets", async () => {
    const put = await request(app, 'PUT', '/api/settings/min-context-window', { value: '200k' }, token);
    expect(put.status).toBe(200);
    expect(put.body.value).toBe('200k');
    expect(put.body.presets['200k']).toBe(200_000);
    expect(getSetting(MIN_CONTEXT_WINDOW_SETTING)).toBe('200k');
  });

  it('accepts preset keys case-insensitively and normalizes to lowercase', async () => {
    const put = await request(app, 'PUT', '/api/settings/min-context-window', { value: '1M' }, token);
    expect(put.status).toBe(200);
    expect(put.body.value).toBe('1m');
  });

  it('clears the floor back to off', async () => {
    await request(app, 'PUT', '/api/settings/min-context-window', { value: '32k' }, token);
    const put = await request(app, 'PUT', '/api/settings/min-context-window', { value: 'off' }, token);
    expect(put.status).toBe(200);
    expect(put.body.value).toBe('off');
    expect(getSetting(MIN_CONTEXT_WINDOW_SETTING)).toBe('off');
  });

  it('rejects values outside the preset set', async () => {
    for (const value of ['64k', 'banana', 128000, null]) {
      const put = await request(app, 'PUT', '/api/settings/min-context-window', { value }, token);
      expect(put.status).toBe(400);
    }
    expect(getSetting(MIN_CONTEXT_WINDOW_SETTING)).toBeUndefined();
  });
});

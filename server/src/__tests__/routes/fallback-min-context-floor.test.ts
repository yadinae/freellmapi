import { describe, it, expect, beforeAll, afterEach } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { getDb, initDb, setSetting } from '../../db/index.js';
import { MIN_CONTEXT_WINDOW_SETTING } from '../../lib/min-context-window.js';
import { mintDashboardToken, isGatedApiPath } from '../helpers/auth.js';

// Phase 8 (A): the dashboard chain preview must apply the same pool floor
// the router applies — a model below the floor is routable nowhere, so it
// must not show up in the chain the operator edits. Unknown windows (NULL)
// always pass, and with no floor configured the preview is unchanged.

let dashToken = '';

async function request(app: Express, method: string, path: string, body?: any) {
  const server = app.listen(0, '127.0.0.1');
  if (!server.listening) await new Promise<void>(resolve => server.once('listening', () => resolve()));
  const addr = server.address() as any;
  const url = `http://127.0.0.1:${addr.port}${path}`;

  const res = await fetch(url, {
    method,
    headers: {
      ...(body ? { 'Content-Type': 'application/json' } : {}),
      ...(isGatedApiPath(path) ? { Authorization: `Bearer ${dashToken}` } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });

  const data = await res.json().catch(() => null);
  server.close();
  return { status: res.status, body: data };
}

const SMALL = 'minctx-small-8k';
const BIG = 'minctx-big-256k';
const UNKNOWN = 'minctx-unknown-window';

function seedFloorModels() {
  const db = getDb();
  const insert = db.prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, context_window, enabled, source)
    VALUES ('minctx-test', ?, ?, 50, 50, 'Medium', ?, 1, 'catalog')
  `);
  insert.run(SMALL, SMALL, 8_192);
  insert.run(BIG, BIG, 262_144);
  insert.run(UNKNOWN, UNKNOWN, null);
  const maxPrio = (db.prepare('SELECT COALESCE(MAX(priority), 0) AS m FROM fallback_config').get() as { m: number }).m;
  const addToChain = db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, 1)');
  for (const [i, id] of [SMALL, BIG, UNKNOWN].entries()) {
    const row = db.prepare('SELECT id FROM models WHERE platform = ? AND model_id = ?').get('minctx-test', id) as { id: number };
    addToChain.run(row.id, maxPrio + 1 + i);
  }
}

function chainModelIds(body: any[]): string[] {
  return body.filter(r => r.platform === 'minctx-test').map(r => r.modelId);
}

describe('fallback chain preview applies the min-context-window floor (Phase 8)', () => {
  let app: Express;

  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    app = createApp();
    dashToken = mintDashboardToken();
    seedFloorModels();
  });

  afterEach(() => {
    getDb().prepare('DELETE FROM settings WHERE key = ?').run(MIN_CONTEXT_WINDOW_SETTING);
    getDb().prepare(`DELETE FROM settings WHERE key = 'active_profile_id'`).run();
  });

  it('global chain: shows all three models while the floor is off', async () => {
    const { status, body } = await request(app, 'GET', '/api/fallback');
    expect(status).toBe(200);
    expect(chainModelIds(body).sort()).toEqual([BIG, SMALL, UNKNOWN].sort());
  });

  it('global chain: hides the below-floor model, keeps the big and unknown ones', async () => {
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    const { status, body } = await request(app, 'GET', '/api/fallback');
    expect(status).toBe(200);
    expect(chainModelIds(body).sort()).toEqual([BIG, UNKNOWN].sort());
  });

  it('global chain: restoring off brings the small model back', async () => {
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    expect(chainModelIds((await request(app, 'GET', '/api/fallback')).body)).not.toContain(SMALL);
    setSetting(MIN_CONTEXT_WINDOW_SETTING, 'off');
    expect(chainModelIds((await request(app, 'GET', '/api/fallback')).body)).toContain(SMALL);
  });

  it('profile chain: the same floor applies to the profile view', async () => {
    const db = getDb();
    const profileId = Number(db.prepare(`INSERT INTO profiles (name) VALUES ('minctx-profile')`).run().lastInsertRowid);
    db.prepare(
      `INSERT INTO settings (key, value) VALUES ('active_profile_id', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
    ).run(String(profileId));
    const add = db.prepare('INSERT INTO profile_models (profile_id, model_db_id, priority, enabled) VALUES (?, ?, ?, 1)');
    for (const [i, id] of [SMALL, BIG, UNKNOWN].entries()) {
      const row = db.prepare('SELECT id FROM models WHERE platform = ? AND model_id = ?').get('minctx-test', id) as { id: number };
      add.run(profileId, row.id, i + 1);
    }

    const off = await request(app, 'GET', '/api/fallback');
    expect(chainModelIds(off.body).sort()).toEqual([BIG, SMALL, UNKNOWN].sort());

    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    const floored = await request(app, 'GET', '/api/fallback');
    expect(chainModelIds(floored.body).sort()).toEqual([BIG, UNKNOWN].sort());
  });
});

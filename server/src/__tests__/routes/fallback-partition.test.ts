import { describe, it, expect, beforeEach } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { getDb, initDb } from '../../db/index.js';
import { encrypt } from '../../lib/crypto.js';
import { planTogglePartition } from '../../routes/fallback.js';
import { mintDashboardToken, isGatedApiPath } from '../helpers/auth.js';

// Fallback chain partition rules (OpenLLM PR #317/#318, ported 2026-12-17):
// disabling sinks a row to the top of the disabled block, enabling rises it
// to the last enabled slot, and `enabled-first` tidies a scattered chain in
// one stable partition. Score mode shows enabled groups first (#318).
//
// The test chain lives on a platform no seeded model uses ('zztest'), with
// one healthy key, so the four test rows are exactly the "displayed" set
// (keyCount > 0) and seeded rows stay in the keyless tail.
let app: Express;
let dashToken = '';
let ids: Record<string, number>;

async function request(method: string, path: string, body?: unknown) {
  const server = app.listen(0, '127.0.0.1');
  if (!server.listening) await new Promise<void>(resolve => server.once('listening', () => resolve()));
  const addr = server.address() as { port: number };
  const res = await fetch(`http://127.0.0.1:${addr.port}${path}`, {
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

function addModel(modelId: string): number {
  const db = getDb();
  const inserted = db.prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, enabled)
    VALUES ('zztest', ?, ?, 500, 500, 'Small', 1)
  `).run(modelId, `Test ${modelId}`);
  return Number(inserted.lastInsertRowid);
}

function seedChain(rows: { key: string; priority: number; enabled: boolean }[]) {
  const db = getDb();
  const { encrypted, iv, authTag } = encrypt('test-key');
  db.prepare(`
    INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
    VALUES ('zztest', 'test', ?, ?, ?, 'healthy', 1)
  `).run(encrypted, iv, authTag);
  ids = {};
  for (const r of rows) {
    const id = addModel(r.key);
    ids[r.key] = id;
    db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, ?)').run(
      id, r.priority, r.enabled ? 1 : 0,
    );
  }
}

function chainOrder(): { modelDbId: number; priority: number; enabled: number }[] {
  return getDb().prepare(
    'SELECT model_db_id AS modelDbId, priority, enabled FROM fallback_config WHERE model_db_id IN (SELECT id FROM models WHERE platform = \'zztest\') ORDER BY priority ASC',
  ).all() as { modelDbId: number; priority: number; enabled: number }[];
}

function profileOrder(profileId: number): { modelDbId: number; priority: number; enabled: number }[] {
  return getDb().prepare(
    'SELECT model_db_id AS modelDbId, priority, enabled FROM profile_models WHERE profile_id = ? ORDER BY priority ASC',
  ).all(profileId) as { modelDbId: number; priority: number; enabled: number }[];
}

async function makeProfile(): Promise<number> {
  const { status, body } = await request('POST', '/api/profiles', { name: 'partition-test', empty: true });
  expect(status).toBe(201);
  const id = body.id as number;
  getDb().prepare(
    `INSERT INTO settings (key, value) VALUES ('active_profile_id', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
  ).run(String(id));
  return id;
}

describe('planTogglePartition', () => {
  it('disable sinks to the top of the disabled block', () => {
    const order = planTogglePartition(
      [1, 2, 3, 4],
      new Map([[1, true], [2, true], [3, true], [4, true]]),
      new Set([2]),
    );
    expect(order).toEqual([1, 3, 4, 2]);
  });

  it('enable rises to the last enabled slot', () => {
    const order = planTogglePartition(
      [1, 2, 3, 4, 5],
      new Map([[1, true], [2, true], [3, false], [4, true], [5, false]]),
      new Set([4]),
    );
    expect(order).toEqual([1, 2, 4, 3, 5]);
  });

  it('disabling the last enabled row is a no-op', () => {
    expect(planTogglePartition(
      [1, 2, 3],
      new Map([[1, true], [2, true], [3, false]]),
      new Set([2]),
    )).toBeNull();
  });

  it('mixed disable + enable in one save', () => {
    // Post-op flags: 2 was toggled off, 4 was toggled on.
    const order = planTogglePartition(
      [1, 2, 3, 4],
      new Map([[1, true], [2, false], [3, true], [4, true]]),
      new Set([2, 4]),
    );
    expect(order).toEqual([1, 3, 4, 2]);
  });

  it('empty toggled set degrades to the plain two-way partition', () => {
    const order = planTogglePartition(
      [1, 2, 3, 4],
      new Map([[1, true], [2, false], [3, true], [4, false]]),
      new Set(),
    );
    expect(order).toEqual([1, 3, 2, 4]);
  });
});

describe('fallback partition via PUT /api/fallback', () => {
  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    // The seed activates a Default profile; drop it so these tests exercise
    // the global (no-profile) chain in fallback_config. Wipe the seeded
    // chain too, so the test rows ARE the whole chain (PUT renumbering and
    // the tidy both act on every fallback_config row).
    getDb().prepare(`DELETE FROM settings WHERE key = 'active_profile_id'`).run();
    getDb().prepare('DELETE FROM fallback_config').run();
    app = createApp();
    dashToken = mintDashboardToken();
  });

  it('disabling a row sinks it below the enabled rows', async () => {
    seedChain([
      { key: 'a', priority: 1, enabled: true },
      { key: 'b', priority: 2, enabled: true },
      { key: 'c', priority: 3, enabled: true },
      { key: 'd', priority: 4, enabled: false },
    ]);
    // The client toggle sends only the toggled rows, at their saved priority.
    const { status, body } = await request('PUT', '/api/fallback', [
      { modelDbId: ids.b, priority: 2, enabled: false },
    ]);
    expect(status).toBe(200);
    expect(body).toEqual({ success: true });
    expect(chainOrder().map(r => [r.modelDbId, r.priority, r.enabled])).toEqual([
      [ids.a, 1, 1],
      [ids.c, 2, 1],
      [ids.b, 3, 0],
      [ids.d, 4, 0],
    ]);
  });

  it('enabling a buried row rises it to the last enabled slot', async () => {
    seedChain([
      { key: 'a', priority: 1, enabled: true },
      { key: 'b', priority: 2, enabled: true },
      { key: 'c', priority: 3, enabled: false },
      { key: 'd', priority: 4, enabled: false },
    ]);
    const { status } = await request('PUT', '/api/fallback', [
      { modelDbId: ids.c, priority: 3, enabled: true },
    ]);
    expect(status).toBe(200);
    expect(chainOrder().map(r => [r.modelDbId, r.priority, r.enabled])).toEqual([
      [ids.a, 1, 1],
      [ids.b, 2, 1],
      [ids.c, 3, 1],
      [ids.d, 4, 0],
    ]);
  });

  it('disabling the last enabled row writes nothing', async () => {
    seedChain([
      { key: 'a', priority: 1, enabled: true },
      { key: 'b', priority: 2, enabled: true },
      { key: 'c', priority: 3, enabled: false },
    ]);
    const before = chainOrder().map(r => [r.modelDbId, r.priority]);
    const { status } = await request('PUT', '/api/fallback', [
      { modelDbId: ids.b, priority: 2, enabled: false },
    ]);
    expect(status).toBe(200);
    // The flag flips, but no row moves: b was already adjacent to the boundary.
    expect(chainOrder().map(r => [r.modelDbId, r.priority])).toEqual(before);
    expect(chainOrder().find(r => r.modelDbId === ids.b)?.enabled).toBe(0);
  });

  it('a drag-only save keeps the submitted order verbatim', async () => {
    seedChain([
      { key: 'a', priority: 1, enabled: true },
      { key: 'b', priority: 2, enabled: true },
      { key: 'c', priority: 3, enabled: false },
      { key: 'd', priority: 4, enabled: false },
    ]);
    const { status } = await request('PUT', '/api/fallback', [
      { modelDbId: ids.c, priority: 1, enabled: false },
      { modelDbId: ids.a, priority: 2, enabled: true },
      { modelDbId: ids.b, priority: 3, enabled: true },
      { modelDbId: ids.d, priority: 4, enabled: false },
    ]);
    expect(status).toBe(200);
    expect(chainOrder().map(r => [r.modelDbId, r.priority])).toEqual([
      [ids.c, 1],
      [ids.a, 2],
      [ids.b, 3],
      [ids.d, 4],
    ]);
  });

  it('enabling a rest row pulls it into the chain at the last enabled slot (profile mode)', async () => {
    const profileId = await makeProfile();
    const db = getDb();
    const { encrypted, iv, authTag } = encrypt('test-key');
    db.prepare(`
      INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
      VALUES ('zztest', 'test', ?, ?, ?, 'healthy', 1)
    `).run(encrypted, iv, authTag);
    ids = {};
    for (const [key, priority, enabled] of [['a', 1, 1], ['b', 2, 1]] as const) {
      const id = addModel(key);
      ids[key] = id;
      db.prepare('INSERT INTO profile_models (profile_id, model_db_id, priority, enabled) VALUES (?, ?, ?, ?)').run(
        profileId, id, priority, enabled,
      );
    }
    const restId = addModel('rest');
    const { status } = await request('PUT', `/api/fallback?profile=${profileId}`, [
      { modelDbId: restId, priority: 99, enabled: true },
    ]);
    expect(status).toBe(200);
    expect(profileOrder(profileId).map(r => [r.modelDbId, r.priority, r.enabled])).toEqual([
      [ids.a, 1, 1],
      [ids.b, 2, 1],
      [restId, 3, 1],
    ]);
  });

  it('PUT in profile mode sinks within that chain only', async () => {
    const profileId = await makeProfile();
    const db = getDb();
    const { encrypted, iv, authTag } = encrypt('test-key');
    db.prepare(`
      INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
      VALUES ('zztest', 'test', ?, ?, ?, 'healthy', 1)
    `).run(encrypted, iv, authTag);
    ids = {};
    for (const [key, priority, enabled] of [['a', 1, 1], ['b', 2, 1], ['c', 3, 1], ['d', 4, 0]] as const) {
      const id = addModel(key);
      ids[key] = id;
      db.prepare('INSERT INTO profile_models (profile_id, model_db_id, priority, enabled) VALUES (?, ?, ?, ?)').run(
        profileId, id, priority, enabled,
      );
      db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, ?)').run(
        id, priority, enabled,
      );
    }
    const globalBefore = chainOrder();
    const { status } = await request('PUT', `/api/fallback?profile=${profileId}`, [
      { modelDbId: ids.b, priority: 2, enabled: false },
    ]);
    expect(status).toBe(200);
    expect(profileOrder(profileId).map(r => [r.modelDbId, r.priority, r.enabled])).toEqual([
      [ids.a, 1, 1],
      [ids.c, 2, 1],
      [ids.b, 3, 0],
      [ids.d, 4, 0],
    ]);
    expect(chainOrder()).toEqual(globalBefore);
  });
});

describe('POST /api/fallback/sort/enabled-first', () => {
  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    // The seed activates a Default profile; drop it so these tests exercise
    // the global (no-profile) chain in fallback_config. Wipe the seeded
    // chain too, so the test rows ARE the whole chain (PUT renumbering and
    // the tidy both act on every fallback_config row).
    getDb().prepare(`DELETE FROM settings WHERE key = 'active_profile_id'`).run();
    getDb().prepare('DELETE FROM fallback_config').run();
    app = createApp();
    dashToken = mintDashboardToken();
  });

  it('tidies a scattered chain, keeping relative order on each side', async () => {
    seedChain([
      { key: 'a', priority: 1, enabled: true },
      { key: 'b', priority: 2, enabled: false },
      { key: 'c', priority: 3, enabled: true },
      { key: 'd', priority: 4, enabled: false },
    ]);
    const { status, body } = await request('POST', '/api/fallback/sort/enabled-first');
    expect(status).toBe(200);
    expect(body).toEqual({ success: true, preset: 'enabled-first' });
    expect(chainOrder().map(r => [r.modelDbId, r.priority, r.enabled])).toEqual([
      [ids.a, 1, 1],
      [ids.c, 2, 1],
      [ids.b, 3, 0],
      [ids.d, 4, 0],
    ]);
  });

  it('an already partitioned chain is left untouched', async () => {
    seedChain([
      { key: 'a', priority: 1, enabled: true },
      { key: 'b', priority: 2, enabled: true },
      { key: 'c', priority: 3, enabled: false },
    ]);
    const before = chainOrder();
    const { status } = await request('POST', '/api/fallback/sort/enabled-first');
    expect(status).toBe(200);
    expect(chainOrder()).toEqual(before);
  });

  it('tidies the active profile chain, not the global table', async () => {
    const profileId = await makeProfile();
    const db = getDb();
    const { encrypted, iv, authTag } = encrypt('test-key');
    db.prepare(`
      INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
      VALUES ('zztest', 'test', ?, ?, ?, 'healthy', 1)
    `).run(encrypted, iv, authTag);
    ids = {};
    for (const [key, priority, enabled] of [['a', 1, 1], ['b', 2, 0], ['c', 3, 1], ['d', 4, 0]] as const) {
      const id = addModel(key);
      ids[key] = id;
      db.prepare('INSERT INTO profile_models (profile_id, model_db_id, priority, enabled) VALUES (?, ?, ?, ?)').run(
        profileId, id, priority, enabled,
      );
      db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, ?)').run(
        id, priority, enabled,
      );
    }
    const globalBefore = chainOrder();
    const { status } = await request('POST', '/api/fallback/sort/enabled-first');
    expect(status).toBe(200);
    expect(profileOrder(profileId).map(r => [r.modelDbId, r.priority, r.enabled])).toEqual([
      [ids.a, 1, 1],
      [ids.c, 2, 1],
      [ids.b, 3, 0],
      [ids.d, 4, 0],
    ]);
    expect(chainOrder()).toEqual(globalBefore);
  });

  it('unknown preset still 400s and names the new preset', async () => {
    const { status, body } = await request('POST', '/api/fallback/sort/nope');
    expect(status).toBe(400);
    expect(body.error.message).toContain('enabled-first');
  });
});

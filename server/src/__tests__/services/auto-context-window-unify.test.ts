import { beforeAll, beforeEach, describe, expect, it } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { getDb, getUnifiedApiKey, initDb, setSetting } from '../../db/index.js';
import { encrypt } from '../../lib/crypto.js';
import { MIN_CONTEXT_WINDOW_SETTING } from '../../lib/min-context-window.js';
import {
  AUTO_CONTEXT_WINDOW_FALLBACK,
  buildModelListing,
  resolveAutoContextWindow,
} from '../../services/model-listing.js';
import { buildCodexCatalog } from '../../services/codex-catalog.js';
import { ensureModelInProfiles } from '../../services/profile-models.js';

// Phase 5: one number, four surfaces. GET /v1/models, the Gemini listing
// (GET /v1beta/models), the Ollama show handler (POST /api/show) and the
// Codex catalog (GET /v1/codex/models) all report the same
// resolveAutoContextWindow() for `auto` — the median advertised window of
// the available pool, lifted to the operator's context floor, 128k when
// nothing is known. (Port of OpenLLM's autoContextWindow().)

async function request(
  app: Express,
  method: string,
  path: string,
  body?: unknown,
  headers: Record<string, string> = {},
) {
  const server = app.listen(0, '127.0.0.1');
  if (!server.listening) await new Promise<void>(resolve => server.once('listening', () => resolve()));
  const address = server.address() as { port: number };
  const response = await fetch(`http://127.0.0.1:${address.port}${path}`, {
    method,
    headers: { ...(body === undefined ? {} : { 'Content-Type': 'application/json' }), ...headers },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  server.close();
  let json: any;
  try { json = JSON.parse(text); } catch { json = null; }
  return { status: response.status, body: json };
}

function seedModel(modelId: string, contextWindow: number | null): void {
  const db = getDb();
  const id = Number(db.prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label,
                        rpm_limit, rpd_limit, tpm_limit, tpd_limit, monthly_token_budget, enabled,
                        context_window, supports_tools)
    VALUES ('groq', ?, ?, 5, 5, 'Medium', NULL, NULL, NULL, NULL, '', 1, ?, 1)
  `).run(modelId, modelId, contextWindow).lastInsertRowid);
  const priority = (db.prepare('SELECT COALESCE(MAX(priority), 0) + 1 AS p FROM fallback_config').get() as { p: number }).p;
  db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, 1)').run(id, priority);
  ensureModelInProfiles(db, id);
}

function seedKey(): void {
  const key = encrypt('gsk_auto_window_unify_test');
  getDb().prepare(`
    INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
    VALUES ('groq', 'auto-window-unify', ?, ?, ?, 'healthy', 1)
  `).run(key.encrypted, key.iv, key.authTag);
}

describe('resolveAutoContextWindow', () => {
  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    process.env.UNIFY_MODELS = 'false';
    initDb(':memory:');
  });

  beforeEach(() => {
    getDb().prepare('DELETE FROM settings WHERE key = ?').run(MIN_CONTEXT_WINDOW_SETTING);
  });

  it('returns the median when known and no floor is set', () => {
    expect(resolveAutoContextWindow(104_857)).toBe(104_857);
  });

  it('falls back to 128k when nothing is known and no floor is set', () => {
    expect(resolveAutoContextWindow(null)).toBe(128_000);
    expect(AUTO_CONTEXT_WINDOW_FALLBACK).toBe(128_000);
  });

  it('lifts the median to the floor when the floor is higher', () => {
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '512k');
    expect(resolveAutoContextWindow(104_857)).toBe(524_288);
  });

  it('keeps the median when it is already above the floor', () => {
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    expect(resolveAutoContextWindow(209_715)).toBe(209_715);
  });

  it('returns the floor when the median is unknown', () => {
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '128k');
    expect(resolveAutoContextWindow(null)).toBe(131_072);
  });

  it('ignores a garbage floor instead of emptying the answer', () => {
    setSetting(MIN_CONTEXT_WINDOW_SETTING, 'banana');
    expect(resolveAutoContextWindow(104_857)).toBe(104_857);
    expect(resolveAutoContextWindow(null)).toBe(128_000);
  });
});

describe('buildCodexCatalog fallback window', () => {
  it('still skips unknown-window entries when no fallback is passed', () => {
    const out = buildCodexCatalog([
      { id: 'known', name: 'Known', context_window: 4096 },
      { id: 'unknown', name: 'Unknown', context_window: null },
    ]);
    expect(out.models.map(m => m.slug)).toEqual(['known']);
  });

  it('reports the fallback window for unknown-window entries instead of skipping them', () => {
    const out = buildCodexCatalog([
      { id: 'known', name: 'Known', context_window: 4096 },
      { id: 'unknown', name: 'Unknown', context_window: null },
    ], new Map(), 104_857);
    expect(out.models.map(m => [m.slug, m.context_window])).toEqual([
      ['known', 4096],
      ['unknown', 104_857],
    ]);
  });

  it('never lets the fallback overwrite a known per-model window', () => {
    const out = buildCodexCatalog([
      { id: 'known', name: 'Known', context_window: 4096 },
    ], new Map(), 104_857);
    expect(out.models[0].context_window).toBe(4096);
  });
});

describe('auto window: four surfaces agree', () => {
  let app: Express;

  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    process.env.UNIFY_MODELS = 'false';
    initDb(':memory:');
    app = createApp();
  });

  beforeEach(() => {
    const db = getDb();
    db.prepare('DELETE FROM profile_models').run();
    db.prepare('DELETE FROM fallback_config').run();
    db.prepare('DELETE FROM models').run();
    db.prepare('DELETE FROM api_keys').run();
    db.prepare('DELETE FROM settings WHERE key = ?').run(MIN_CONTEXT_WINDOW_SETTING);
    setSetting('ollama_emulation', 'open-loopback');
  });

  async function fourAutoWindows() {
    const auth = { Authorization: `Bearer ${getUnifiedApiKey()}` };
    const openai = await request(app, 'GET', '/v1/models', undefined, auth);
    expect(openai.status).toBe(200);
    const auto = openai.body.data.find((m: any) => m.id === 'auto');
    const fusion = openai.body.data.find((m: any) => m.id === 'fusion');
    const gemini = await request(app, 'GET', '/v1beta/models/auto', undefined, {
      'x-goog-api-key': getUnifiedApiKey(),
    });
    expect(gemini.status).toBe(200);
    const ollama = await request(app, 'POST', '/api/show', { model: 'auto' });
    expect(ollama.status).toBe(200);
    const codex = await request(app, 'GET', '/v1/codex/models', undefined, auth);
    expect(codex.status).toBe(200);
    const codexAuto = codex.body.models.find((m: any) => m.slug === 'auto');
    return {
      openai: auto?.context_window,
      fusion: fusion?.context_window,
      gemini: gemini.body.inputTokenLimit,
      ollamaNumCtx: Number(String(ollama.body.parameters).replace('num_ctx ', '')),
      ollamaContextLength: ollama.body.model_info['general.context_length'],
      codex: codexAuto?.context_window,
      openaiBody: openai.body,
      codexBody: codex.body,
    };
  }

  it('reports the median on all four surfaces when windows are known', async () => {
    // Advertised: 131072 / 1.25 = 104857, 262144 / 1.25 = 209715;
    // upper median of the two = 104857.
    seedModel('small', 131_072);
    seedModel('big', 262_144);
    seedKey();
    expect(buildModelListing().autoContextWindow).toBe(104_857);
    const w = await fourAutoWindows();
    expect(w.openai).toBe(104_857);
    expect(w.fusion).toBe(104_857);
    expect(w.gemini).toBe(104_857);
    expect(w.ollamaNumCtx).toBe(104_857);
    expect(w.ollamaContextLength).toBe(104_857);
    expect(w.codex).toBe(104_857);
  });

  it('reports 128k on all four surfaces when no window is known', async () => {
    seedModel('mystery', null);
    seedKey();
    expect(buildModelListing().autoContextWindow).toBeNull();
    const w = await fourAutoWindows();
    expect(w.openai).toBe(128_000);
    expect(w.fusion).toBe(128_000);
    expect(w.gemini).toBe(128_000);
    expect(w.ollamaNumCtx).toBe(128_000);
    expect(w.ollamaContextLength).toBe(128_000);
    expect(w.codex).toBe(128_000);
    // /v1/models still reports the unknown-window model itself as null...
    const mystery = w.openaiBody.data.find((m: any) => m.id === 'mystery');
    expect(mystery.context_window).toBeNull();
    // ...while Codex lists it at the unified auto window (user decision
    // 2026-12-17: no longer skipped as "don't fabricate").
    const codexMystery = w.codexBody.models.find((m: any) => m.slug === 'mystery');
    expect(codexMystery.context_window).toBe(128_000);
  });

  it('fusion is available whenever auto is, even when the median window is unknown (P2-1)', async () => {
    // The pre-fix gate read the nullable median, so with no available
    // model carrying a known window fusion advertised a window (128k)
    // yet reported available: false. Option (a), user decision
    // 2026-12-17: fusion's gate is auto's gate — both route over the
    // active chain, so both are available here.
    seedModel('mystery', null);
    seedKey();
    expect(buildModelListing().autoContextWindow).toBeNull();
    const auth = { Authorization: `Bearer ${getUnifiedApiKey()}` };
    const openai = await request(app, 'GET', '/v1/models', undefined, auth);
    expect(openai.status).toBe(200);
    const auto = openai.body.data.find((m: any) => m.id === 'auto');
    const fusion = openai.body.data.find((m: any) => m.id === 'fusion');
    expect(auto.context_window).toBe(128_000);
    expect(auto.available).toBe(true);
    expect(auto.unavailable_reason).toBeNull();
    expect(fusion.context_window).toBe(128_000);
    expect(fusion.available).toBe(true);
    expect(fusion.unavailable_reason).toBeNull();
  });

  it('lifts all four surfaces to the floor when the floor is higher than the median', async () => {
    seedModel('small', 131_072);
    seedModel('big', 262_144);
    seedKey();
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '512k');
    const w = await fourAutoWindows();
    expect(w.openai).toBe(524_288);
    expect(w.fusion).toBe(524_288);
    expect(w.gemini).toBe(524_288);
    expect(w.ollamaNumCtx).toBe(524_288);
    expect(w.ollamaContextLength).toBe(524_288);
    expect(w.codex).toBe(524_288);
  });

  it('Gemini named models keep their own window; unknown ones fall back to the auto number', async () => {
    seedModel('small', 131_072);
    seedModel('big', 262_144);
    seedModel('mystery', null);
    seedKey();
    const headers = { 'x-goog-api-key': getUnifiedApiKey() };
    const known = await request(app, 'GET', '/v1beta/models/small', undefined, headers);
    expect(known.status).toBe(200);
    expect(known.body.inputTokenLimit).toBe(104_857);
    const unknown = await request(app, 'GET', '/v1beta/models/mystery', undefined, headers);
    expect(unknown.status).toBe(200);
    expect(unknown.body.inputTokenLimit).toBe(104_857);
  });

  it('Gemini named unknown-window models lift to the floor when one is set (P2-5 guard)', async () => {
    seedModel('small', 131_072);
    seedModel('big', 262_144);
    seedModel('mystery', null);
    seedKey();
    setSetting(MIN_CONTEXT_WINDOW_SETTING, '512k');
    const headers = { 'x-goog-api-key': getUnifiedApiKey() };
    const unknown = await request(app, 'GET', '/v1beta/models/mystery', undefined, headers);
    expect(unknown.status).toBe(200);
    expect(unknown.body.inputTokenLimit).toBe(524_288);
    const known = await request(app, 'GET', '/v1beta/models/small', undefined, headers);
    expect(known.status).toBe(200);
    expect(known.body.inputTokenLimit).toBe(104_857);
  });

  it('Ollama named unknown-window models fall back to the unified auto number (P2-2 guard)', async () => {
    seedModel('small', 131_072);
    seedModel('big', 262_144);
    seedModel('mystery', null);
    seedKey();
    const unknown = await request(app, 'POST', '/api/show', { model: 'mystery' });
    expect(unknown.status).toBe(200);
    expect(unknown.body.model_info['general.context_length']).toBe(104_857);
    expect(unknown.body.parameters).toBe('num_ctx 104857');
    const known = await request(app, 'POST', '/api/show', { model: 'small' });
    expect(known.status).toBe(200);
    expect(known.body.model_info['general.context_length']).toBe(104_857);
  });

  it('MCP list_models auto stays null when no window is known (deliberate, P2-5 guard)', async () => {
    seedModel('mystery', null);
    seedKey();
    setSetting('enable_mcp', '1'); // MCP is opt-in since #925
    const res = await request(app, 'POST', '/mcp', {
      jsonrpc: '2.0', id: 1, method: 'tools/call',
      params: { name: 'list_models', arguments: { available_only: false } },
    }, { Authorization: `Bearer ${getUnifiedApiKey()}` });
    expect(res.status).toBe(200);
    const toolOut = JSON.parse(res.body.result.content[0].text);
    expect(toolOut.auto.context_window).toBeNull();
  });
});

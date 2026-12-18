import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { getDb, initDb } from '../../db/index.js';
import { encrypt } from '../../lib/crypto.js';
import {
  builtinDiscoveryMode,
  BUILTIN_DISCOVERY_PLATFORMS,
  BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS,
  autoRegistrable,
  builtinDiscoveryEligibility,
  discoverCloudflareModels,
  registerDiscoveredModels,
  resetBuiltinDiscoveryThrottle,
  runBuiltinModelDiscovery,
  runBuiltinModelDiscoveryExclusive,
  triggerBuiltinModelDiscovery,
} from '../../services/builtin-model-discovery.js';
import { parseModelCatalog } from '../../services/model-discovery.js';
import { applyProxyUrl } from '../../lib/proxy.js';
import { applyCatalog } from '../../services/catalog-sync.js';
import { recordCatalogModelTombstone, isCatalogManagedModel } from '../../services/model-state.js';

// #1348: built-in OpenAI-compatible providers the signed catalog carries no
// models for fill their list from their own /models. These tests pin the
// eligibility rules (allowlist, catalog-managed, Premium-gated), the
// precedence of catalog and user rows over discovered ones, and how the
// catalog adopts and retires discovered rows later.

type AnyCatalog = Parameters<typeof applyCatalog>[1];

const realFetch = globalThis.fetch;
const ORIGINAL_MODE = process.env.BUILTIN_MODEL_DISCOVERY;
const ORIGINAL_PATTERNS = process.env.CUSTOM_MODEL_SYNC_FREE_PATTERNS;

function catalogModel(platform: string, modelId: string, enabled = true): AnyCatalog['models'][number] {
  return {
    platform,
    modelId,
    displayName: `${modelId} (catalog)`,
    intelligenceRank: 10,
    speedRank: 5,
    sizeLabel: 'Large',
    limits: { rpm: 30, rpd: 1000, tpm: null, tpd: null },
    monthlyTokenBudget: '~1M',
    contextWindow: 131072,
    enabled,
    supportsVision: false,
    supportsTools: true,
  };
}

function catalogOf(models: AnyCatalog['models'], extra: Partial<AnyCatalog> = {}): AnyCatalog {
  return { version: '2099.01.01', generatedAt: new Date().toISOString(), tier: 'monthly', models, quirks: [], ...extra };
}

/** Pretend `catalog` was the last one applied (what appliedCatalogPlatforms reads). */
function cacheAppliedCatalog(catalog: AnyCatalog): void {
  getDb().prepare(`
    INSERT INTO settings (key, value) VALUES ('catalog_applied_json', ?)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value
  `).run(JSON.stringify(catalog));
}

function addKey(platform: string, secret = 'sk-test', status = 'healthy'): number {
  const { encrypted, iv, authTag } = encrypt(secret);
  const info = getDb().prepare(`
    INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
    VALUES (?, '', ?, ?, ?, ?, 1)
  `).run(platform, encrypted, iv, authTag, status);
  return Number(info.lastInsertRowid);
}

function stubModels(ids: Array<string | Record<string, unknown>>) {
  const mock = vi.fn(async () => new Response(
    JSON.stringify({ object: 'list', data: ids.map(id => typeof id === 'string' ? { id } : id) }),
    { status: 200, headers: { 'content-type': 'application/json' } },
  ));
  globalThis.fetch = mock as any;
  return mock;
}

function rows(platform: string) {
  return getDb().prepare(
    'SELECT id, model_id, source, display_name, enabled, key_id FROM models WHERE platform = ? ORDER BY model_id',
  ).all(platform) as Array<{ id: number; model_id: string; source: string; display_name: string; enabled: number; key_id: number | null }>;
}

describe('built-in model discovery (#1348)', () => {
  // Proxy env vars this VM exports (ALL_PROXY → hatch-egress-proxy) make
  // proxyFetch route through undici's ProxyAgent instead of the global fetch
  // these tests stub. Discovery is about the catalog, not the transport, so
  // every case runs with the proxy unset and the cached proxy state reset to
  // direct — otherwise the stubs never see the request and the tests hit the
  // real upstreams (401s in this environment).
  const PROXY_ENV_VARS = ['ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy', 'PROXY_URL', 'NO_PROXY', 'no_proxy'] as const;
  const savedProxyEnv = new Map<string, string>();
  beforeEach(() => {
    for (const name of PROXY_ENV_VARS) {
      if (process.env[name] !== undefined) savedProxyEnv.set(name, process.env[name]!);
      delete process.env[name];
    }
    applyProxyUrl('');
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    process.env.BUILTIN_MODEL_DISCOVERY = 'auto';
    delete process.env.CUSTOM_MODEL_SYNC_FREE_PATTERNS;
    initDb(':memory:');
    resetBuiltinDiscoveryThrottle();
  });

  afterEach(() => {
    globalThis.fetch = realFetch;
    vi.restoreAllMocks();
    for (const name of PROXY_ENV_VARS) delete process.env[name];
    for (const [name, value] of savedProxyEnv) process.env[name] = value;
    savedProxyEnv.clear();
    if (ORIGINAL_MODE === undefined) delete process.env.BUILTIN_MODEL_DISCOVERY;
    else process.env.BUILTIN_MODEL_DISCOVERY = ORIGINAL_MODE;
    if (ORIGINAL_PATTERNS === undefined) delete process.env.CUSTOM_MODEL_SYNC_FREE_PATTERNS;
    else process.env.CUSTOM_MODEL_SYNC_FREE_PATTERNS = ORIGINAL_PATTERNS;
  });

  it('defaults to manual so nothing is registered without the operator picking it', () => {
    delete process.env.BUILTIN_MODEL_DISCOVERY;
    expect(builtinDiscoveryMode()).toBe('manual');
    process.env.BUILTIN_MODEL_DISCOVERY = 'auto';
    expect(builtinDiscoveryMode()).toBe('auto');
  });

  describe('eligibility', () => {
    it('allows only the allowlisted platforms the catalog does not carry', () => {
      const db = getDb();
      expect(builtinDiscoveryEligibility(db, 'siliconflow').eligible).toBe(true);
      expect(builtinDiscoveryEligibility(db, 'longcat').eligible).toBe(true);
      // Catalog-managed providers are never discoverable, whatever their state.
      expect(builtinDiscoveryEligibility(db, 'groq')).toMatchObject({ eligible: false, reason: 'not_allowlisted' });
      expect(builtinDiscoveryEligibility(db, 'custom').eligible).toBe(false);
    });

    it('keeps Premium-window and audited-off providers out of the allowlist', () => {
      // routeway ships enabled rows in the Premium catalog only (not yet
      // aged into free); reka/navy/opencode/orcarouter/xfyun carry disabled
      // rows the audit keeps off. A free install cannot see either, so the
      // allowlist is what keeps discovery from bypassing the gate. (radeon
      // used to sit here too; it moved to the supplement tier in Phase 9,
      // once the pts misread was fixed — see the test below.)
      for (const gated of ['routeway', 'reka', 'navy', 'opencode', 'orcarouter', 'xfyun']) {
        expect(BUILTIN_DISCOVERY_PLATFORMS).not.toContain(gated);
        expect(builtinDiscoveryEligibility(getDb(), gated).eligible).toBe(false);
      }
    });

    it('is off limits once the applied catalog lists the platform, even with a disabled row', () => {
      cacheAppliedCatalog(catalogOf([catalogModel('siliconflow', 'Qwen/Qwen3-8B', false)]));
      expect(builtinDiscoveryEligibility(getDb(), 'siliconflow')).toMatchObject({ eligible: false, reason: 'catalog_managed' });
      expect(builtinDiscoveryEligibility(getDb(), 'longcat').eligible).toBe(true);
    });

    // Phase 6 supplement tier: the catalog manages these platforms, but
    // thinly — discovery supplements them, so catalog-managed is not a bar.
    it('supplement platforms stay eligible when the catalog manages them', () => {
      cacheAppliedCatalog(catalogOf([
        catalogModel('modelscope', 'Qwen/Qwen3-8B'),
        catalogModel('nvidia', 'nvidia/llama-3.1-nemotron-70b-instruct'),
        catalogModel('cloudflare', '@cf/meta/llama-3.3-70b-instruct-fp8-fast'),
        catalogModel('radeon', 'DeepSeek-V4-Flash'),
        catalogModel('siliconflow', 'Qwen/Qwen3-8B', false),
      ]));
      const db = getDb();
      expect(BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS).toEqual(['modelscope', 'nvidia', 'openrouter', 'cloudflare', 'kilo', 'radeon']);
      expect(builtinDiscoveryEligibility(db, 'modelscope')).toMatchObject({ eligible: true, strategy: 'openai-compat' });
      expect(builtinDiscoveryEligibility(db, 'nvidia')).toMatchObject({ eligible: true, strategy: 'openai-compat' });
      expect(builtinDiscoveryEligibility(db, 'openrouter')).toMatchObject({ eligible: true, strategy: 'openai-compat' });
      expect(builtinDiscoveryEligibility(db, 'kilo')).toMatchObject({ eligible: true, strategy: 'openai-compat' });
      expect(builtinDiscoveryEligibility(db, 'radeon')).toMatchObject({ eligible: true, strategy: 'openai-compat' });
      expect(builtinDiscoveryEligibility(db, 'cloudflare')).toMatchObject({ eligible: true, strategy: 'cloudflare' });
      // Tier 1 is unchanged: a catalog-managed tier-1 platform is off limits.
      expect(builtinDiscoveryEligibility(db, 'siliconflow')).toMatchObject({ eligible: false, reason: 'catalog_managed' });
    });

    // Phase 9: radeon joined the supplement tier once the pts misread was
    // fixed — the feed carries only 2 radeon models while the live roster
    // serves 16, so discovery is the sanctioned gap-filler here.
    it('admits radeon to the supplement tier now the pts misread is fixed', () => {
      expect(BUILTIN_DISCOVERY_PLATFORMS).not.toContain('radeon');
      expect(BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS).toContain('radeon');
      expect(builtinDiscoveryEligibility(getDb(), 'radeon')).toMatchObject({ eligible: true, strategy: 'openai-compat' });
    });

    it('honors a names-only managedPlatforms entry (Premium window, no rows in this tier)', () => {
      cacheAppliedCatalog(catalogOf([], { managedPlatforms: ['longcat'] }));
      expect(builtinDiscoveryEligibility(getDb(), 'longcat')).toMatchObject({ eligible: false, reason: 'catalog_managed' });
    });

    it('can be switched off', () => {
      process.env.BUILTIN_MODEL_DISCOVERY = 'off';
      expect(builtinDiscoveryEligibility(getDb(), 'siliconflow')).toMatchObject({ eligible: false, reason: 'disabled' });
    });
  });

  describe('registration precedence', () => {
    it('writes discovered rows that route like catalog rows but are marked discovered', () => {
      const result = registerDiscoveredModels(getDb(), 'siliconflow', [{ modelId: 'deepseek-ai/DeepSeek-V3', contextWindow: 65536 }], { explicit: false });
      expect(result.created).toEqual(['deepseek-ai/DeepSeek-V3']);
      const [row] = rows('siliconflow');
      expect(row).toMatchObject({ model_id: 'deepseek-ai/DeepSeek-V3', source: 'discovered', enabled: 1, key_id: null });
      expect(getDb().prepare('SELECT 1 FROM fallback_config WHERE model_db_id = ?').get(row!.id)).toBeTruthy();
      // Deleting one records a catalog tombstone, the "stays deleted" contract.
      expect(isCatalogManagedModel({ platform: 'siliconflow', key_id: null, source: 'discovered' })).toBe(true);
    });

    it('never overwrites an existing catalog or user row', () => {
      const db = getDb();
      db.prepare(`INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, source)
                  VALUES ('siliconflow', 'from-user', 'Mine', 1, 1, 'Large', 'user')`).run();
      const result = registerDiscoveredModels(db, 'siliconflow', [{ modelId: 'from-user' }, { modelId: 'fresh' }], { explicit: true });
      expect(result.existing).toEqual(['from-user']);
      expect(result.created).toEqual(['fresh']);
      expect(rows('siliconflow').find(r => r.model_id === 'from-user')).toMatchObject({ source: 'user', display_name: 'Mine' });
    });

    it('keeps a deleted model deleted on automatic passes; an explicit pick lifts it', () => {
      const db = getDb();
      recordCatalogModelTombstone(db, 'chat', 'siliconflow', 'gone');
      expect(registerDiscoveredModels(db, 'siliconflow', [{ modelId: 'gone' }], { explicit: false }).tombstoned).toEqual(['gone']);
      expect(rows('siliconflow')).toEqual([]);
      expect(registerDiscoveredModels(db, 'siliconflow', [{ modelId: 'gone' }], { explicit: true }).created).toEqual(['gone']);
    });
  });

  describe('automatic filtering', () => {
    it('registers chat models only and skips models the upstream prices as paid', () => {
      const { accepted, nonChat, paid } = autoRegistrable([
        { id: 'chat-a', ownedBy: null },
        { id: 'text-embedding-3', ownedBy: null, kind: 'embedding' },
        { id: 'black-forest-labs/FLUX.1-schnell', ownedBy: null, kind: 'image' },
        { id: 'paid-chat', ownedBy: null, priceNote: '$1/M in $2/M out', isFree: false },
        { id: 'free-chat', ownedBy: null, priceNote: 'free', isFree: true },
      ]);
      expect(accepted.map(m => m.id)).toEqual(['chat-a', 'free-chat']);
      expect(nonChat).toBe(2);
      expect(paid).toBe(1);
    });

    it('applies CUSTOM_MODEL_SYNC_FREE_PATTERNS when set', () => {
      process.env.CUSTOM_MODEL_SYNC_FREE_PATTERNS = '*:free';
      const { accepted } = autoRegistrable([{ id: 'a:free', ownedBy: null }, { id: 'b', ownedBy: null }]);
      expect(accepted.map(m => m.id)).toEqual(['a:free']);
    });

    // Phase 6: routers never mix into ordinary chat models in the automatic
    // pass, and the dry-run kind leaks are non-chat now. Built through the
    // real parser so kind/router flags come from the id, as in production.
    it('skips router endpoints and the Phase 6 kind leaks', () => {
      const models = parseModelCatalog({ data: [
        { id: 'chat-a' },
        { id: 'Qwen/Qwen-Image-Edit' },
        { id: 'nvidia/nv-embedqa-mistral-7b-v2' },
        { id: 'nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1' },
        { id: 'openrouter/auto' },
        { id: 'kilo-auto/balanced' },
        { id: 'perplexity-ai/pplx-decider-v1.3' },
        { id: 'paid-chat', pricing: { prompt: '0.001', completion: '0.002' } },
      ] });
      const { accepted, nonChat, paid, router } = autoRegistrable(models);
      expect(accepted.map(m => m.id)).toEqual(['chat-a']);
      expect(nonChat).toBe(3);
      expect(router).toBe(3);
      expect(paid).toBe(1);
    });

    // Phase 9: the live radeon roster, shaped as the endpoint serves it
    // (verified by a live fetch 2026-12-18: top-level `output` AND
    // `architecture.output_modalities` with identical values, decimal-string
    // pts pricing, context_length as served). Before the pts fix this parsed
    // as 15 paid / 1 non-chat / 0 accepted; now the 12 chat models are
    // accepted, the embedding model is non-chat, and the 3 decision
    // endpoints are routers — none is judged paid.
    // MiniCPM-V-4.7-1B context is 200000 as served; AMD's docs table says
    // 262144, but the docs themselves name GET /v1/models the source of
    // truth, so the served value wins.
    it('accepts the 12 radeon chat models and keeps the 4 non-chat ones out', () => {
      const roster = (id: string, output: string[], prompt: string, completion: string, context: number, visionInput: boolean) =>
        ({
          id,
          output,
          architecture: {
            input_modalities: visionInput ? ['text', 'image'] : ['text'],
            output_modalities: output,
          },
          context_length: context,
          pricing: { prompt, completion, input_cache_read: null },
        });
      const models = parseModelCatalog({ data: [
        roster('Clef', ['decision'], '3.5e-8', '0', 0, true),
        roster('d3', ['decision'], '3.5e-8', '0', 0, true),
        roster('d3-flash', ['decision'], '3.5e-8', '0', 0, true),
        roster('DeepSeek-V4.1-Flash', ['text'], '2.8e-7', '5.6e-7', 1048576, true),
        roster('DeepSeek-V4-Flash', ['text'], '1.4e-7', '2.8e-7', 1048576, false),
        roster('Gemma-4-31B-IT', ['text'], '3.5e-8', '7e-8', 262144, true),
        roster('GLM-5.3-Flash', ['text'], '1.4e-7', '2.8e-7', 262144, true),
        roster('Hy4-flash', ['text'], '1.4e-7', '2.8e-7', 1048320, true),
        roster('MiMo-V2.6-Flash', ['text'], '1.4e-7', '2.8e-7', 1048576, true),
        roster('MiniCPM5-2B', ['text'], '3.5e-8', '7e-8', 131072, false),
        roster('MiniCPM-V-4.7-1B', ['text'], '3.5e-8', '7e-8', 200000, true),
        roster('MiniCPM-V-4.7-35B-A3B', ['text'], '3.5e-8', '7e-8', 262144, true),
        roster('Qwen3.8-27B', ['text'], '3.5e-8', '7e-8', 262144, true),
        roster('Qwen3.8-Flash-Next', ['text'], '3.666e-8', '7.333e-8', 262144, false),
        roster('Qwen3-Embedding-8B', ['embedding'], '3.5e-8', '0', 0, false),
        roster('Qwen4-35B-A3B', ['text'], '3.5e-8', '7e-8', 1048576, true),
      ] }, 'radeon');
      const { accepted, nonChat, paid, router } = autoRegistrable(models, 'radeon');
      expect(accepted.map(m => m.id)).toEqual([
        'DeepSeek-V4-Flash', 'DeepSeek-V4.1-Flash', 'Gemma-4-31B-IT', 'GLM-5.3-Flash',
        'Hy4-flash', 'MiMo-V2.6-Flash', 'MiniCPM-V-4.7-1B',
        'MiniCPM-V-4.7-35B-A3B', 'MiniCPM5-2B', 'Qwen3.8-27B', 'Qwen3.8-Flash-Next', 'Qwen4-35B-A3B',
      ]);
      expect(nonChat).toBe(1);
      expect(router).toBe(3);
      expect(paid).toBe(0);
    });
  });

  describe('runBuiltinModelDiscovery', () => {
    it('fetches the registered base URL with the stored key and registers new chat models', async () => {
      addKey('siliconflow', 'sk-silicon');
      const mock = stubModels(['deepseek-ai/DeepSeek-V3', 'BAAI/bge-m3-embedding', 'Qwen/Qwen3-8B']);

      const result = await runBuiltinModelDiscovery(getDb());

      expect(String(mock.mock.calls[0]![0])).toBe('https://api.siliconflow.com/v1/models');
      const init = mock.mock.calls[0]![1] as RequestInit;
      expect((init.headers as Record<string, string>).Authorization).toBe('Bearer sk-silicon');
      expect(result.added).toBe(2);
      expect(result.nonChatSkipped).toBe(1);
      expect(rows('siliconflow').map(r => r.model_id)).toEqual(['Qwen/Qwen3-8B', 'deepseek-ai/DeepSeek-V3']);
    });

    it('does nothing for a platform without a usable key, or in manual mode', async () => {
      const mock = stubModels(['x']);
      expect((await runBuiltinModelDiscovery(getDb())).platforms).toBe(0);
      addKey('siliconflow');
      process.env.BUILTIN_MODEL_DISCOVERY = 'manual';
      expect((await runBuiltinModelDiscovery(getDb())).platforms).toBe(0);
      expect(mock).not.toHaveBeenCalled();
    });

    it('never touches a Premium-gated platform even with a healthy key', async () => {
      addKey('routeway');
      const mock = stubModels(['a:free']);
      await runBuiltinModelDiscovery(getDb(), 'routeway');
      expect(triggerBuiltinModelDiscovery(getDb(), 'routeway', 'key_added')).toBeNull();
      expect(mock).not.toHaveBeenCalled();
      expect(rows('routeway')).toEqual([]);
    });

    it('records upstream failures without throwing', async () => {
      addKey('longcat');
      globalThis.fetch = vi.fn(async () => new Response('{"error":{"message":"bad key"}}', { status: 401 })) as any;
      const result = await runBuiltinModelDiscovery(getDb());
      expect(result.failures).toEqual([{ platform: 'longcat', error: expect.stringContaining('rejected the key') }]);
    });

    it('the healthy-check trigger runs once for an empty platform and then stays quiet', async () => {
      addKey('longcat');
      const mock = stubModels(['LongCat-Flash-Chat']);
      await triggerBuiltinModelDiscovery(getDb(), 'longcat', 'healthy');
      expect(rows('longcat').map(r => r.model_id)).toEqual(['LongCat-Flash-Chat']);
      expect(triggerBuiltinModelDiscovery(getDb(), 'longcat', 'healthy')).toBeNull();
      expect(mock).toHaveBeenCalledTimes(1);
    });

    // Phase 6 dry-run: fetch and classify only — the DB is byte-identical
    // afterwards, and the preview says what a real pass would add.
    it('dry-run previews without writing anything', async () => {
      const db = getDb();
      addKey('modelscope');
      db.prepare(`INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, source)
                  VALUES ('modelscope', 'Qwen/Qwen3-8B', 'Qwen3-8B (catalog)', 10, 5, 'Large', 'catalog')`).run();
      const mock = stubModels([
        'Qwen/Qwen3.5-27B',
        'Qwen/Qwen3-8B',
        'Qwen/Qwen-Image-Edit',
        'openrouter/auto',
        { id: 'paid-model', pricing: { prompt: '0.001', completion: '0.002' } },
      ]);

      const result = await runBuiltinModelDiscovery(db, 'modelscope', { dryRun: true });

      expect(result.dryRun).toBe(true);
      expect(result.platforms).toBe(1);
      expect(result.preview).toEqual([{
        platform: 'modelscope',
        wouldAdd: ['Qwen/Qwen3.5-27B'],
        existing: ['Qwen/Qwen3-8B'],
        tombstoned: [],
        nonChatSkipped: 1,
        paidSkipped: 1,
        routerSkipped: 1,
        probePending: 0,
        // Phase 8: no floor configured here, so nothing is floor-filtered.
        floorSkipped: 0,
        wouldPrune: [],
      }]);
      expect(result.added).toBe(1);
      expect(mock).toHaveBeenCalledTimes(1);
      expect(rows('modelscope').map(r => r.model_id)).toEqual(['Qwen/Qwen3-8B']);
    });

    it('dry-run works in manual mode (it only reads)', async () => {
      addKey('siliconflow');
      const mock = stubModels(['deepseek-ai/DeepSeek-V3']);
      process.env.BUILTIN_MODEL_DISCOVERY = 'manual';
      const result = await runBuiltinModelDiscovery(getDb(), 'siliconflow', { dryRun: true });
      expect(result.preview?.[0]?.wouldAdd).toEqual(['deepseek-ai/DeepSeek-V3']);
      expect(rows('siliconflow')).toEqual([]);
      expect(mock).toHaveBeenCalledTimes(1);
    });

    // Phase 6 Cloudflare: the search endpoint lists every Workers AI model,
    // so only Text Generation rows are discovered, and fresh candidates are
    // liveness-probed before registration.
    it('discovers Cloudflare Text Generation models and probes fresh candidates', async () => {
      addKey('cloudflare', 'testaccountid:testtoken');
      const mock = vi.fn(async (url: unknown, init?: RequestInit) => {
        const u = String(url);
        if (u.includes('/ai/models/search')) {
          return new Response(JSON.stringify({ success: true, result: [
            { name: '@cf/test/new-chat', task: { name: 'Text Generation' } },
            { name: '@cf/test/dead-chat', task: { name: 'Text Generation' } },
            { name: '@cf/test/embed-model', task: { name: 'Text Embeddings' } },
          ] }), { status: 200, headers: { 'content-type': 'application/json' } });
        }
        if (u.includes('/ai/v1/chat/completions')) {
          const model = JSON.parse(String(init?.body ?? '{}')).model as string;
          if (model === '@cf/test/new-chat') {
            return new Response(JSON.stringify({ choices: [{ message: { content: 'pong' } }] }),
              { status: 200, headers: { 'content-type': 'application/json' } });
          }
          return new Response(JSON.stringify({ error: { message: 'model not found' } }),
            { status: 404, headers: { 'content-type': 'application/json' } });
        }
        throw new Error(`unexpected url ${u}`);
      });
      globalThis.fetch = mock as any;

      const result = await runBuiltinModelDiscovery(getDb(), 'cloudflare', { explicit: true });

      expect(result.platforms).toBe(1);
      expect(result.added).toBe(1);
      expect(result.probeSkipped).toBe(1);
      expect(result.failures).toEqual([]);
      // initDb seeds baseline catalog rows for cloudflare too, so look the
      // new row up by id instead of asserting the whole platform.
      const found = rows('cloudflare');
      expect(found.find(r => r.model_id === '@cf/test/new-chat')).toMatchObject({ source: 'discovered', enabled: 1 });
      expect(found.find(r => r.model_id === '@cf/test/dead-chat')).toBeUndefined();
    });

    it('discoverCloudflareModels reads task names, not the UUID ids', async () => {
      addKey('cloudflare', 'testaccountid:testtoken');
      globalThis.fetch = vi.fn(async () => new Response(JSON.stringify({ success: true, result: [
        { name: '@cf/test/chat-a', task: { id: 'some-uuid', name: 'Text Generation' } },
        { name: '@cf/test/tts-a', task: { id: 'other-uuid', name: 'Text-to-Speech' } },
      ] }), { status: 200, headers: { 'content-type': 'application/json' } })) as any;
      const key = getDb().prepare('SELECT * FROM api_keys WHERE platform = ?').get('cloudflare') as any;
      const found = await discoverCloudflareModels(key);
      expect(found.map(m => m.id)).toEqual(['@cf/test/chat-a']);
    });
  });

  // Phase 6 adversarial-review fixes (2026-12-17): dry-run write-freedom,
  // supplement staleness, probe bounds/abort, probe content criterion,
  // Cloudflare search hardening, single-flight guard.
  describe('review fixes', () => {
    function quotaObservationCount(): number {
      return (getDb().prepare('SELECT COUNT(*) AS c FROM provider_quota_state').get() as { c: number }).c;
    }

    function stubModelsWithQuotaHeaders(ids: string[]) {
      const mock = vi.fn(async () => new Response(
        JSON.stringify({ object: 'list', data: ids.map(id => ({ id })) }),
        { status: 200, headers: { 'content-type': 'application/json', 'x-ratelimit-limit-requests': '100', 'x-ratelimit-remaining-requests': '99' } },
      ));
      globalThis.fetch = mock as any;
      return mock;
    }

    function sqliteDaysAgo(days: number): string {
      return new Date(Date.now() - days * 24 * 60 * 60 * 1000).toISOString().replace('T', ' ').slice(0, 19);
    }

    function seedDiscovered(platform: string, modelId: string, lastSeen: string | null): number {
      const info = getDb().prepare(`
        INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, source, last_seen_at, enabled)
        VALUES (?, ?, ?, 10, 5, 'Large', 'discovered', ?, 1)
      `).run(platform, modelId, modelId, lastSeen);
      const id = Number(info.lastInsertRowid);
      getDb().prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, 1)').run(id, 1);
      return id;
    }

    function lastSeenAt(platform: string, modelId: string): string | null {
      const row = getDb().prepare('SELECT last_seen_at FROM models WHERE platform = ? AND model_id = ?').get(platform, modelId) as { last_seen_at: string | null } | undefined;
      return row?.last_seen_at ?? null;
    }

    it('P1-3: a dry-run records no quota observations, a real run does', async () => {
      addKey('modelscope');
      stubModelsWithQuotaHeaders(['Qwen/Qwen3.5-27B']);

      const preview = await runBuiltinModelDiscovery(getDb(), 'modelscope', { dryRun: true });
      expect(preview.added).toBe(1);
      expect(quotaObservationCount()).toBe(0);

      const real = await runBuiltinModelDiscovery(getDb(), 'modelscope', { explicit: true });
      expect(real.added).toBe(1);
      expect(quotaObservationCount()).toBeGreaterThan(0);
    });

    it('P1-4: a real pass prunes rows unseen for 14 days, keeps recent and NULL rows', async () => {
      const db = getDb();
      addKey('modelscope');
      const staleId = seedDiscovered('modelscope', 'Qwen/old-model', sqliteDaysAgo(15));
      seedDiscovered('modelscope', 'Qwen/recent-model', sqliteDaysAgo(1));
      seedDiscovered('modelscope', 'Qwen/legacy-model', null);
      stubModels(['Qwen/new-model']);

      const result = await runBuiltinModelDiscovery(db, 'modelscope', { explicit: true });

      expect(result.prunedStale).toBe(1);
      expect(result.added).toBe(1);
      expect(rows('modelscope').map(r => r.model_id)).toEqual(['Qwen/legacy-model', 'Qwen/new-model', 'Qwen/recent-model']);
      expect(db.prepare('SELECT 1 FROM fallback_config WHERE model_db_id = ?').get(staleId)).toBeUndefined();
      expect(lastSeenAt('modelscope', 'Qwen/new-model')).not.toBeNull();
    });

    it('P1-4: a seen row gets its last_seen_at refreshed instead of pruned', async () => {
      const db = getDb();
      addKey('modelscope');
      seedDiscovered('modelscope', 'Qwen/seen-model', sqliteDaysAgo(13));
      stubModels(['Qwen/seen-model', 'Qwen/other-model']);

      const before = lastSeenAt('modelscope', 'Qwen/seen-model')!;
      const result = await runBuiltinModelDiscovery(db, 'modelscope', { explicit: true });

      expect(result.prunedStale).toBe(0);
      expect(rows('modelscope').map(r => r.model_id)).toContain('Qwen/seen-model');
      expect(lastSeenAt('modelscope', 'Qwen/seen-model')! > before).toBe(true);
    });

    it('P1-4: a dry-run reports wouldPrune and deletes nothing', async () => {
      const db = getDb();
      addKey('modelscope');
      seedDiscovered('modelscope', 'Qwen/old-model', sqliteDaysAgo(15));
      stubModels(['Qwen/new-model']);

      const result = await runBuiltinModelDiscovery(db, 'modelscope', { dryRun: true });

      expect(result.prunedStale).toBe(0);
      expect(result.preview?.[0]?.wouldPrune).toEqual(['Qwen/old-model']);
      expect(rows('modelscope').map(r => r.model_id)).toEqual(['Qwen/old-model']);
    });

    it('registerDiscoveredModels stamps last_seen_at on insert', async () => {
      const created = registerDiscoveredModels(getDb(), 'siliconflow', [{ modelId: 'x-model' }], { explicit: true });
      expect(created.created).toEqual(['x-model']);
      expect(lastSeenAt('siliconflow', 'x-model')).not.toBeNull();
    });

    function stubCloudflareSearchThenProbe(
      searchResult: Array<Record<string, unknown>>,
      probe: (model: string) => Response,
    ) {
      const probeCalls: string[] = [];
      const mock = vi.fn(async (url: unknown, init?: RequestInit) => {
        const u = String(url);
        if (u.includes('/ai/models/search')) {
          return new Response(JSON.stringify({ success: true, result: searchResult }),
            { status: 200, headers: { 'content-type': 'application/json' } });
        }
        if (u.includes('/ai/v1/chat/completions')) {
          const model = JSON.parse(String(init?.body ?? '{}')).model as string;
          probeCalls.push(model);
          return probe(model);
        }
        throw new Error(`unexpected url ${u}`);
      });
      globalThis.fetch = mock as any;
      return { mock, probeCalls };
    }

    const cfSearchEntry = (name: string) => ({ name, task: { name: 'Text Generation' } });

    it('P1-5: a 429 probe aborts the loop — the rest stay unprobed', async () => {
      addKey('cloudflare', 'testaccountid:testtoken');
      const { probeCalls } = stubCloudflareSearchThenProbe(
        [cfSearchEntry('@cf/test/a'), cfSearchEntry('@cf/test/b'), cfSearchEntry('@cf/test/c')],
        () => new Response(JSON.stringify({ error: { message: 'rate limited' } }),
          { status: 429, headers: { 'content-type': 'application/json' } }),
      );

      const result = await runBuiltinModelDiscovery(getDb(), 'cloudflare', { explicit: true });

      expect(probeCalls).toHaveLength(1);
      expect(result.added).toBe(0);
      expect(result.probeSkipped).toBe(3);
      expect(rows('cloudflare').find(r => r.model_id === '@cf/test/a')).toBeUndefined();
    });

    it('P1-5 follow-up: a 403 probe does NOT abort — it is per-model plan gating', async () => {
      // Live 2026-12-17: deepseek-v4.1-flash-1017 answered 403 "not available
      // on the Workers Free plan" and the old abort rule left 5 servable
      // candidates unprobed. A 403 skips that model; the loop continues.
      addKey('cloudflare', 'testaccountid:testtoken');
      const { probeCalls } = stubCloudflareSearchThenProbe(
        [cfSearchEntry('@cf/test/plan-gated'), cfSearchEntry('@cf/test/ok')],
        (model) => model === '@cf/test/plan-gated'
          ? new Response(JSON.stringify({ error: { message: 'not available on the Workers Free plan' } }),
            { status: 403, headers: { 'content-type': 'application/json' } })
          : new Response(JSON.stringify({ choices: [{ message: { content: 'pong' } }] }),
            { status: 200, headers: { 'content-type': 'application/json' } }),
      );

      const result = await runBuiltinModelDiscovery(getDb(), 'cloudflare', { explicit: true });

      // parseModelCatalog sorts the discovered list, so the probe order is
      // alphabetical, not search order — both were probed.
      expect([...probeCalls].sort()).toEqual(['@cf/test/ok', '@cf/test/plan-gated']);
      expect(result.added).toBe(1);
      expect(result.probeSkipped).toBe(1);
      expect(rows('cloudflare').find(r => r.model_id === '@cf/test/ok')).toBeDefined();
      expect(rows('cloudflare').find(r => r.model_id === '@cf/test/plan-gated')).toBeUndefined();
    });

    it('P1-5: at most 20 Cloudflare candidates are probed per pass', async () => {
      addKey('cloudflare', 'testaccountid:testtoken');
      const names = Array.from({ length: 21 }, (_, i) => `@cf/test/m${i}`);
      const { probeCalls } = stubCloudflareSearchThenProbe(
        names.map(cfSearchEntry),
        () => new Response(JSON.stringify({ choices: [{ message: { content: 'pong' } }] }),
          { status: 200, headers: { 'content-type': 'application/json' } }),
      );

      const result = await runBuiltinModelDiscovery(getDb(), 'cloudflare', { explicit: true });

      expect(probeCalls).toHaveLength(20);
      expect(result.added).toBe(20);
      expect(result.probeSkipped).toBe(1);
    });

    it('P2-5: a probe with empty content fails unless it hit the output cap', async () => {
      addKey('cloudflare', 'testaccountid:testtoken');
      stubCloudflareSearchThenProbe(
        [cfSearchEntry('@cf/test/empty-stop'), cfSearchEntry('@cf/test/empty-length')],
        (model) => {
          const finish = model === '@cf/test/empty-length' ? 'length' : 'stop';
          return new Response(JSON.stringify({ choices: [{ message: { content: '' }, finish_reason: finish }] }),
            { status: 200, headers: { 'content-type': 'application/json' } });
        },
      );

      const result = await runBuiltinModelDiscovery(getDb(), 'cloudflare', { explicit: true });

      expect(result.added).toBe(1);
      expect(result.probeSkipped).toBe(1);
      expect(rows('cloudflare').find(r => r.model_id === '@cf/test/empty-length')).toBeDefined();
      expect(rows('cloudflare').find(r => r.model_id === '@cf/test/empty-stop')).toBeUndefined();
    });

    it('P2-7: Cloudflare search rejects a failure payload and accepts string/cased tasks', async () => {
      addKey('cloudflare', 'testaccountid:testtoken');
      globalThis.fetch = vi.fn(async () => new Response(JSON.stringify({ success: false, result: [], errors: [{ message: 'bad account' }] }),
        { status: 200, headers: { 'content-type': 'application/json' } })) as any;
      const key = getDb().prepare('SELECT * FROM api_keys WHERE platform = ?').get('cloudflare') as any;
      await expect(discoverCloudflareModels(key)).rejects.toThrow('reported failure');

      globalThis.fetch = vi.fn(async () => new Response(JSON.stringify({ success: true, result: [
        { name: '@cf/test/bare-string', task: 'Text Generation' },
        { name: '@cf/test/lower', task: { name: 'text generation' } },
        { name: '@cf/test/no-task' },
        { name: '@cf/test/other', task: { name: 'Text Embeddings' } },
      ] }), { status: 200, headers: { 'content-type': 'application/json' } })) as any;
      const found = await discoverCloudflareModels(key);
      expect(found.map(m => m.id)).toEqual(['@cf/test/bare-string', '@cf/test/lower']);
    });

    it('P2-3: a second concurrent pass returns null until the first finishes', async () => {
      addKey('siliconflow');
      let release!: (res: Response) => void;
      const gate = new Promise<Response>(resolve => { release = resolve; });
      globalThis.fetch = vi.fn(() => gate) as any;
      const first = runBuiltinModelDiscoveryExclusive(getDb(), 'siliconflow', { explicit: true });
      expect(first).not.toBeNull();
      expect(runBuiltinModelDiscoveryExclusive(getDb(), 'siliconflow', { explicit: true })).toBeNull();
      release(new Response(JSON.stringify({ object: 'list', data: [{ id: 'x-model' }] }),
        { status: 200, headers: { 'content-type': 'application/json' } }));
      await expect(first!).resolves.toMatchObject({ added: 1 });
      const again = runBuiltinModelDiscoveryExclusive(getDb(), 'siliconflow', { explicit: true });
      expect(again).not.toBeNull();
      await again!;
    });
  });

  describe('catalog precedence on sync', () => {
    function stripCatalogRows(): AnyCatalog['models'] {
      // Keep every baseline catalog row so the apply only exercises the rows under test.
      return (getDb().prepare("SELECT platform, model_id FROM models WHERE source = 'catalog'").all() as Array<{ platform: string; model_id: string }>)
        .map(r => catalogModel(r.platform, r.model_id));
    }

    it('adopts a discovered row the catalog lists and retires the rest of that platform', () => {
      const db = getDb();
      registerDiscoveredModels(db, 'siliconflow', [{ modelId: 'listed' }, { modelId: 'unlisted' }], { explicit: false });
      registerDiscoveredModels(db, 'longcat', [{ modelId: 'untouched' }], { explicit: false });
      const listedId = rows('siliconflow').find(r => r.model_id === 'listed')!.id;

      applyCatalog(db, catalogOf([...stripCatalogRows(), catalogModel('siliconflow', 'listed')]));

      const silicon = rows('siliconflow');
      expect(silicon).toEqual([
        expect.objectContaining({ id: listedId, model_id: 'listed', source: 'catalog', display_name: 'listed (catalog)' }),
      ]);
      // A platform the catalog still does not manage keeps its discovered rows.
      expect(rows('longcat')).toEqual([expect.objectContaining({ model_id: 'untouched', source: 'discovered' })]);
    });

    it('retires discovered rows when the catalog manages the platform by name only', () => {
      const db = getDb();
      registerDiscoveredModels(db, 'longcat', [{ modelId: 'a' }], { explicit: false });
      applyCatalog(db, catalogOf(stripCatalogRows(), { managedPlatforms: ['longcat'] }));
      expect(rows('longcat')).toEqual([]);
    });

    it('keeps a local disable when the catalog adopts a discovered row', () => {
      const db = getDb();
      registerDiscoveredModels(db, 'siliconflow', [{ modelId: 'listed' }], { explicit: false });
      db.prepare("UPDATE models SET enabled = 0 WHERE platform = 'siliconflow'").run();
      applyCatalog(db, catalogOf([...stripCatalogRows(), catalogModel('siliconflow', 'listed')]));
      expect(rows('siliconflow')[0]).toMatchObject({ source: 'catalog', enabled: 0 });
    });

    // Phase 6: a supplement platform's discovered rows survive the sync —
    // the catalog adopts the rows it lists and leaves the rest discovered,
    // instead of retiring the whole supplement on the next sync.
    it('keeps discovered rows on a supplement platform when the catalog manages it', () => {
      const db = getDb();
      registerDiscoveredModels(db, 'modelscope', [{ modelId: 'kept' }, { modelId: 'listed' }], { explicit: false });
      applyCatalog(db, catalogOf([...stripCatalogRows(), catalogModel('modelscope', 'listed')]));
      const found = rows('modelscope');
      expect(found.find(r => r.model_id === 'kept')).toMatchObject({ source: 'discovered' });
      expect(found.find(r => r.model_id === 'listed')).toMatchObject({ source: 'catalog', display_name: 'listed (catalog)' });
    });
  });
});

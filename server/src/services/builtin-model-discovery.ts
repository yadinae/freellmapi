import { specialistTask } from './specialist-text.js';
import { isToolcallDecision } from '../lib/specialist-ids.js';
import type { Db } from '../db/types.js';
import type { Scheduler } from '../lib/scheduler.js';
import type { Platform } from '@freellmapi/shared/types.js';
import { getProvider } from '../providers/index.js';
import { OpenAICompatProvider } from '../providers/openai-compat.js';
import { decrypt } from '../lib/crypto.js';
import { decryptProxyUrl } from '../lib/key-proxy.js';
import { withKeyProxy } from '../lib/proxy.js';
import { discoverProviderModels, parseModelCatalog, readCappedBody, ModelDiscoveryError, type DiscoveredModel } from './model-discovery.js';
import { appliedCatalogPlatforms, BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS, DISCOVERED_MODEL_SOURCE } from './catalog-sync.js';
import { CloudflareProvider } from '../providers/cloudflare.js';
import { isAbortLikeError } from '../lib/error-classify.js';
import { clearCatalogModelTombstone, isCatalogModelTombstoned } from './model-state.js';
import { customModelSeed } from './custom-model-seed.js';
import { ensureModelInProfiles } from './profile-models.js';
import { customModelSyncFreePatterns, customModelSyncIntervalMs } from './custom-model-sync.js';

// ── Model discovery for built-in providers the catalog does not carry (#1348) ──
//
// Some registered OpenAI-compatible providers have NO rows in the signed
// catalog, so a healthy key for them served nothing and the dashboard had no
// way to fill the gap. This asks the provider's own /models (through the
// registered adapter, with the operator's own key) and registers what it
// serves, the same way custom-endpoint discovery (#488) does.
//
// The signed, audited catalog stays authoritative:
//  - Only an explicit allowlist of platforms is eligible. The rule behind
//    the tier-1 list is "zero rows in the signed catalog on every tier". A
//    free install cannot see the Premium (live) catalog, so it cannot tell a
//    provider the catalog has never carried from one still inside its 30-day
//    Premium window (radeon, routeway) or one the audit keeps switched off
//    with disabled rows (reka, navy, opencode, orcarouter, xfyun). Discovering
//    those would hand free installs models the catalog gates or has ruled
//    out, so the list is decided here, in the binary, not inferred at runtime.
//  - Phase 6 adds a second, supplement tier (BUILTIN_DISCOVERY_SUPPLEMENT_
//    PLATFORMS, owned by catalog-sync.ts): platforms the catalog DOES carry
//    but thinly (kilo 7, modelscope 11, nvidia 12, openrouter 7, cloudflare
//    16 feed rows; dry-run 2026-12-17). Discovery supplements them — the
//    same INSERT-only registration, so a feed row is never overwritten and
//    the catalog still adopts any row it later lists — and catalog-sync
//    exempts them from the #1348 retirement loop, which would otherwise
//    wipe the supplement out on the next 12-hourly sync.
//  - Even an allowlisted platform stops being eligible the moment the applied
//    catalog manages it (any row, or a managedPlatforms entry), or the local
//    DB holds catalog-owned rows for it (the bundled baseline before the first
//    sync). That rule applies to tier 1 only; tier 2 is managed by design.
//    catalog-sync then adopts or retires the discovered rows.
//  - Rows are written with models.source = 'discovered', never 'user': a
//    'user' row outranks the catalog on a collision, a discovered row never
//    does. Writes are INSERT-only: an existing row (catalog, user or an earlier
//    discovery the operator has since tuned) is never touched.
//  - Deleting a discovered model records a catalog tombstone (they count as
//    catalog-managed, see isCatalogManagedModel), and every automatic pass
//    honors it. Only an explicit pick in the dashboard lifts it.

/** Built-in platforms eligible for discovery. Each is OpenAI-compatible and has
 *  zero rows, enabled or disabled, in the signed live catalog (checked against
 *  2026.09.27). Remove a platform here in the same change that adds it to the
 *  catalog; managedPlatforms in the catalog covers binaries already shipped. */
export const BUILTIN_DISCOVERY_PLATFORMS: readonly Platform[] = ['longcat', 'siliconflow'];

/** Supplement tier (Phase 6): platforms the catalog carries thinly, where
 *  discovery supplements rather than replaces the feed. Owned by
 *  catalog-sync.ts (the retirement exemption lives there); re-exported here
 *  so eligibility and the pass read one list. */
export { BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS } from './catalog-sync.js';

/** `BUILTIN_MODEL_DISCOVERY`: 'manual' (default) keeps only the dashboard's
 *  Fetch models action, so nothing is registered without the operator picking
 *  it; 'auto' also discovers on key save, after a healthy check and on the
 *  custom-model sync cadence; 'off' disables both. Manual is the default
 *  because these providers bill funded accounts (SiliconFlow, LongCat) and
 *  label paid models inconsistently, so an automatic pass could route traffic
 *  to models that cost money. */
export type BuiltinDiscoveryMode = 'auto' | 'manual' | 'off';

export function builtinDiscoveryMode(): BuiltinDiscoveryMode {
  const raw = process.env.BUILTIN_MODEL_DISCOVERY?.trim().toLowerCase();
  if (raw === 'auto' || raw === 'off') return raw;
  if (raw === '0' || raw === 'false' || raw === 'disabled') return 'off';
  return 'manual';
}

export type IneligibleReason = 'disabled' | 'not_allowlisted' | 'not_openai_compatible' | 'catalog_managed';

export interface DiscoveryEligibility {
  eligible: boolean;
  reason?: IneligibleReason;
  /** The registered adapter, when eligible via the OpenAI-compatible path. */
  provider?: OpenAICompatProvider;
  /** How the platform's list is fetched: the registered OpenAI-compatible
   *  adapter's /models, or Cloudflare's Workers AI model search endpoint
   *  (the Cloudflare adapter is not OpenAI-compatible). */
  strategy?: 'openai-compat' | 'cloudflare';
}

/** Whether `platform` may fill its model list from its own /models. Tier 1
 *  (BUILTIN_DISCOVERY_PLATFORMS) keeps the #1348 rule: zero catalog rows, and
 *  catalog-managed is off limits. Tier 2 (supplement) is managed by design —
 *  the catalog-managed check is skipped there, because the feed is thin and
 *  discovery is the sanctioned gap-filler; INSERT-only registration and the
 *  catalog-sync retirement exemption are what keep the feed authoritative. */
export function builtinDiscoveryEligibility(db: Db, platform: string): DiscoveryEligibility {
  if (builtinDiscoveryMode() === 'off') return { eligible: false, reason: 'disabled' };
  if ((BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS as readonly string[]).includes(platform)) {
    // Cloudflare has no OpenAI-compatible /models: its list comes from the
    // Workers AI model search endpoint (see discoverCloudflareModels).
    if (platform === 'cloudflare') return { eligible: true, strategy: 'cloudflare' };
    const provider = getProvider(platform as Platform);
    if (!(provider instanceof OpenAICompatProvider)) return { eligible: false, reason: 'not_openai_compatible' };
    return { eligible: true, provider, strategy: 'openai-compat' };
  }
  if (!(BUILTIN_DISCOVERY_PLATFORMS as readonly string[]).includes(platform)) {
    return { eligible: false, reason: 'not_allowlisted' };
  }
  const provider = getProvider(platform as Platform);
  if (!(provider instanceof OpenAICompatProvider)) return { eligible: false, reason: 'not_openai_compatible' };
  if (appliedCatalogPlatforms(db).has(platform) || hasCatalogOwnedRows(db, platform)) {
    return { eligible: false, reason: 'catalog_managed' };
  }
  return { eligible: true, provider, strategy: 'openai-compat' };
}

export function isBuiltinDiscoveryEligible(db: Db, platform: string): boolean {
  return builtinDiscoveryEligibility(db, platform).eligible;
}

/** A human sentence for an ineligible platform, for route errors. */
export function ineligibleMessage(platform: string, reason: IneligibleReason | undefined): string {
  switch (reason) {
    case 'disabled':
      return 'Model discovery for built-in providers is turned off (BUILTIN_MODEL_DISCOVERY=off).';
    case 'catalog_managed':
      return `${platform} models come from the catalog, so they cannot be fetched from the provider.`;
    default:
      return `${platform} models come from the catalog, not from the provider's model list.`;
  }
}

// Catalog-owned rows for this platform in the local DB: chat rows the catalog
// (or the bundled baseline) wrote, or any embedding / media row, which only
// the catalog and the bundled baseline write for a built-in platform.
function hasCatalogOwnedRows(db: Db, platform: string): boolean {
  const row = db.prepare(`
    SELECT (SELECT COUNT(*) FROM models           WHERE platform = ? AND source = 'catalog')
         + (SELECT COUNT(*) FROM embedding_models WHERE platform = ?)
         + (SELECT COUNT(*) FROM media_models     WHERE platform = ?) AS c
  `).get(platform, platform, platform) as { c: number };
  return row.c > 0;
}

interface KeyRow {
  id: number;
  platform: string;
  encrypted_key: string;
  iv: string;
  auth_tag: string;
  proxy_encrypted?: string | null;
  proxy_iv?: string | null;
  proxy_auth_tag?: string | null;
}

/** Fetch the platform's /models with one of its keys, through that key's own
 *  proxy (#590), exactly as the health check reaches it. */
export async function discoverBuiltinModels(
  provider: OpenAICompatProvider,
  key: KeyRow,
  apiKeyOverride?: string,
): Promise<DiscoveredModel[]> {
  const apiKey = apiKeyOverride?.trim() || decrypt(key.encrypted_key, key.iv, key.auth_tag);
  return withKeyProxy(decryptProxyUrl(key), () => discoverProviderModels(provider, apiKey, provider.modelsUrl.replace(/\/models\/?$/, '')));
}

/** Workers AI model search endpoint timeout (Phase 6). */
const CLOUDFLARE_MODELS_SEARCH_TIMEOUT_MS = 30_000;

/**
 * Cloudflare's model list (Phase 6). The Cloudflare adapter is not
 * OpenAI-compatible, so there is no /models to call: the account's model
 * search endpoint lists every Workers AI model, and this filters to the
 * Text Generation task (matched on `task.name` — `task.id` is a UUID) and
 * reuses parseModelCatalog for id-level kind/vision classification. The
 * entry's `name` is the model id; `id` is a UUID, not an id. No price is
 * advertised (Workers AI is neuron-metered), so no priceNote is set and
 * autoRegistrable treats the rows as free — the liveness probe in the
 * automatic pass is what confirms this account can actually call them.
 */
export async function discoverCloudflareModels(
  key: KeyRow,
  apiKeyOverride?: string,
): Promise<DiscoveredModel[]> {
  const plain = apiKeyOverride?.trim() || decrypt(key.encrypted_key, key.iv, key.auth_tag);
  const sep = plain.indexOf(':');
  if (sep === -1) {
    throw new ModelDiscoveryError(502, 'Cloudflare key must be in format "account_id:api_token"');
  }
  const accountId = plain.slice(0, sep);
  const token = plain.slice(sep + 1);
  const url = `https://api.cloudflare.com/client/v4/accounts/${accountId}/ai/models/search`;
  let res: Response;
  try {
    res = await withKeyProxy(decryptProxyUrl(key), () =>
      fetch(url, {
        headers: { Authorization: `Bearer ${token}` },
        signal: AbortSignal.timeout(CLOUDFLARE_MODELS_SEARCH_TIMEOUT_MS),
      }));
  } catch (err) {
    const reason = isAbortLikeError(err) ? 'timed out' : ((err as Error)?.message ?? 'unknown error');
    throw new ModelDiscoveryError(502, `Could not reach Cloudflare model search: ${reason}`);
  }
  const bodyText = await readCappedBody(res);
  if (!res.ok) {
    if (res.status === 401 || res.status === 403) {
      throw new ModelDiscoveryError(401, `Cloudflare model search rejected the key (HTTP ${res.status})`);
    }
    throw new ModelDiscoveryError(502, `Cloudflare model search returned HTTP ${res.status}`);
  }
  let payload: unknown;
  try {
    payload = JSON.parse(bodyText);
  } catch {
    throw new ModelDiscoveryError(502, 'Cloudflare model search did not return JSON.');
  }
  const result = (payload as { success?: unknown; result?: unknown } | null)?.result;
  if (!Array.isArray(result)) {
    throw new ModelDiscoveryError(502, 'Cloudflare model search did not return a model list in a format this gateway understands.');
  }
  const names = result
    .filter((entry): entry is { name: string; task?: { name?: string } } =>
      typeof (entry as { name?: unknown })?.name === 'string'
      && (entry as { task?: { name?: unknown } }).task?.name === 'Text Generation')
    .map(entry => entry.name);
  return parseModelCatalog(names);
}

/**
 * Liveness probe for one Cloudflare candidate (Phase 6): the search endpoint
 * lists every Workers AI model, not what this account can call, so a fresh
 * candidate is only registered after one minimal chat round-trip answers.
 * Success is "answered without throwing with at least one choice" — content
 * is not judged, so a reasoning model's empty first reply still counts, and
 * the probe never writes a `requests` row (the provider call alone does not
 * log; the neuron meter settles like any other call).
 */
async function probeCloudflareModel(apiKey: string, modelId: string): Promise<void> {
  const provider = new CloudflareProvider();
  const res = await provider.chatCompletion(
    apiKey,
    [{ role: 'user', content: 'ping' }],
    modelId,
    { max_tokens: 64, timeoutMs: 30_000 },
  );
  if (!res.choices || res.choices.length === 0) throw new Error('no choices returned');
}

/** Discovered model ids already present on this platform, in any provenance. */
export function registeredModelIds(db: Db, platform: string): Set<string> {
  return new Set(
    (db.prepare("SELECT model_id FROM models WHERE platform = ? AND endpoint_scope = ''").all(platform) as { model_id: string }[])
      .map(r => r.model_id),
  );
}

export interface DiscoveredEntry {
  modelId: string;
  contextWindow?: number;
  vision?: boolean;
}

export interface RegisterDiscoveredResult {
  created: string[];
  /** Already present (catalog, user or earlier discovery): left untouched. */
  existing: string[];
  /** Deleted by the operator and not lifted (automatic passes only). */
  tombstoned: string[];
}

/**
 * Insert discovered chat models for a built-in platform. INSERT-only: a row
 * that already exists for (platform, model_id) in the built-in scope is never
 * updated, so catalog rows, user rows and anything the operator tuned by hand
 * all win. `explicit` marks a pick the operator made in the dashboard, which
 * lifts a previous deletion, the way re-adding a custom model does (#926).
 */
export function registerDiscoveredModels(
  db: Db,
  platform: string,
  entries: DiscoveredEntry[],
  options: { explicit: boolean },
): RegisterDiscoveredResult {
  return db.transaction(() => {
    const result: RegisterDiscoveredResult = { created: [], existing: [], tombstoned: [] };
    const seed = customModelSeed(db);
    const exists = db.prepare("SELECT 1 FROM models WHERE platform = ? AND model_id = ? AND endpoint_scope = ''");
    const insert = db.prepare(`
      INSERT INTO models
        (platform, model_id, display_name, intelligence_rank, speed_rank, size_label,
         rpm_limit, rpd_limit, tpm_limit, tpd_limit, monthly_token_budget, context_window, enabled, key_id,
         supports_tools, supports_vision, source, endpoint_scope)
      VALUES (@platform, @modelId, @modelId, @intelligenceRank, @speedRank, @sizeLabel,
         NULL, NULL, NULL, NULL, '', @contextWindow, 1, NULL,
         1, @vision, @source, '')
      ON CONFLICT(platform, model_id, endpoint_scope) DO NOTHING
    `);
    const selectId = db.prepare("SELECT id FROM models WHERE platform = ? AND model_id = ? AND endpoint_scope = ''");
    const inChain = db.prepare('SELECT 1 FROM fallback_config WHERE model_db_id = ?');
    const maxPriority = db.prepare('SELECT COALESCE(MAX(priority), 0) AS m FROM fallback_config');
    const addToChain = db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, 1)');

    for (const entry of entries) {
      if (exists.get(platform, entry.modelId)) {
        result.existing.push(entry.modelId);
        continue;
      }
      if (isCatalogModelTombstoned(db, 'chat', platform, entry.modelId)) {
        if (!options.explicit) {
          result.tombstoned.push(entry.modelId);
          continue;
        }
        clearCatalogModelTombstone(db, 'chat', platform, entry.modelId);
      }
      insert.run({
        platform,
        modelId: entry.modelId,
        intelligenceRank: seed.intelligenceRank,
        speedRank: seed.speedRank,
        sizeLabel: seed.sizeLabel,
        contextWindow: entry.contextWindow ?? null,
        vision: entry.vision ? 1 : 0,
        source: DISCOVERED_MODEL_SOURCE,
      });
      const row = selectId.get(platform, entry.modelId) as { id: number };
      if (!inChain.get(row.id)) {
        addToChain.run(row.id, (maxPriority.get() as { m: number }).m + 1);
      }
      ensureModelInProfiles(db, row.id);
      result.created.push(entry.modelId);
    }
    return result;
  })();
}

/** Glob match where `*` matches any run of chars (incl. empty). */
function patternMatches(pattern: string, id: string): boolean {
  const escaped = pattern.split('*').map(seg => seg.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  return new RegExp(`^${escaped.join('.*')}$`).test(id);
}

/**
 * Which discovered models an AUTOMATIC pass may register. Stricter than a
 * dashboard pick, because nobody looked at the list:
 *  - chat only: embedding, image, audio, transcription and video ids are
 *    skipped (#1051), as in the custom-model sync;
 *  - routers/aggregators/decision endpoints are skipped (Phase 6): they
 *    answer, but auto-routing through one double-routes and attributes the
 *    inner model's latency/quality to the router id, so they never mix into
 *    ordinary chat models here — the dashboard Fetch flow still lists them
 *    for an explicit pick;
 *  - an upstream that prices a model and says it is not free is skipped;
 *  - CUSTOM_MODEL_SYNC_FREE_PATTERNS, when set, applies here too (#746).
 */
export function autoRegistrable(models: DiscoveredModel[], platform?: string): { accepted: DiscoveredModel[]; nonChat: number; paid: number; router: number } {
  const freePatterns = customModelSyncFreePatterns();
  const accepted: DiscoveredModel[] = [];
  let nonChat = 0;
  let paid = 0;
  let router = 0;
  for (const model of models) {
    if (model.kind !== undefined || specialistTask(model.id, platform) || isToolcallDecision(platform,model.id)) { nonChat += 1; continue; }
    if (model.router === true) { router += 1; continue; }
    if (model.priceNote !== undefined && model.isFree !== true) { paid += 1; continue; }
    if (freePatterns.length > 0 && !freePatterns.some(p => patternMatches(p, model.id))) { paid += 1; continue; }
    accepted.push(model);
  }
  return { accepted, nonChat, paid, router };
}

export interface BuiltinDiscoveryPreview {
  platform: string;
  /** Accepted models not yet registered and not tombstoned — what a real pass would add. */
  wouldAdd: string[];
  /** Accepted models already present (catalog, user or earlier discovery). */
  existing: string[];
  /** Accepted models the operator deleted (automatic passes honor the tombstone). */
  tombstoned: string[];
  nonChatSkipped: number;
  paidSkipped: number;
  routerSkipped: number;
  /** Cloudflare candidates awaiting a liveness probe (dry-run probes nothing). */
  probePending: number;
}

export interface BuiltinDiscoveryResult {
  platforms: number;
  added: number;
  skipped: number;
  tombstoned: number;
  nonChatSkipped: number;
  paidSkipped: number;
  routerSkipped: number;
  /** Cloudflare candidates whose liveness probe failed (real runs only). */
  probeSkipped: number;
  failures: Array<{ platform: string; error: string }>;
  /** True when this result is a preview: nothing was written, nothing probed. */
  dryRun?: boolean;
  /** Per-platform preview, dry-run only. */
  preview?: BuiltinDiscoveryPreview[];
}

export interface BuiltinDiscoveryRunOptions {
  /** Preview only: fetch and classify, report what would be added, write
   *  nothing, probe nothing. A dry-run reads upstream lists and the local
   *  DB only, so it is allowed in any mode. */
  dryRun?: boolean;
  /** Explicit operator trigger (dashboard/manual run): bypasses the
   *  BUILTIN_MODEL_DISCOVERY=auto gate. The scheduled pass never sets
   *  this — the gate guards unattended registration, and an explicit
   *  trigger is oversight by definition. */
  explicit?: boolean;
}

function usableKeys(db: Db, platform: string): KeyRow[] {
  return db.prepare(`
    SELECT id, platform, encrypted_key, iv, auth_tag, proxy_encrypted, proxy_iv, proxy_auth_tag
      FROM api_keys
     WHERE platform = ? AND enabled = 1 AND status != 'invalid'
     ORDER BY CASE status WHEN 'healthy' THEN 0 ELSE 1 END, id
  `).all(platform) as KeyRow[];
}

/**
 * One automatic discovery pass over every eligible platform that has a usable
 * key (or just `only`, when given). ADD-ONLY, like the custom-model sync: a
 * model that vanishes upstream is left for the health and retirement paths.
 * Cloudflare fresh candidates are liveness-probed before registration (the
 * search endpoint lists every Workers AI model, not what the account can
 * call); a probe failure skips the model, never the pass.
 */
export async function runBuiltinModelDiscovery(
  db: Db,
  only?: string,
  options: BuiltinDiscoveryRunOptions = {},
): Promise<BuiltinDiscoveryResult> {
  const dryRun = options.dryRun ?? false;
  const result: BuiltinDiscoveryResult = {
    platforms: 0, added: 0, skipped: 0, tombstoned: 0, nonChatSkipped: 0, paidSkipped: 0,
    routerSkipped: 0, probeSkipped: 0, failures: [], dryRun,
    ...(dryRun ? { preview: [] as BuiltinDiscoveryPreview[] } : {}),
  };
  // The auto gate guards the unattended scheduled pass. A dry-run only reads,
  // and an explicit trigger is operator oversight — neither needs it.
  if (builtinDiscoveryMode() !== 'auto' && !dryRun && !options.explicit) return result;

  const platforms = only ? [only] : [...BUILTIN_DISCOVERY_PLATFORMS, ...BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS];
  for (const platform of platforms) {
    const eligibility = builtinDiscoveryEligibility(db, platform);
    if (!eligibility.eligible) continue;
    const keys = usableKeys(db, platform);
    if (keys.length === 0) continue;
    result.platforms += 1;
    try {
      const discovered = eligibility.strategy === 'cloudflare'
        ? await discoverCloudflareModels(keys[0]!)
        : await discoverBuiltinModels(eligibility.provider!, keys[0]!);
      // Re-check after the network round-trip: a catalog sync may have landed
      // in between, and the catalog always wins.
      if (!isBuiltinDiscoveryEligible(db, platform)) continue;
      const { accepted, nonChat, paid, router } = autoRegistrable(discovered, platform);
      result.nonChatSkipped += nonChat;
      result.paidSkipped += paid;
      result.routerSkipped += router;
      const registeredIds = registeredModelIds(db, platform);
      const existing = accepted.filter(m => registeredIds.has(m.id)).map(m => m.id);
      const tombstoned = accepted
        .filter(m => !registeredIds.has(m.id) && isCatalogModelTombstoned(db, 'chat', platform, m.id))
        .map(m => m.id);
      const fresh = accepted.filter(m => !registeredIds.has(m.id) && !tombstoned.includes(m.id));
      if (dryRun) {
        result.preview!.push({
          platform,
          wouldAdd: fresh.map(m => m.id),
          existing,
          tombstoned,
          nonChatSkipped: nonChat,
          paidSkipped: paid,
          routerSkipped: router,
          probePending: eligibility.strategy === 'cloudflare' ? fresh.length : 0,
        });
        result.added += fresh.length;
        result.skipped += existing.length;
        result.tombstoned += tombstoned.length;
        continue;
      }
      let entries: DiscoveredEntry[] = fresh.map(m => ({ modelId: m.id, contextWindow: m.contextWindow, vision: m.vision }));
      if (eligibility.strategy === 'cloudflare') {
        const apiKey = decrypt(keys[0]!.encrypted_key, keys[0]!.iv, keys[0]!.auth_tag);
        const live: DiscoveredEntry[] = [];
        for (const entry of entries) {
          try {
            await probeCloudflareModel(apiKey, entry.modelId);
            live.push(entry);
          } catch (err: any) {
            result.probeSkipped += 1;
            console.warn(`[builtin-model-discovery] ${platform}: probe failed for ${entry.modelId}: ${err?.message ?? err}`);
          }
        }
        entries = live;
      }
      const registered = registerDiscoveredModels(db, platform, entries, { explicit: false });
      result.added += registered.created.length;
      result.skipped += registered.existing.length + existing.length;
      result.tombstoned += registered.tombstoned.length + tombstoned.length;
      if (registered.created.length > 0) {
        console.log(`[builtin-model-discovery] ${platform}: registered ${registered.created.length} discovered model(s)`);
      }
    } catch (err: any) {
      const message = err?.message ?? String(err);
      result.failures.push({ platform, error: message });
      console.error(`[builtin-model-discovery] ${platform}: ${message}`);
    }
  }
  return result;
}

// Event-driven passes (key saved, key checked healthy) for one platform. At
// most one in flight per platform, and a platform that already has models is
// left to the scheduled pass, so the 5-minute health cycle never turns into a
// 5-minute /models poll.
const inFlight = new Map<string, Promise<BuiltinDiscoveryResult>>();
const lastEventRunMs = new Map<string, number>();
const EVENT_MIN_GAP_MS = 60 * 60 * 1000;

export function triggerBuiltinModelDiscovery(
  db: Db,
  platform: string,
  reason: 'key_added' | 'healthy',
): Promise<BuiltinDiscoveryResult> | null {
  if (builtinDiscoveryMode() !== 'auto') return null;
  if (!isBuiltinDiscoveryEligible(db, platform)) return null;
  const pending = inFlight.get(platform);
  if (pending) return pending;
  if (reason === 'healthy') {
    const hasModels = db.prepare('SELECT 1 FROM models WHERE platform = ? LIMIT 1').get(platform);
    if (hasModels) return null;
    const last = lastEventRunMs.get(platform) ?? 0;
    if (Date.now() - last < EVENT_MIN_GAP_MS) return null;
  }
  lastEventRunMs.set(platform, Date.now());
  const run = runBuiltinModelDiscovery(db, platform)
    .catch((err: unknown): BuiltinDiscoveryResult => {
      console.error(`[builtin-model-discovery] ${platform}: ${(err as Error)?.message ?? err}`);
      return { platforms: 0, added: 0, skipped: 0, tombstoned: 0, nonChatSkipped: 0, paidSkipped: 0, routerSkipped: 0, probeSkipped: 0, failures: [] };
    })
    .finally(() => inFlight.delete(platform));
  inFlight.set(platform, run);
  return run;
}

/** Test hook: forget event throttling between cases. */
export function resetBuiltinDiscoveryThrottle(): void {
  inFlight.clear();
  lastEventRunMs.clear();
}

/** Run the pass on the custom-model sync cadence (CUSTOM_MODEL_SYNC_INTERVAL_MS,
 *  daily by default; 0 disables both). */
export function startBuiltinModelDiscovery(db: Db, scheduler: Scheduler): (() => void) | null {
  const intervalMs = customModelSyncIntervalMs();
  if (intervalMs <= 0 || builtinDiscoveryMode() !== 'auto') return null;
  return scheduler.every(intervalMs, () => { void runBuiltinModelDiscovery(db); }, { name: 'builtin-model-discovery' });
}

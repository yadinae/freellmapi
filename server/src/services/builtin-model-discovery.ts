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
import { CloudflareNeuronCapError } from './cloudflare-neurons.js';
import { isAbortLikeError } from '../lib/error-classify.js';
import { clearCatalogModelTombstone, isCatalogModelTombstoned } from './model-state.js';
import { customModelSeed } from './custom-model-seed.js';
import { familySeedFromCatalog, loadCatalogRatings, reseedMedianDiscoveredRows } from './model-family-seed.js';
import { minContextWindowFloor } from '../lib/min-context-window.js';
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
 *  custom-model sync cadence; 'off' disables registration — a dry-run
 *  preview still fetches the live lists in off mode (it only previews), and
 *  an explicit operator trigger still registers, because both are operator
 *  oversight, not unattended registration (Phase 6 review P2-4). Manual is
 *  the default because these providers bill funded accounts (SiliconFlow,
 *  LongCat) and label paid models inconsistently, so an automatic pass could
 *  route traffic to models that cost money. */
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
 *  proxy (#590), exactly as the health check reaches it. Quota observations
 *  from the fetch are attributed to the key; a dry-run passes
 *  `recordQuotaObservations: false` so the preview cannot steer routing
 *  (Phase 6 review P1-3). */
export async function discoverBuiltinModels(
  provider: OpenAICompatProvider,
  key: KeyRow,
  apiKeyOverride?: string,
  options: { recordQuotaObservations?: boolean } = {},
): Promise<DiscoveredModel[]> {
  const apiKey = apiKeyOverride?.trim() || decrypt(key.encrypted_key, key.iv, key.auth_tag);
  return withKeyProxy(decryptProxyUrl(key), () => discoverProviderModels(
    provider, apiKey, provider.modelsUrl.replace(/\/models\/?$/, ''),
    { quotaContext: { platform: provider.platform, keyId: key.id }, recordQuotaObservations: options.recordQuotaObservations },
  ));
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
  const url = `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(accountId)}/ai/models/search`;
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
  // An error payload still parses as JSON: check `success` before trusting
  // `result` (Phase 6 review P2-7).
  const envelope = payload as { success?: unknown; result?: unknown; result_info?: { total_pages?: unknown } } | null;
  if (envelope?.success === false) {
    throw new ModelDiscoveryError(502, 'Cloudflare model search reported failure.');
  }
  const result = envelope?.result;
  if (!Array.isArray(result)) {
    throw new ModelDiscoveryError(502, 'Cloudflare model search did not return a model list in a format this gateway understands.');
  }
  // Single-page read: the search endpoint returns the whole list today. If it
  // ever pages, say so loudly instead of silently truncating the supplement.
  const totalPages = envelope?.result_info?.total_pages;
  if (typeof totalPages === 'number' && totalPages > 1) {
    console.warn(`[builtin-model-discovery] Cloudflare model search reports ${totalPages} pages; only the first page was read, the list may be truncated.`);
  }
  // `task` may be an object (`{ name }`) or a bare string, and its case is
  // not contractual — normalize both (Phase 6 review P2-7).
  const names = result
    .filter((entry): entry is { name: string } => {
      const record = entry as { name?: unknown; task?: unknown } | null;
      if (typeof record?.name !== 'string') return false;
      const task = record.task;
      const taskName = typeof task === 'string' ? task : (task as { name?: unknown } | null)?.name;
      return typeof taskName === 'string' && taskName.toLowerCase() === 'text generation';
    })
    .map(entry => entry.name);
  return parseModelCatalog(names);
}

/**
 * Liveness probe for one Cloudflare candidate (Phase 6): the search endpoint
 * lists every Workers AI model, not what this account can call, so a fresh
 * candidate is only registered after one minimal chat round-trip answers.
 * Success is "answered with text, or hit the output cap" — content is what
 * proves the model serves chat: an empty reply with a non-`length` finish
 * reason (empty completion, content filter) fails the probe (Phase 6 review
 * P2-5), while `length` means it produced output up to the cap. The probe
 * never writes a `requests` row (the provider call alone does not log); its
 * neuron usage is metered like any other call and attributed to the key.
 */
async function probeCloudflareModel(apiKey: string, modelId: string, keyId?: number): Promise<void> {
  const provider = new CloudflareProvider();
  const res = await provider.chatCompletion(
    apiKey,
    [{ role: 'user', content: 'ping' }],
    modelId,
    { max_tokens: 64, timeoutMs: 30_000 },
    keyId !== undefined ? { platform: 'cloudflare', keyId } : undefined,
  );
  if (!res.choices || res.choices.length === 0) throw new Error('no choices returned');
  const first = res.choices[0]!;
  const content = (first.message as { content?: unknown } | undefined)?.content;
  if ((typeof content !== 'string' || content.trim().length === 0) && first.finish_reason !== 'length') {
    throw new Error('probe returned no text');
  }
}

/** Max Cloudflare liveness probes per pass, and the overall probe budget
 *  (Phase 6 review P1-5). Each probe is a real billed call with a 30s
 *  timeout, and the search endpoint can list hundreds of models — an
 *  unbounded sequential loop stalls the pass for hours and, near the neuron
 *  cap, benches the account until midnight UTC. Candidates past the cap or
 *  the budget stay unregistered this pass and are retried by the next one. */
export const CLOUDFLARE_PROBE_MAX_PER_PASS = 20;
export const CLOUDFLARE_PROBE_BUDGET_MS = 120_000;

/** Probe failures that mean "stop probing": the key is rejected (401), the
 *  account is rate-limited (429), or the daily neuron cap is spent — every
 *  further probe would fail the same way and burn the pass budget. A 403 is
 *  deliberately NOT an abort: Workers AI answers 403 per MODEL when the
 *  model is not on the account's plan ("not available on the Workers Free
 *  plan"), so aborting on it skips every model listed after a plan-gated
 *  one (live 2026-12-17: deepseek-v4.1-flash-1017's 403 aborted the loop
 *  and left 5 servable candidates unprobed). A key-wide 403 is bounded
 *  instead by the 20-probe cap, and each such probe fails fast. */
function isProbeAbortError(err: unknown): boolean {
  if (err instanceof CloudflareNeuronCapError) return true;
  const status = (err as { status?: unknown } | null)?.status;
  return status === 401 || status === 429;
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
    // Same-family catalog rating beats the median seed (model-family-seed.ts);
    // speed stays median — serving speed is per-platform, not per-family.
    const catalogRatings = loadCatalogRatings(db);
    // Rows registered before their family was catalog-rated (or before
    // inheritance existed) still carry the median seed; re-seed them now
    // that a discovery pass is running anyway. Hand-tuned rows don't match
    // the median shape and are untouched.
    reseedMedianDiscoveredRows(db, catalogRatings);
    const exists = db.prepare("SELECT 1 FROM models WHERE platform = ? AND model_id = ? AND endpoint_scope = ''");
    const insert = db.prepare(`
      INSERT INTO models
        (platform, model_id, display_name, intelligence_rank, speed_rank, size_label,
         rpm_limit, rpd_limit, tpm_limit, tpd_limit, monthly_token_budget, context_window, enabled, key_id,
         supports_tools, supports_vision, source, endpoint_scope, last_seen_at)
      VALUES (@platform, @modelId, @modelId, @intelligenceRank, @speedRank, @sizeLabel,
         NULL, NULL, NULL, NULL, '', @contextWindow, 1, NULL,
         1, @vision, @source, '', datetime('now'))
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
      const family = familySeedFromCatalog(catalogRatings, entry.modelId);
      insert.run({
        platform,
        modelId: entry.modelId,
        intelligenceRank: family?.intelligenceRank ?? seed.intelligenceRank,
        speedRank: seed.speedRank,
        sizeLabel: family?.sizeLabel ?? seed.sizeLabel,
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
  /** Fresh candidates whose advertised window is below the configured pool
   *  floor (Phase 8) — a dry-run reports them, a real pass never registers
   *  them. Unknown windows never land here. */
  floorSkipped: number;
  /** Discovered rows a real pass would delete as stale (unseen upstream for
   *  14 days) — dry-run only, nothing is deleted by the preview. */
  wouldPrune: string[];
}

export interface BuiltinDiscoveryResult {
  platforms: number;
  /** Rows registered by this pass. In a dry-run, the number that WOULD be
   *  added (see preview[].wouldAdd) — a preview writes nothing. */
  added: number;
  skipped: number;
  tombstoned: number;
  nonChatSkipped: number;
  paidSkipped: number;
  routerSkipped: number;
  /** Cloudflare candidates whose liveness probe failed (real runs only),
   *  including candidates left unprobed when the probe cap, budget or an
   *  abort cut the loop short — they stay unregistered this pass. */
  probeSkipped: number;
  /** Fresh candidates kept out by the min-context-window pool floor
   *  (Phase 8): known window below the floor. Unknown windows never count
   *  here, and existing rows are never filtered — only new imports are. */
  floorSkipped: number;
  /** Discovered rows deleted as stale (unseen upstream for 14 days). */
  prunedStale: number;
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
   *  trigger is oversight by definition. It also bypasses the Phase 8
   *  min-context pool floor (P2-4 rule: the floor constrains automatic
   *  paths only; an explicit operator action names the model, so the
   *  floor must not second-guess it — same as the explicit pick in
   *  POST /api/keys/.../discovered-models). */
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

/** Days a discovered row may go unseen upstream before the next successful
 *  discovery pass deletes it (Phase 6 review P1-4). The catalog-sync
 *  retirement exemption makes supplement rows immortal without this: Kilo's
 *  directory churns hard (55 of OpenLLM's 74 kilo rows were gone from the
 *  live list after ~3.5 weeks), so an unseen row is dead weight in the
 *  chain, not a keepsake. A row is only pruned after a SUCCESSFUL fetch for
 *  its platform — a failed fetch never deletes — and only when its
 *  last_seen_at is older than this; rows that predate last_seen_at tracking
 *  (NULL) are never pruned. A pruned row is deleted outright (no tombstone),
 *  so it re-registers fresh if the upstream lists it again. */
export const DISCOVERED_STALE_AFTER_DAYS = 14;

function staleCutoffSqlite(): string {
  return new Date(Date.now() - DISCOVERED_STALE_AFTER_DAYS * 24 * 60 * 60 * 1000)
    .toISOString().replace('T', ' ').slice(0, 19);
}

/** Discovered rows on `platform` the upstream has not listed for
 *  DISCOVERED_STALE_AFTER_DAYS, excluding `exclude` (the ids this pass just
 *  fetched — the real pass touches those first, the dry-run preview has not). */
function staleDiscoveredModelIds(db: Db, platform: string, exclude: Set<string>): string[] {
  const rows = db.prepare(`
    SELECT model_id FROM models
     WHERE platform = ? AND source = ?
       AND last_seen_at IS NOT NULL
       AND last_seen_at < ?
  `).all(platform, DISCOVERED_MODEL_SOURCE, staleCutoffSqlite()) as { model_id: string }[];
  return rows.map(r => r.model_id).filter(id => !exclude.has(id));
}

/** Mark the ids this pass just fetched as seen now, so the prune below only
 *  ever removes rows the upstream genuinely stopped listing. */
function touchSeenDiscoveredModels(db: Db, platform: string, ids: string[]): void {
  if (ids.length === 0) return;
  const placeholders = ids.map(() => '?').join(',');
  db.prepare(`UPDATE models SET last_seen_at = datetime('now')
               WHERE platform = ? AND source = ? AND model_id IN (${placeholders})`)
    .run(platform, DISCOVERED_MODEL_SOURCE, ...ids);
}

/** Delete stale discovered rows (and their chain entries) for `platform`.
 *  Mirrors the catalog prune's deleteFb + deleteModel pair. */
function pruneStaleDiscoveredModels(db: Db, platform: string): string[] {
  const stale = staleDiscoveredModelIds(db, platform, new Set());
  if (stale.length === 0) return [];
  const ids = db.prepare(`
    SELECT id, model_id FROM models WHERE platform = ? AND source = ? AND model_id IN (${stale.map(() => '?').join(',')})
  `).all(platform, DISCOVERED_MODEL_SOURCE, ...stale) as { id: number; model_id: string }[];
  const deleteFb = db.prepare('DELETE FROM fallback_config WHERE model_db_id = ?');
  const deleteModel = db.prepare('DELETE FROM models WHERE id = ?');
  for (const row of ids) {
    deleteFb.run(row.id);
    deleteModel.run(row.id);
  }
  return ids.map(r => r.model_id);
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
    routerSkipped: 0, probeSkipped: 0, floorSkipped: 0, prunedStale: 0, failures: [], dryRun,
    ...(dryRun ? { preview: [] as BuiltinDiscoveryPreview[] } : {}),
  };
  // The auto gate guards the unattended scheduled pass. A dry-run only reads,
  // and an explicit trigger is operator oversight — neither needs it.
  // 'off' disables registration, not preview fetches (P2-4): a dry-run in
  // off mode still fetches the live lists, it just cannot register anything.
  if (builtinDiscoveryMode() !== 'auto' && !dryRun && !options.explicit) return result;

  const platforms = only ? [only] : [...BUILTIN_DISCOVERY_PLATFORMS, ...BUILTIN_DISCOVERY_SUPPLEMENT_PLATFORMS];
  for (const platform of platforms) {
    const eligibility = builtinDiscoveryEligibility(db, platform);
    if (!eligibility.eligible) continue;
    const keys = usableKeys(db, platform);
    if (keys.length === 0) continue;
    result.platforms += 1;
    try {
      // A dry-run preview fetches the live list but records no quota
      // observations from it (P1-3): the preview must not steer routing.
      const discovered = eligibility.strategy === 'cloudflare'
        ? await discoverCloudflareModels(keys[0]!)
        : await discoverBuiltinModels(eligibility.provider!, keys[0]!, undefined, {
          recordQuotaObservations: dryRun ? false : undefined,
        });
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
      // Phase 8: the pool floor applies at import time, so the preview and
      // the router agree about what exists — a fresh candidate whose
      // ADVERTISED window is below the floor never enters the pool. Unknown
      // windows (undefined) always pass, and existing rows are never touched:
      // only new imports are filtered, never anything already registered.
      // Rule (P2-4): the floor constrains AUTOMATIC paths only. The only
      // explicit trigger is a dashboard real run (options.explicit — the
      // route passes explicit: !dryRun), which bypasses it, matching
      // the explicit pick in POST /api/keys/.../discovered-models, which
      // registers named models via registerDiscoveredModels({ explicit: true })
      // with no floor check at all: the operator named the model, so the
      // floor must not second-guess them. Event-driven passes
      // (triggerBuiltinModelDiscovery: key-added/healthy) and the scheduled
      // pass pass no options, so explicit is undefined there and the floor
      // binds — an operator-caused event is not an explicit operator action.
      // A dry-run preview is never explicit (explicit: !dryRun), so it still
      // reports what the floor would keep out.
      const floor = options.explicit ? null : minContextWindowFloor();
      const floorFilteredIds = new Set(
        floor == null
          ? []
          : fresh.filter(m => m.contextWindow !== undefined && m.contextWindow < floor).map(m => m.id),
      );
      const registrable = fresh.filter(m => !floorFilteredIds.has(m.id));
      result.floorSkipped += floorFilteredIds.size;
      const fetchedIds = new Set(discovered.map(m => m.id));
      if (dryRun) {
        result.preview!.push({
          platform,
          wouldAdd: registrable.map(m => m.id),
          existing,
          tombstoned,
          nonChatSkipped: nonChat,
          paidSkipped: paid,
          routerSkipped: router,
          probePending: eligibility.strategy === 'cloudflare' ? registrable.length : 0,
          floorSkipped: floorFilteredIds.size,
          wouldPrune: staleDiscoveredModelIds(db, platform, fetchedIds),
        });
        result.added += registrable.length;
        result.skipped += existing.length;
        result.tombstoned += tombstoned.length;
        continue;
      }
      // Real run only: mark what the upstream still lists, then drop
      // supplement rows it has not listed for 14 days (P1-4). The fetch
      // succeeded, so an absence is evidence, not a network error.
      touchSeenDiscoveredModels(db, platform, [...fetchedIds]);
      const pruned = pruneStaleDiscoveredModels(db, platform);
      result.prunedStale += pruned.length;
      if (pruned.length > 0) {
        console.log(`[builtin-model-discovery] ${platform}: pruned ${pruned.length} stale discovered model(s): ${pruned.join(', ')}`);
      }
      let entries: DiscoveredEntry[] = registrable.map(m => ({ modelId: m.id, contextWindow: m.contextWindow, vision: m.vision }));
      if (eligibility.strategy === 'cloudflare') {
        const apiKey = decrypt(keys[0]!.encrypted_key, keys[0]!.iv, keys[0]!.auth_tag);
        const keyId = keys[0]!.id;
        const live: DiscoveredEntry[] = [];
        let probeFailures = 0;
        let abortReason: string | null = null;
        const probeDeadline = Date.now() + CLOUDFLARE_PROBE_BUDGET_MS;
        const toProbe = entries.slice(0, CLOUDFLARE_PROBE_MAX_PER_PASS);
        for (const entry of toProbe) {
          if (abortReason === null && Date.now() >= probeDeadline) {
            abortReason = 'probe budget exhausted';
          }
          if (abortReason !== null) break;
          try {
            await probeCloudflareModel(apiKey, entry.modelId, keyId);
            live.push(entry);
          } catch (err: any) {
            probeFailures += 1;
            console.warn(`[builtin-model-discovery] ${platform}: probe failed for ${entry.modelId}: ${err?.message ?? err}`);
            if (isProbeAbortError(err)) {
              // The key cannot call, is rate-limited, or the neuron cap is
              // spent: every further probe would fail the same way (P1-5).
              abortReason = `probe aborted (${err?.message ?? err})`;
            }
          }
        }
        // Candidates past the cap, the budget, or an abort were never probed:
        // they stay unregistered this pass and the next pass retries them.
        const unprobed = entries.length - live.length - probeFailures;
        result.probeSkipped += probeFailures + Math.max(0, unprobed);
        if (unprobed > 0) {
          console.warn(`[builtin-model-discovery] ${platform}: ${unprobed} candidate(s) left unprobed (${abortReason ?? `probe cap ${CLOUDFLARE_PROBE_MAX_PER_PASS} reached`})`);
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
      return { platforms: 0, added: 0, skipped: 0, tombstoned: 0, nonChatSkipped: 0, paidSkipped: 0, routerSkipped: 0, probeSkipped: 0, floorSkipped: 0, prunedStale: 0, failures: [] };
    })
    .finally(() => inFlight.delete(platform));
  inFlight.set(platform, run);
  return run;
}

/** One discovery pass, guarded against concurrent runs (Phase 6 review
 *  P2-3): two overlapping passes would double-fetch upstream lists and
 *  double-probe Cloudflare candidates. Returns null when a pass for the
 *  same scope is already in flight — the caller turns that into a 409.
 *  The scheduled pass uses this too, so a manual trigger never overlaps it. */
export function runBuiltinModelDiscoveryExclusive(
  db: Db,
  only?: string,
  options: BuiltinDiscoveryRunOptions = {},
): Promise<BuiltinDiscoveryResult> | null {
  const key = only ?? '*';
  if (inFlight.has(key)) return null;
  const run = runBuiltinModelDiscovery(db, only, options)
    .finally(() => inFlight.delete(key));
  inFlight.set(key, run);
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
  return scheduler.every(intervalMs, () => { void runBuiltinModelDiscoveryExclusive(db); }, { name: 'builtin-model-discovery' });
}

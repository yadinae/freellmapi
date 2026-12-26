/**
 * Express router handles model fallback configuration and token budget reporting.
 * It integrates named profiles dynamically into the fallback routing logic and aggregates
 * monthly token consumption and rate limits (RPM/RPD/TPM/TPD) across configured models.
 */
import { getModelEgress, presentModelEgress } from '../services/model-egress.js';
import { Router } from 'express';
import type { Request, Response } from 'express';
import { z } from 'zod';
import { getDb } from '../db/index.js';
import { getAllPenalties, getRoutingScores, getRoutingStrategy, setRoutingStrategy, setCustomWeights, getExploreEnabled, setExploreEnabled, getPeakHoursConfig, setPeakHoursConfig, getActiveRoutingWeights, getKeySelectionStrategy, setKeySelectionStrategy } from '../services/router.js';
import { BANDIT_PRESETS, intelligenceComposite, isValidTimezone, type RoutingStrategy } from '../services/scoring.js';
import { effectiveMonthlyBudget, monthlyBudgetScore, parseBudget } from '../lib/budget.js';
import { getModelGroups } from '../services/model-groups.js';
import { getPenaltyInspector, clearRouterPressure } from '../services/penalty-inspector.js';
import { getCooldownCeilingMs, setCooldownCeilingMs, MIN_COOLDOWN_CEILING_MS, MAX_COOLDOWN_CEILING_MS, dailyWindowSql, getMaxConcurrencyPerKey, listMaxConcurrencyPerKeyOverrides, setMaxConcurrencyPerKey, MAX_CONCURRENCY_PER_KEY_LIMIT } from '../services/ratelimit.js';
import { getActiveProfileId } from '../services/profile-models.js';
import { endpointScopeForBaseUrl, qualifiedModelMemberId } from '../lib/endpoint-scope.js';
import { overriddenFieldNames } from '../services/model-state.js';
import { parseModelScope, scopeAllows } from '../lib/model-scope.js';
import { getQuotaOutlook } from '../services/quota-outlook.js';
import { getDecisionRoutingStatus, setDecisionRoutingSettings } from '../services/routing-decision.js';
import { reasoningControlFor } from '../lib/reasoning-control.js';
import { minContextWindowFloor } from '../lib/min-context-window.js';
import { resolveEffectiveModelId } from '../lib/google-aliases.js';

export const fallbackRouter = Router();

// Dashboard-session authenticated by app.ts. Polling only reads saved quota
// observations and request history, never provider endpoints or key material.
fallbackRouter.get('/quota-forecast', (_req: Request, res: Response) => {
  res.json(getQuotaOutlook());
});

// ── Bandit routing strategy ─────────────────────────────────────────────────
// GET  /routing → active strategy, preset weights, and the per-model score
//                 breakdown (reliability / speed / intelligence + guardrails).
fallbackRouter.get('/routing', (_req: Request, res: Response) => {
  const { peakHours, ...rest } = getRoutingScores();
  res.json({
    ...rest,
    peakHoursAdjust: peakHours.enabled,
    peakStartHour: peakHours.startHour,
    peakEndHour: peakHours.endHour,
    peakTimezone: peakHours.timezone,
    cooldownCeilingMs: getCooldownCeilingMs(),
    maxConcurrencyPerKey: getMaxConcurrencyPerKey(),
    // #2401: which providers override that cap. Read from the same table the router
    // reads, so the UI and the routing decision agree.
    maxConcurrencyPerKeyOverrides: listMaxConcurrencyPerKeyOverrides(),
    // Decision routing (#1354): its settings, whether a decision model is
    // usable, and since-boot picks. Present whatever the active strategy is.
    decision: getDecisionRoutingStatus(),
  });
});

fallbackRouter.get('/penalty-inspector', (_req: Request, res: Response) => {
  res.json(getPenaltyInspector());
});

// DELETE /penalty-inspector → lift every cooldown, penalty and failure streak
// at once (#952). The per-key DELETE /api/keys/:id/cooldowns stays for the
// surgical case; this is the escape hatch for a pool that cannot route at all.
fallbackRouter.delete('/penalty-inspector', (_req: Request, res: Response) => {
  res.json(clearRouterPressure());
});

/**
 * Allowed shape of a provider id inside an override map. Platform ids are lowercase
 * slugs here, and the constraint is load-bearing rather than cosmetic: the setting key
 * for an override is built from the name, so an unchecked name could write any setting.
 */
const CONCURRENCY_OVERRIDE_PLATFORM = /^[a-z0-9][a-z0-9-]{0,39}$/;

const routingSchema = z.object({
  // Optional (#2400): a PUT changes only the fields it carries, so a body with
  // just `cooldownCeilingMs` must not need the strategy too.
  strategy: z.enum(['priority', 'balanced', 'smartest', 'fastest', 'reliable', 'custom', 'decision']).optional(),
  // Only meaningful with strategy 'custom': the user's weight vector. Any
  // non-negative vector is accepted; setCustomWeights renormalizes to sum 1.
  weights: z.object({
    reliability: z.number().nonnegative(),
    speed: z.number().nonnegative(),
    intelligence: z.number().nonnegative(),
  }).optional(),
  // Exploration toggle: give unmeasured models a guaranteed chance to be tried.
  exploreEnabled: z.boolean().optional(),
  // Peak-hours adjustment (#760), off by default. Hours are whole numbers in
  // 0-23 and are read in `peakTimezone`, never the server's local clock, so the
  // window means the same thing on a UTC container as on the operator's laptop.
  peakHoursAdjust: z.boolean().optional(),
  peakStartHour: z.number().int().min(0).max(23, { message: 'peakStartHour must be an integer between 0 and 23' }).optional(),
  peakEndHour: z.number().int().min(0).max(23, { message: 'peakEndHour must be an integer between 0 and 23' }).optional(),
  peakTimezone: z.string().refine(isValidTimezone, { message: 'peakTimezone must be a valid IANA timezone name' }).optional(),
  // How to pick between several keys of one platform (#919). Independent of
  // `strategy`, which ranks MODELS — the two are set from the same form, so
  // they round-trip through the same request.
  keySelectionStrategy: z.enum(['auto', 'least-remaining', 'round-robin']).optional(),
  // Ceiling on automatic rate-limit cooldowns (#952): 1 min .. 24 h in ms,
  // null = no cap (the escalation ladder keeps its 24h top step). 402/403
  // benches last a day either way (#2400).
  cooldownCeilingMs: z.number().int()
    .min(MIN_COOLDOWN_CEILING_MS, { message: `cooldownCeilingMs must be at least ${MIN_COOLDOWN_CEILING_MS} (1 minute)` })
    .max(MAX_COOLDOWN_CEILING_MS, { message: `cooldownCeilingMs must be at most ${MAX_COOLDOWN_CEILING_MS} (24 hours)` })
    .nullable().optional(),
  // Decision routing (#1354): which decision model picks the preset ('auto' or
  // a decision model id) and the top probability below which it routes as
  // Balanced. Saved whatever the strategy, so they can be set before switching.
  decisionModel: z.string().trim().min(1).max(200).optional(),
  decisionMinProbability: z.number().min(0).max(1).optional(),
  // #2401: max concurrent in-flight requests per key. When set (>0), requests
  // over the limit queue instead of failing with "rate limit" errors. 0 = unlimited.
  // The ceiling mirrors getKeyConcurrencyPerKey's own validation so an out-of-range
  // value is a 400 here rather than a throw further down.
  // null forgets the stored value, so the environment variables decide again.
  maxConcurrencyPerKey: z.number().int().min(0).max(MAX_CONCURRENCY_PER_KEY_LIMIT).nullable().optional(),
  // Per-provider overrides of that cap: `{ groq: 1, openrouter: 5 }`. Only the named
  // providers change; a null deletes that provider's override and a zero stores an
  // explicit opt-out of the global cap. Platform names are validated because the
  // setting key is built from them — an unvalidated name would write arbitrary settings.
  maxConcurrencyPerKeyOverrides: z.record(z.string().regex(CONCURRENCY_OVERRIDE_PLATFORM), z.number().int().min(0).max(MAX_CONCURRENCY_PER_KEY_LIMIT).nullable()).optional(),
});

// PUT /routing → switch strategy. Presets are just weight vectors over the three
// axes; 'priority' falls back to the legacy manual chain order; 'custom' uses
// the user's saved weights (optionally updated in the same request).
fallbackRouter.put('/routing', (req: Request, res: Response) => {
  const parsed = routingSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: { message: parsed.error.issues.map(e => e.message).join(', ') } });
    return;
  }
  // Persist the weights before flipping the strategy so the new mode reads the
  // intended vector immediately. setCustomWeights throws on an all-zero vector.
  if (parsed.data.weights) {
    try {
      setCustomWeights(parsed.data.weights);
    } catch (err: any) {
      res.status(400).json({ error: { message: err?.message ?? 'Invalid custom weights' } });
      return;
    }
  }
  if (parsed.data.strategy !== undefined) {
    setRoutingStrategy(parsed.data.strategy as RoutingStrategy);
  }
  if (parsed.data.exploreEnabled !== undefined) {
    setExploreEnabled(parsed.data.exploreEnabled);
  }
  if (parsed.data.keySelectionStrategy !== undefined) {
    setKeySelectionStrategy(parsed.data.keySelectionStrategy);
  }
  if (parsed.data.cooldownCeilingMs !== undefined) {
    setCooldownCeilingMs(parsed.data.cooldownCeilingMs);
  }
  if (parsed.data.maxConcurrencyPerKey !== undefined) {
    setMaxConcurrencyPerKey(parsed.data.maxConcurrencyPerKey);
  }
  if (parsed.data.maxConcurrencyPerKeyOverrides) {
    try {
      for (const [platform, cap] of Object.entries(parsed.data.maxConcurrencyPerKeyOverrides)) {
        setMaxConcurrencyPerKey(cap, platform);
      }
    } catch (err: any) {
      res.status(400).json({ error: { message: err?.message ?? 'Invalid per-provider concurrency cap' } });
      return;
    }
  }
  setDecisionRoutingSettings({ model: parsed.data.decisionModel, minProbability: parsed.data.decisionMinProbability });
  try {
    setPeakHoursConfig({
      enabled: parsed.data.peakHoursAdjust,
      startHour: parsed.data.peakStartHour,
      endHour: parsed.data.peakEndHour,
      timezone: parsed.data.peakTimezone,
    });
  } catch (err: any) {
    res.status(400).json({ error: { message: err?.message ?? 'Invalid peak-hours settings' } });
    return;
  }
  // `presets` is the raw preset table (unchanged); `weights` is what the router
  // will actually use right now, which differs from the preset while the
  // peak-hours adjustment is firing. Returning both keeps the echo honest
  // without breaking clients that read `presets` (#760).
  const active = getActiveRoutingWeights();
  const peak = getPeakHoursConfig();
  res.json({
    strategy: getRoutingStrategy(),
    exploreEnabled: getExploreEnabled(),
    keySelectionStrategy: getKeySelectionStrategy(),
    decision: getDecisionRoutingStatus(),
    presets: BANDIT_PRESETS,
    weights: active.weights,
    peakAdjusted: active.adjusted,
    peakHoursAdjust: peak.enabled,
    peakStartHour: peak.startHour,
    peakEndHour: peak.endHour,
    peakTimezone: peak.timezone,
    cooldownCeilingMs: getCooldownCeilingMs(),
    maxConcurrencyPerKey: getMaxConcurrencyPerKey(),
    maxConcurrencyPerKeyOverrides: listMaxConcurrencyPerKeyOverrides(),
  });
});

// The catalog columns every fallback row carries, whichever table supplies the
// priority/enabled pair. Kept in one place so the profile and the no-profile
// query can never drift apart.
const MODEL_COLUMNS = `
           m.platform, m.model_id, m.display_name, m.intelligence_rank,
           m.speed_rank, m.size_label, m.rpm_limit, m.rpd_limit,
           m.tpm_limit, m.tpd_limit, m.context_window,
           m.monthly_token_budget, m.supports_vision, m.supports_tools,
           m.key_id, m.endpoint_scope, m.source AS model_source, ak.label AS key_label,
           mo.overrides_json IS NOT NULL AS has_overrides,
           mo.overrides_json,
           ts.source AS tombstone_source, ts.reason AS tombstone_reason`;

const MODEL_JOINS = `
    LEFT JOIN api_keys ak ON ak.id = m.key_id
    LEFT JOIN model_overrides mo ON mo.platform = m.platform AND mo.model_id = m.model_id
    LEFT JOIN catalog_model_tombstones ts
      ON ts.kind = 'chat' AND ts.platform = m.platform AND ts.model_id = m.model_id`;

// The whole catalog seen THROUGH one chain (#1021). A chain is a set of opt-ins,
// not a copy of the catalog: a model the chain names keeps the priority and the
// on/off flag stored against it, and a model it does not name is still listed —
// switched OFF, ranked after everything the chain does name. That is what makes
// a hand-built ("start empty") chain usable at all: it renders as "the catalog,
// nothing turned on yet" instead of an empty page, and turning a row on is the
// PUT below, which writes the row into the chain. Nothing is persisted by GET.
const PROFILE_CHAIN_SQL = `
    SELECT m.id AS model_db_id, pm.priority AS chain_priority, pm.enabled AS chain_enabled,
           fc.priority AS catalog_priority,
${MODEL_COLUMNS}
    FROM models m
    LEFT JOIN profile_models pm ON pm.profile_id = ? AND pm.model_db_id = m.id
    LEFT JOIN fallback_config fc ON fc.model_db_id = m.id
${MODEL_JOINS}
    WHERE m.enabled = 1
`;

const GLOBAL_CHAIN_SQL = `
    SELECT fc.model_db_id, fc.priority, fc.enabled,
${MODEL_COLUMNS}
    FROM fallback_config fc
    JOIN models m ON m.id = fc.model_db_id
${MODEL_JOINS}
    WHERE m.enabled = 1
`;

// The pool floor (lib/min-context-window.ts) applies to the chain preview
// exactly as it applies to routing and /v1/models: a row whose KNOWN window
// is below the floor is dropped from the preview, because the router can
// never pick it — showing it would let the operator enable a dead row.
// Unknown windows (NULL) always pass, and with no floor configured the
// queries are byte-identical to before (no predicate, no extra parameter).
// The unnamed-rows-stay-listed semantics of PROFILE_CHAIN_SQL are untouched:
// a row the chain never named still appears (switched OFF, ranked after the
// named rows) as long as it passes the floor.
function chainSqlWithFloor(baseSql: string, floor: number | null): string {
  return floor == null
    ? baseSql
    : `${baseSql}    AND (m.context_window IS NULL OR m.context_window >= ?)\n`;
}

/** PROFILE_CHAIN_SQL with the floor applied; params are [profileId, floor?]. */
function profileChainQuery(profileId: number): { sql: string; params: number[] } {
  const floor = minContextWindowFloor();
  return {
    sql: chainSqlWithFloor(PROFILE_CHAIN_SQL, floor),
    params: floor == null ? [profileId] : [profileId, floor],
  };
}

/** GLOBAL_CHAIN_SQL with the floor applied; params are [floor?] (or none). */
function globalChainQuery(): { sql: string; params: number[] } {
  const floor = minContextWindowFloor();
  return {
    sql: `${chainSqlWithFloor(GLOBAL_CHAIN_SQL, floor)}    ORDER BY fc.priority ASC\n`,
    params: floor == null ? [] : [floor],
  };
}

// Count usable keys per platform — enabled AND healthy/unknown status. Unified
// with /token-usage and the routing scorer (#456) so budget pooling is computed
// from the same key set everywhere (a disabled or invalid key adds no capacity).
// Custom endpoints pool keys per base_url, not across all custom providers.
function loadKeyCountMaps(db: ReturnType<typeof getDb>): {
  keyCountMap: Map<string, number>;
  customScopeKeyCount: Map<string, number>;
} {
  const keyCounts = db.prepare(`
    SELECT platform, COUNT(*) as count
    FROM api_keys WHERE enabled = 1 AND status IN ('healthy', 'unknown')
    GROUP BY platform
  `).all() as { platform: string; count: number }[];
  const keyCountMap = new Map(keyCounts.map(k => [k.platform, k.count]));

  const customScopeKeyCount = new Map<string, number>();
  for (const row of db.prepare(`
    SELECT base_url, COUNT(*) as count
    FROM api_keys
    WHERE platform = 'custom' AND enabled = 1 AND status IN ('healthy', 'unknown') AND base_url IS NOT NULL
    GROUP BY base_url
  `).all() as { base_url: string; count: number }[]) {
    const scope = endpointScopeForBaseUrl(row.base_url);
    if (scope) customScopeKeyCount.set(scope, (customScopeKeyCount.get(scope) ?? 0) + row.count);
  }
  return { keyCountMap, customScopeKeyCount };
}

function rowKeyCountFor(
  r: { platform: string; endpoint_scope?: string | null },
  maps: { keyCountMap: Map<string, number>; customScopeKeyCount: Map<string, number> },
): number {
  return r.platform === 'custom' && r.endpoint_scope
    ? (maps.customScopeKeyCount.get(r.endpoint_scope) ?? 0)
    : (maps.keyCountMap.get(r.platform) ?? 0);
}

/**
 * Order a chain-scoped catalog read and give every row a priority.
 *
 * Rows the chain names come first, in their stored order and keeping their
 * stored numbers. Rows it does not name follow in catalog order, numbered after
 * the last stored one, so the list stays monotonic and stable between reads
 * without writing anything back.
 */
function orderProfileRows(rows: any[]): any[] {
  const inChain = rows.filter(r => r.chain_priority != null);
  const rest = rows.filter(r => r.chain_priority == null);
  inChain.sort((a, b) => a.chain_priority - b.chain_priority || a.model_db_id - b.model_db_id);
  rest.sort((a, b) =>
    (a.catalog_priority ?? Number.MAX_SAFE_INTEGER) - (b.catalog_priority ?? Number.MAX_SAFE_INTEGER)
    || a.model_db_id - b.model_db_id);

  const maxStored = inChain.length ? inChain[inChain.length - 1].chain_priority : 0;
  return [
    ...inChain.map(r => ({ ...r, priority: r.chain_priority, enabled: r.chain_enabled })),
    ...rest.map((r, i) => ({ ...r, priority: maxStored + 1 + i, enabled: 0 })),
  ];
}

/**
 * Strict ?profile= parsing, shared by the read, the PUT and the sort: only
 * an all-digit id is accepted — parseInt would silently read "7abc" as 7
 * and act on profile 7. Returns the pinned id, null when the parameter is
 * absent, or an error string when it is present but malformed or unknown.
 */
function resolvePinnedProfile(
  db: ReturnType<typeof getDb>,
  raw: unknown,
): { profileId: number } | { error: string } | null {
  if (raw === undefined) return null;
  const text = String(raw);
  if (!/^\d+$/.test(text)) return { error: `no such profile: ${text}` };
  const id = Number.parseInt(text, 10);
  if (id <= 0 || !db.prepare('SELECT 1 FROM profiles WHERE id = ?').get(id)) {
    return { error: `no such profile: ${text}` };
  }
  return { profileId: id };
}

// Get fallback chain (with dynamic penalties)
fallbackRouter.get('/', (req: Request, res: Response) => {
  const db = getDb();
  // #1047: an explicit ?profile= pins the read to that chain, so a client
  // caching per-chain can never have "the active chain, whichever that is right
  // now" written into a specific chain's cache entry. During an activation the
  // active id changes between the client's two fetches; that race is how chain
  // B's rows ended up rendered (and nearly saved) under chain A's name.
  let activeProfileId = getActiveProfileId(db);
  const pinned = resolvePinnedProfile(db, req.query.profile);
  if (pinned && 'error' in pinned) {
    res.status(404).json({ error: { message: pinned.error } });
    return;
  }
  if (pinned) activeProfileId = pinned.profileId;
  // `fallback_config` is the chain only for an install that has no profiles at
  // all. Once one is active it is authoritative even when it is empty — falling
  // through to the global table there is what made two different empty chains
  // show (and save) the same configuration (#1021).
  const profileQuery = activeProfileId != null ? profileChainQuery(activeProfileId) : null;
  const globalQuery = activeProfileId == null ? globalChainQuery() : null;
  const rows = profileQuery != null
    ? orderProfileRows(db.prepare(profileQuery.sql).all(...profileQuery.params) as any[])
    : db.prepare(globalQuery!.sql).all(...globalQuery!.params) as any[];

  const { keyCountMap, customScopeKeyCount } = loadKeyCountMaps(db);

  // Get current dynamic penalties
  const penalties = getAllPenalties();
  const penaltyMap = new Map(penalties.map(p => [p.modelDbId, p]));

  // Logical-model grouping per row, so the dashboard can collapse the same
  // model served by several providers into one expandable group. Always sent
  // (cheap); the client renders grouped only when its unify toggle is on.
  const groupByDbId = new Map<number, { groupKey: string; canonicalId: string; groupLabel: string }>();
  for (const g of getModelGroups()) {
    for (const m of g.members) {
      groupByDbId.set(m.model_db_id, { groupKey: g.groupKey, canonicalId: g.canonicalId, groupLabel: g.groupLabel });
    }
  }

  res.json(rows.map(r => {
    const penalty = penaltyMap.get(r.model_db_id);
    const group = groupByDbId.get(r.model_db_id);
    const rowKeyCount = rowKeyCountFor(r, { keyCountMap, customScopeKeyCount });
    return {
      modelDbId: r.model_db_id,
      groupKey: group?.groupKey,
      canonicalId: group?.canonicalId,
      groupLabel: group?.groupLabel,
      priority: r.priority,
      effectivePriority: r.priority + (penalty?.penalty ?? 0),
      penalty: penalty?.penalty ?? 0,
      rateLimitHits: penalty?.count ?? 0,
      enabled: r.enabled === 1,
      platform: r.platform,
      modelId: r.model_id,
      effectiveModelId: resolveEffectiveModelId(r.platform, r.model_id),
      displayName: r.display_name,
      intelligenceRank: r.intelligence_rank,
      speedRank: r.speed_rank,
      sizeLabel: r.size_label,
      rpmLimit: r.rpm_limit,
      rpdLimit: r.rpd_limit,
      tpmLimit: r.tpm_limit,
      tpdLimit: r.tpd_limit,
      // Max context length (tokens), used by the dashboard catalog filter. Null
      // for models whose context window the catalog doesn't record.
      contextWindow: r.context_window,
      monthlyTokenBudget: r.monthly_token_budget,
      // Parsed once here (single source of truth) so the dashboard never re-implements
      // budget-label parsing; 0 for rate-limited/placeholder labels. See lib/budget.ts.
      // Scaled by healthy/enabled key count for multi-account pooled capacity.
      monthlyTokenBudgetTokens: effectiveMonthlyBudget(r) * Math.max(1, rowKeyCount),
      // True when the figure comes from tpd_limit × 30 rather than the label
      // (#2030), so the dashboard prints the number instead of the label text.
      monthlyTokenBudgetDerived: parseBudget(r.monthly_token_budget ?? '') === 0 && effectiveMonthlyBudget(r) > 0,
      supportsVision: r.supports_vision === 1,
      supportsTools: r.supports_tools === 1,
      // Reasoning knobs this exact model is known to honor (#2028); absent when
      // none are, so the Playground sends no reasoning fields for it.
      reasoning: reasoningControlFor(r.platform, r.model_id),
      // 'discovered' (#1348): fetched from a built-in provider's /models because
      // the catalog carries none for it. Routes like a catalog row.
      source: r.platform === 'custom' || r.key_id != null
        ? 'custom'
        : r.model_source === 'discovered' ? 'discovered' : 'catalog',
      keyId: r.key_id ?? null,
      keyLabel: r.key_label ?? null,
      // Which relay endpoint a custom row belongs to, and the id that names it
      // unambiguously (#651). Null for catalog models only — every custom row
      // bound to an endpoint carries both, including a lone one. Deciding when
      // they are worth showing is the client's job (see memberProviderLabel /
      // providerPinId / memberEndpointTitle): it reveals them only where two
      // endpoints actually serve the same model id.
      endpointScope: r.endpoint_scope || null,
      qualifiedModelId: qualifiedModelMemberId(r.platform, r.model_id, r.endpoint_scope),
      hasOverrides: Boolean(r.has_overrides),
      // Which fields the local override actually replaces, so the model page
      // can mark the individual inputs it edits (#551).
      overrideFields: overriddenFieldNames(r.overrides_json),
      // Why the switch is off: a model auto-disabled because the provider
      // retired it upstream (410 / end of life, #634) is a different state from
      // one the user turned off, and the dashboard says so. The reason is the
      // provider's own (redacted) wording.
      retiredUpstream: r.tombstone_source === 'upstream_eol',
      retiredReason: r.tombstone_source === 'upstream_eol' ? (r.tombstone_reason ?? null) : null,
      keyCount: rowKeyCount,
      // This model's own network route (#1947), password masked; null = inherit.
      egress: presentModelEgress(getModelEgress(db, r.model_db_id)),
    };
  }));
});

const updateSchema = z.array(z.object({
  modelDbId: z.number(),
  priority: z.number(),
  enabled: z.boolean(),
}));

/**
 * Model ids that actually exist, so a stale row in a client's snapshot cannot
 * turn an INSERT into a foreign-key failure (the old UPDATE simply matched
 * nothing).
 */
function knownModelIds(db: ReturnType<typeof getDb>): Set<number> {
  return new Set((db.prepare('SELECT id FROM models').all() as { id: number }[]).map(m => m.id));
}

/**
 * Disable-sink / enable-rise partition (OpenLLM PR #317, ported 2026-12-17).
 *
 * The chain invariant: enabled rows first, disabled rows after, each side
 * keeping its relative order. Toggling a row moves ONLY that row to the
 * boundary-adjacent side — rows the operation did not touch never move
 * (fixing pre-existing scattered rows is the one-time `enabled-first`
 * tidy, not a toggle). Stable 4-way key over the base order:
 * enabled-untouched (0), newly enabled (1), newly disabled (2),
 * disabled-untouched (3). So a disable lands right after the last
 * enabled row (top of the disabled block) and an enable lands right
 * before the first disabled row (last enabled row); a row already
 * adjacent to the boundary stays put.
 *
 * With an empty toggled set the same key degrades to the plain 2-way
 * partition the tidy uses. Returns the new id order, or null when the
 * order already matches (no-op — nothing to write).
 */
export function planTogglePartition(
  baseOrder: number[],
  enabledById: Map<number, boolean>,
  toggledIds: ReadonlySet<number>,
): number[] | null {
  const key = (id: number) =>
    enabledById.get(id) === true
      ? (toggledIds.has(id) ? 1 : 0)
      : (toggledIds.has(id) ? 2 : 3);
  const order = [...baseOrder].sort((a, b) => key(a) - key(b));
  if (order.every((id, i) => id === baseOrder[i])) return null;
  return order;
}

interface ChainViewRow {
  modelDbId: number;
  platform: string;
  endpointScope: string | null;
  /** Display priority: stored, or numbered after the last stored row for rest rows. */
  priority: number;
  /** Display enabled flag: stored, or false for rest rows. */
  enabled: boolean;
  storedPriority: number | null;
  storedEnabled: boolean | null;
  keyCount: number;
}

/**
 * Stored chain rows the view never shows: models the catalog disabled
 * after they entered the chain (the view joins m.enabled = 1). They still
 * hold stored priorities, so renumbering only the view would collide with
 * them — and a submitted flag flip for one would be silently dropped.
 * Sorted by stored priority, so they keep their relative order at the tail.
 */
function loadHiddenChainRows(
  db: ReturnType<typeof getDb>,
  activeProfileId: number | null,
  viewIds: ReadonlySet<number>,
  known: ReadonlySet<number>,
): Array<{ modelDbId: number; storedPriority: number; storedEnabled: boolean }> {
  const rows = (activeProfileId != null
    ? db.prepare('SELECT model_db_id, priority, enabled FROM profile_models WHERE profile_id = ?').all(activeProfileId)
    : db.prepare('SELECT model_db_id, priority, enabled FROM fallback_config').all()) as { model_db_id: number; priority: number; enabled: number }[];
  return rows
    .filter(r => !viewIds.has(r.model_db_id) && known.has(r.model_db_id))
    .sort((a, b) => a.priority - b.priority || a.model_db_id - b.model_db_id)
    .map(r => ({ modelDbId: r.model_db_id, storedPriority: r.priority, storedEnabled: r.enabled === 1 }));
}

/**
 * Load the whole catalog seen through one chain, in display order, keeping
 * the stored (priority, enabled) alongside the display values — the PUT
 * handler needs both to tell a toggled row from an untouched one.
 * Rest rows (never named by the chain) carry storedPriority null.
 */
function loadChainView(db: ReturnType<typeof getDb>, activeProfileId: number | null): ChainViewRow[] {
  const maps = loadKeyCountMaps(db);
  if (activeProfileId != null) {
    const query = profileChainQuery(activeProfileId);
    const rows = db.prepare(query.sql).all(...query.params) as any[];
    const inChain = rows.filter(r => r.chain_priority != null);
    const rest = rows.filter(r => r.chain_priority == null);
    inChain.sort((a, b) => a.chain_priority - b.chain_priority || a.model_db_id - b.model_db_id);
    rest.sort((a, b) =>
      (a.catalog_priority ?? Number.MAX_SAFE_INTEGER) - (b.catalog_priority ?? Number.MAX_SAFE_INTEGER)
      || a.model_db_id - b.model_db_id);
    const maxStored = inChain.length ? inChain[inChain.length - 1].chain_priority : 0;
    return [
      ...inChain.map(r => ({
        modelDbId: r.model_db_id, platform: r.platform, endpointScope: r.endpoint_scope ?? null,
        priority: r.chain_priority, enabled: r.chain_enabled === 1,
        storedPriority: r.chain_priority, storedEnabled: r.chain_enabled === 1,
        keyCount: rowKeyCountFor(r, maps),
      })),
      ...rest.map((r, i) => ({
        modelDbId: r.model_db_id, platform: r.platform, endpointScope: r.endpoint_scope ?? null,
        priority: maxStored + 1 + i, enabled: false,
        storedPriority: null, storedEnabled: null,
        keyCount: rowKeyCountFor(r, maps),
      })),
    ];
  }
  const globalQuery = globalChainQuery();
  return (db.prepare(globalQuery.sql).all(...globalQuery.params) as any[]).map(r => ({
    modelDbId: r.model_db_id, platform: r.platform, endpointScope: r.endpoint_scope ?? null,
    priority: r.priority, enabled: r.enabled === 1,
    storedPriority: r.priority, storedEnabled: r.enabled === 1,
    keyCount: rowKeyCountFor(r, maps),
  }));
}

/**
 * Rewrite stored priorities for a final row order — the same write shape as
 * the old PUT: profile rows are upserted, legacy rows UPDATEd (priority and
 * enabled together), rows whose stored (priority, enabled) already matches
 * are skipped. Rest rows (no stored priority — the chain never named them)
 * are written only when the caller saved them explicitly (explicitIds), so
 * a reorder never pulls an unnamed row into the chain on its own.
 */
function writeChainPriorities(
  db: ReturnType<typeof getDb>,
  activeProfileId: number | null,
  rows: Array<{
    modelDbId: number; priority: number; enabled: boolean;
    storedPriority: number | null; storedEnabled: boolean | null;
  }>,
  explicitIds: ReadonlySet<number>,
): void {
  const upsert = db.prepare(`
    INSERT INTO profile_models (profile_id, model_db_id, priority, enabled)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(profile_id, model_db_id)
    DO UPDATE SET priority = excluded.priority, enabled = excluded.enabled
  `);
  const update = db.prepare('UPDATE fallback_config SET priority = ?, enabled = ? WHERE model_db_id = ?');
  db.transaction(() => {
    for (const r of rows) {
      if (r.storedPriority == null && !explicitIds.has(r.modelDbId)) continue;
      if (
        r.storedPriority != null &&
        r.storedPriority === r.priority &&
        r.storedEnabled === r.enabled
      ) continue;
      if (activeProfileId != null) upsert.run(activeProfileId, r.modelDbId, r.priority, r.enabled ? 1 : 0);
      else update.run(r.priority, r.enabled ? 1 : 0, r.modelDbId);
    }
  })();
}

// Update fallback chain (full replace)
fallbackRouter.put('/', (req: Request, res: Response) => {
  const parsed = updateSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: { message: parsed.error.issues.map(e => e.message).join(', ') } });
    return;
  }
  // Collapse duplicate modelDbIds (last wins, like the entryById map below):
  // a stale double-send would otherwise write the same row twice and leave
  // a priority hole behind it.
  const entries = [...new Map(parsed.data.map(e => [e.modelDbId, e])).values()];

  const db = getDb();
  let activeProfileId = getActiveProfileId(db);
  // An explicit ?profile= pins the write to that chain, like the read (#1047):
  // the Models page saves a switch the moment it is clicked (#2024), and a
  // write still queued when another chain is activated must land in the chain
  // the click was made on, not "whichever is active by now".
  const pinned = resolvePinnedProfile(db, req.query.profile);
  if (pinned && 'error' in pinned) {
    res.status(404).json({ error: { message: pinned.error } });
    return;
  }
  if (pinned) activeProfileId = pinned.profileId;

  // Writing to the active chain UPSERTS: the row may not be in the chain yet,
  // which is the normal state of every model in a hand-built one. The old
  // UPDATE-only write is why an empty chain could never gain its first model —
  // and why, having matched nothing, the edit was quietly redirected into the
  // single global table shared by every chain (#1021).
  //
  // Disable-sink / enable-rise (OpenLLM PR #317, ported 2026-12-17): a save
  // that flips a row's enabled flag also moves that row to the
  // boundary-adjacent side — disabled rows sink right after the last enabled
  // row, enabled rows rise to the last enabled slot. The post-op order is
  // computed in memory here from the stored chain, so a toggle that sends
  // only its own rows still lands in the right place. A save that flips
  // nothing keeps the submitted order verbatim (a drag-only save must not
  // be rearranged). The partition moves displayed (keyed) rows only, and
  // only among the displayed slots: keyless rows keep the slots the drag
  // gave them, so a toggle never moves a row it did not touch. The
  // partition invariant therefore covers displayed rows; a keyless row
  // keeps its slot even when its own flag flips — the one-time
  // `enabled-first` tidy restores full-chain order.
  const view = loadChainView(db, activeProfileId);
  const viewById = new Map(view.map(r => [r.modelDbId, r]));
  const entryById = new Map(entries.map(e => [e.modelDbId, e]));
  const submittedIds = new Set(entries.map(e => e.modelDbId));
  const known = knownModelIds(db);
  // Stored chain rows the view never shows (catalog-disabled models, or
  // rows the min-context floor filters out of the preview): they keep their
  // stored priorities, so renumbering only the view would collide with them,
  // and a submitted flag flip for one would be silently dropped. They are
  // appended after the view rows, in stored order, with a submitted flag
  // applied when present.
  const hidden = loadHiddenChainRows(db, activeProfileId, new Set(viewById.keys()), known);
  const hiddenById = new Map(hidden.map(r => [r.modelDbId, r]));
  const postEnabled = new Map<number, boolean>();
  const postPriority = new Map<number, number>();
  for (const r of view) {
    const e = entryById.get(r.modelDbId);
    postEnabled.set(r.modelDbId, e ? e.enabled : r.enabled);
    postPriority.set(r.modelDbId, e ? e.priority : r.priority);
  }
  const toggled = new Set<number>();
  for (const [id, e] of entryById) {
    const row = viewById.get(id);
    if (row && row.enabled !== e.enabled) toggled.add(id);
  }
  // Base order: post-op priorities (a staged drag rides along), modelDbId
  // tiebreak like the chain reads. Stored rows first; rest rows the save
  // explicitly names join after them. A rest row's display priority always
  // sits past the stored chain, and the unnamed catalog remainder must not
  // claim slots between stored rows — otherwise an enabled rest row would
  // be left after ~100 unnamed rows instead of pulled into the chain at
  // the partition position.
  const storedRows = view.filter(r => r.storedPriority != null);
  const explicitRest = view.filter(r => r.storedPriority == null && entryById.has(r.modelDbId));
  const byPost = (a: (typeof view)[number], b: (typeof view)[number]) =>
    (postPriority.get(a.modelDbId)! - postPriority.get(b.modelDbId)!) ||
    (a.modelDbId - b.modelDbId);
  const baseOrder = [...storedRows].sort(byPost).concat([...explicitRest].sort(byPost));
  const displayed = baseOrder.filter(r => r.keyCount > 0);
  // Merge the partitioned displayed order back into the displayed slots of
  // the base order. With nothing toggled the displayed list is already in
  // base order, so the merge reproduces the submitted order exactly; with a
  // toggle, displayed rows take the partitioned order in their slots and
  // keyless rows stay put. Deliberate divergence from OpenLLM: the
  // reference PUT appends all keyless rows after the partitioned displayed
  // rows on every toggle save ([...partitionedDisplayed, ...tail]); here a
  // toggle never moves a row it did not touch. A later upstream sync must
  // not "fix" this back. planTogglePartition returns null when the order
  // already matches — that is still a partition outcome, not a verbatim save.
  const partitioned = toggled.size > 0
    ? planTogglePartition(
        displayed.map(r => r.modelDbId),
        postEnabled,
        toggled,
      )
    : null;
  const partitionedDisplayed = partitioned ?? displayed.map(r => r.modelDbId);
  let di = 0;
  const viewOrder = baseOrder.map(r =>
    r.keyCount > 0 ? partitionedDisplayed[di++] : r.modelDbId);
  const finalRows = viewOrder.map((id, i) => {
    const r = viewById.get(id)!;
    return {
      modelDbId: id,
      priority: i + 1,
      enabled: postEnabled.get(id)!,
      storedPriority: r.storedPriority,
      storedEnabled: r.storedEnabled,
    };
  });
  // Hidden rows follow the view, in stored order; a submitted flag rides
  // along. Their relative stored order survives a PUT (a tidy arranges
  // hidden rows enabled-first and the append keeps that order), but their
  // absolute position does not: every PUT parks all hidden rows after the
  // view, so a tidy placement of a hidden row is not stable across saves.
  // It only becomes visible if the model returns to the catalog, and the
  // next tidy restores it. Submitted rows never in the view nor stored
  // (profile mode only — the global UPDATE no-ops for those, as the
  // baseline did) go last the same way, at the submitted flag but a fresh
  // priority, never a stale submitted one that could collide with the
  // renumbered view.
  for (const [i, r] of hidden.entries()) {
    const e = entryById.get(r.modelDbId);
    finalRows.push({
      modelDbId: r.modelDbId,
      priority: viewOrder.length + 1 + i,
      enabled: e ? e.enabled : r.storedEnabled,
      storedPriority: r.storedPriority,
      storedEnabled: r.storedEnabled,
    });
  }
  if (activeProfileId != null) {
    // Phase 8 rule (P2-3): in profile mode, an explicit operator submission
    // bypasses the min-context pool floor — the floor constrains automatic
    // paths only (routing, chain preview, automatic discovery import). A
    // below-floor row the operator explicitly submits here DOES enter the
    // chain; while the floor is on it stays invisible in the GET preview,
    // so it can neither be seen nor removed until the floor is turned back
    // off — at which point it reappears exactly as submitted. (This fresh
    // branch only runs in profile mode: in global mode the UPDATE below
    // no-ops for rows not already in the chain, so a fresh row never enters
    // the chain from a global-mode submission.) The PUT-preservation
    // tests in
    // server/src/__tests__/routes/fallback-min-context-floor.test.ts pin
    // both halves: the hidden row survives a visible-only save, and
    // turning the floor off brings it back.
    const fresh = entries.filter(e =>
      !viewById.has(e.modelDbId) && !hiddenById.has(e.modelDbId) && known.has(e.modelDbId));
    for (const [i, e] of fresh.entries()) {
      finalRows.push({
        modelDbId: e.modelDbId,
        priority: viewOrder.length + hidden.length + 1 + i,
        enabled: e.enabled,
        storedPriority: null,
        storedEnabled: null,
      });
    }
  }
  // One transaction for the whole save: the old code wrote the view and the
  // view-missing rows in two, so a failure between them left a half-applied
  // save.
  writeChainPriorities(db, activeProfileId, finalRows, submittedIds);

  res.json({ success: true });
});

// Sort presets — `orderBy` is selected from a fixed whitelist, never from
// user input directly, so the interpolation below is safe.
const SORT_PRESETS: Record<string, string> = {
  speed: 'm.speed_rank ASC',
};

fallbackRouter.post('/sort/:preset', (req: Request, res: Response) => {
  const preset = String(req.params.preset);
  const db = getDb();
  let models: { id: number }[] = [];
  const activeProfileId = getActiveProfileId(db);
  // ?profile= pins every preset to one chain, like the PUT (#1047): an
  // explicit pin must never silently sort the active chain instead.
  const pinned = resolvePinnedProfile(db, req.query.profile);
  if (pinned && 'error' in pinned) {
    res.status(404).json({ error: { message: pinned.error } });
    return;
  }
  const targetProfileId = pinned ? pinned.profileId : activeProfileId;

  // `enabled-first` (OpenLLM PR #317, ported 2026-12-17) is the one-time
  // tidy: stable-partition the rows already in the chain — enabled rows
  // first in current relative order, disabled rows after. Only priorities
  // move; enabled flags never change, and rows the chain never named are
  // left alone (they render as disabled rows at the tail either way).
  // Pinned to the chain the page is showing (?profile=), like the PUT: the
  // tidy asks for confirmation first, and between confirm and POST another
  // chain could be activated — the tidy must land on the chain the user
  // was looking at, not "whichever is active by now" (#1047 pattern).
  if (preset === 'enabled-first') {
    const chainRows = (targetProfileId != null
      ? db.prepare('SELECT model_db_id, priority, enabled FROM profile_models WHERE profile_id = ? ORDER BY priority ASC, model_db_id ASC').all(targetProfileId)
      : db.prepare('SELECT model_db_id, priority, enabled FROM fallback_config ORDER BY priority ASC, model_db_id ASC').all()) as { model_db_id: number; priority: number; enabled: number }[];
    const ordered = [
      ...chainRows.filter(r => r.enabled === 1),
      ...chainRows.filter(r => r.enabled !== 1),
    ];
    const update = targetProfileId != null
      ? db.prepare('UPDATE profile_models SET priority = ? WHERE profile_id = ? AND model_db_id = ?')
      : db.prepare('UPDATE fallback_config SET priority = ? WHERE model_db_id = ?');
    db.transaction(() => {
      ordered.forEach((r, i) => {
        if (r.priority !== i + 1) {
          if (targetProfileId != null) update.run(i + 1, targetProfileId, r.model_db_id);
          else update.run(i + 1, r.model_db_id);
        }
      });
    })();
    res.json({ success: true, preset });
    return;
  }

  if (preset === 'budget') {
    const allModels = db.prepare(`SELECT id, monthly_token_budget, tpd_limit FROM models`).all() as any[];
    allModels.sort((a, b) => monthlyBudgetScore(b) - monthlyBudgetScore(a));
    models = allModels.map(m => ({ id: m.id }));
  } else if (preset === 'intelligence') {
    // `intelligence_rank` is scoped to each provider's own catalog, so a
    // provider's #1 is not globally #1 (#135). The router's own score puts the
    // cross-provider tier first, and an unknown tier in the middle (#2593).
    const all = db.prepare('SELECT id, size_label, intelligence_rank FROM models').all() as
      { id: number; size_label: string; intelligence_rank: number }[];
    models = all
      .map(m => ({ id: m.id, score: intelligenceComposite(m.size_label, m.intelligence_rank) }))
      .sort((a, b) => b.score - a.score);
  } else {
    // `Object.hasOwn`, not a bare index: a plain read answers for inherited
    // members too, so `POST /sort/constructor` used to slip past this guard
    // (the function object is truthy) and crash `prepare()` with a 500.
    const orderBy = Object.hasOwn(SORT_PRESETS, preset) ? SORT_PRESETS[preset] : undefined;
    if (!orderBy) {
      res.status(400).json({ error: { message: `Unknown preset: ${preset}. Use: intelligence, speed, budget, enabled-first` } });
      return;
    }
    models = db.prepare(`SELECT m.id FROM models m ORDER BY ${orderBy}`).all() as { id: number }[];
  }

  // Same upsert story as the PUT above: a preset sorts the list the dashboard
  // shows, which is the whole catalog seen through the chain, so a model the
  // chain has not named yet gets its row written here too — switched OFF, the
  // state it was displayed in. Sorting must never enable anything; a row
  // already in the chain keeps whatever flag it had.
  const reorder = targetProfileId != null
    ? (() => {
        const upsert = db.prepare(`
          INSERT INTO profile_models (profile_id, model_db_id, priority, enabled)
          VALUES (?, ?, ?, 0)
          ON CONFLICT(profile_id, model_db_id) DO UPDATE SET priority = excluded.priority
        `);
        return db.transaction(() => {
          for (let i = 0; i < models.length; i++) upsert.run(targetProfileId, models[i].id, i + 1);
        });
      })()
    : (() => {
        const update = db.prepare('UPDATE fallback_config SET priority = ? WHERE model_db_id = ?');
        return db.transaction(() => {
          for (let i = 0; i < models.length; i++) update.run(i + 1, models[i].id);
        });
      })();
  reorder();

  res.json({ success: true, preset });
});

// Token usage per model for the stacked bar
fallbackRouter.get('/token-usage', (_req: Request, res: Response) => {
  const db = getDb();

  // Get platforms that have enabled keys
  const platforms = db.prepare(`
    SELECT DISTINCT ak.platform
    FROM api_keys ak
    WHERE ak.enabled = 1
  `).all() as { platform: string }[];
  const platformSet = new Set(platforms.map(p => p.platform));

  // Check if there is an active profile
  const settingRow = db.prepare(`SELECT value FROM settings WHERE key = 'active_profile_id'`).get() as { value: string } | undefined;
  const activeProfileId = settingRow ? (parseInt(settingRow.value) || null) : null;

  // Verify active profile still exists
  const activeProfile = activeProfileId
    ? db.prepare('SELECT id FROM profiles WHERE id = ?').get(activeProfileId) as any
    : null;

  // Ordered by intelligence (rank 1 = smartest), not chain priority: the
  // dashboard's monthly-budget bar and legend follow this order, and chain
  // priority is seeded provider by provider, which read as "grouped by
  // provider" (#1243). Priority stays as the tiebreaker within a rank.
  let rawModels: { model_db_id: number; platform: string; model_id: string; display_name: string; monthly_token_budget: string; priority: number; enabled: number; intelligence_rank: number; rpm_limit: number | null; rpd_limit: number | null; tpm_limit: number | null; tpd_limit: number | null; endpoint_scope: string }[];

  if (activeProfile) {
    // Profile mode: use profile_models chain (all models in profile, checked against enabled)
    rawModels = db.prepare(`
      SELECT m.id as model_db_id, m.platform, m.model_id, m.display_name, m.monthly_token_budget,
             pm.priority, pm.enabled, m.intelligence_rank,
             m.rpm_limit, m.rpd_limit, m.tpm_limit, m.tpd_limit, m.endpoint_scope
      FROM profile_models pm
      JOIN models m ON m.id = pm.model_db_id
      WHERE pm.profile_id = ? AND m.enabled = 1
      ORDER BY m.intelligence_rank ASC, pm.priority ASC
    `).all(activeProfileId) as any[];
  } else {
    // Default mode: use fallback_config (only include enabled models)
    rawModels = db.prepare(`
      SELECT m.id as model_db_id, m.platform, m.model_id, m.display_name, m.monthly_token_budget,
             fc.priority, fc.enabled, m.intelligence_rank,
             m.rpm_limit, m.rpd_limit, m.tpm_limit, m.tpd_limit, m.endpoint_scope
      FROM fallback_config fc
      JOIN models m ON m.id = fc.model_db_id
      WHERE m.enabled = 1
      ORDER BY m.intelligence_rank ASC, fc.priority ASC
    `).all() as any[];
  }

  // Build per-model breakdown (only platforms with keys), preserving enabled state
  const usageRows = db.prepare(`
    SELECT platform, model_id, tokens AS used
    FROM model_monthly_usage
    WHERE month = strftime('%Y-%m', 'now')
  `).all() as { platform: string; model_id: string; used: number }[];
  const usageByModel = new Map(usageRows.map(r => [`${r.platform}:${r.model_id}`, r.used]));

  const keyCountMap = new Map(
    (db.prepare("SELECT platform, COUNT(*) as count FROM api_keys WHERE enabled = 1 AND status IN ('healthy', 'unknown') GROUP BY platform").all() as { platform: string; count: number }[])
      .map(k => [k.platform, k.count])
  );

  // Custom endpoints pool keys and monthly token caps per normalized base_url.
  const enabledCustomScopes = new Set<string>();
  const customScopeKeyCount = new Map<string, number>();
  const customScopeTokenCap = new Map<string, number>();
  for (const row of db.prepare(`
    SELECT base_url, status, COALESCE(monthly_token_cap, 0) AS monthly_token_cap
    FROM api_keys
    WHERE platform = 'custom' AND enabled = 1 AND base_url IS NOT NULL
  `).all() as { base_url: string; status: string; monthly_token_cap: number }[]) {
    const scope = endpointScopeForBaseUrl(row.base_url);
    if (!scope) continue;
    enabledCustomScopes.add(scope);
    if (row.status === 'healthy' || row.status === 'unknown') {
      customScopeKeyCount.set(scope, (customScopeKeyCount.get(scope) ?? 0) + 1);
      if (row.monthly_token_cap > 0) {
        customScopeTokenCap.set(scope, (customScopeTokenCap.get(scope) ?? 0) + row.monthly_token_cap);
      }
    }
  }

  const activeModels = rawModels.filter(m => {
    if (m.platform === 'custom' && m.endpoint_scope) {
      return enabledCustomScopes.has(m.endpoint_scope);
    }
    return platformSet.has(m.platform);
  });

  // First pass: model-level budgets (monthly_token_budget label or tpd_limit * 30),
  // scaled by usable keys for that platform or custom endpoint.
  const prelim = activeModels.map(m => {
    const keys = m.platform === 'custom' && m.endpoint_scope
      ? Math.max(1, customScopeKeyCount.get(m.endpoint_scope) ?? 1)
      : Math.max(1, keyCountMap.get(m.platform) ?? 1);
    return {
      m,
      budget: effectiveMonthlyBudget(m) * keys,
    };
  });

  // For custom endpoints with key-level monthly_token_cap and models lacking a
  // model-level budget, divide the endpoint cap across those models so the
  // total reflects the configured cap without double-counting.
  const uncappedCountByScope = new Map<string, number>();
  for (const { m, budget } of prelim) {
    if (budget === 0 && m.platform === 'custom' && m.endpoint_scope && (customScopeTokenCap.get(m.endpoint_scope) ?? 0) > 0) {
      uncappedCountByScope.set(m.endpoint_scope, (uncappedCountByScope.get(m.endpoint_scope) ?? 0) + 1);
    }
  }
  const seenUncappedByScope = new Map<string, number>();

  const modelBudgets = prelim.map(({ m, budget }) => {
    let resolvedBudget = budget;
    if (resolvedBudget === 0 && m.platform === 'custom' && m.endpoint_scope) {
      const cap = customScopeTokenCap.get(m.endpoint_scope) ?? 0;
      const count = uncappedCountByScope.get(m.endpoint_scope) ?? 0;
      if (cap > 0 && count > 0) {
        const idx = seenUncappedByScope.get(m.endpoint_scope) ?? 0;
        seenUncappedByScope.set(m.endpoint_scope, idx + 1);
        resolvedBudget = Math.floor(cap / count) + (idx === 0 ? cap % count : 0);
      }
    }
    return {
      modelDbId: m.model_db_id,
      displayName: m.display_name,
      platform: m.platform,
      modelId: m.model_id,
      intelligenceRank: m.intelligence_rank,
      budget: resolvedBudget,
      used: usageByModel.get(`${m.platform}:${m.model_id}`) ?? 0,
      enabled: m.enabled === 1,
      rpmLimit: m.rpm_limit,
      rpdLimit: m.rpd_limit,
      tpmLimit: m.tpm_limit,
      tpdLimit: m.tpd_limit,
    };
  });

  // Total budget counts all models (both enabled and disabled — they contribute to the pool)
  const totalBudget = modelBudgets.reduce((s, m) => s + m.budget, 0);
  const totalUsed = modelBudgets.reduce((s, m) => s + m.used, 0);
  // cappedUsed only sums usage from models that contribute to totalBudget (budget > 0)
  const cappedUsed = modelBudgets.filter(m => m.budget > 0).reduce((s, m) => s + m.used, 0);

  res.json({
    totalBudget,
    totalUsed,
    cappedUsed,
    models: modelBudgets,
  });
});

// Per-model time-window rate-limit usage (RPM/RPD/TPM: used vs limit), for the
// dashboard's remaining-quota display (#876). The monthly-budget metric says
// nothing about windowed limits, so this surfaces what the router actually
// enforces.
//
// Which key's numbers to report matters. The badge answers "how close is this
// model to being unroutable", so it has to follow the key the router would pick
// NEXT, not the worst key on the account: a platform with one exhausted key and
// one idle key routes fine, and reporting the exhausted one paints a red badge
// over a model that is wide open. So we mirror the router's key eligibility
// (`selectKeyForModel`) — enabled + healthy/unknown, model scope allows this
// model (#657), and for a custom model the key must belong to the model's own
// endpoint (#212, #619) — and then report the ELIGIBLE key with the most
// headroom (lowest used/limit ratio across its windows), which is the key the
// router lands on once the busier ones fail their gates.
//
// Cost: the naive shape is three SQL counts per model × key, which is thousands
// of statements on a real catalog. All of it comes from one table, so the whole
// page is a single grouped scan of `rate_limit_usage` over the last day.
const RATE_LIMIT_MINUTE_MS = 60 * 1000;
const RATE_LIMIT_DAY_MS = 24 * 60 * RATE_LIMIT_MINUTE_MS;

interface KeyUsage { rpm: number; rpd: number; tpm: number }
const NO_USAGE: KeyUsage = { rpm: 0, rpd: 0, tpm: 0 };

/** used/limit for one window, or null when the model has no such limit. */
function windowRatio(used: number, limit: number | null): number | null {
  if (limit == null || limit <= 0) return null;
  return used / limit;
}

/** The busiest window of one key: what would reject this key's next request. */
function keyPressure(usage: KeyUsage, limits: { rpm: number | null; rpd: number | null; tpm: number | null }): number {
  let worst = 0;
  for (const r of [
    windowRatio(usage.rpm, limits.rpm),
    windowRatio(usage.rpd, limits.rpd),
    windowRatio(usage.tpm, limits.tpm),
  ]) {
    if (r !== null && r > worst) worst = r;
  }
  return worst;
}

fallbackRouter.get('/rate-limit-usage', (_req: Request, res: Response) => {
  const db = getDb();
  const now = Date.now();

  const models = db.prepare(`
    SELECT id AS model_db_id, platform, model_id, key_id, rpm_limit, rpd_limit, tpm_limit
      FROM models
     WHERE enabled = 1
  `).all() as Array<{
    model_db_id: number;
    platform: string;
    model_id: string;
    key_id: number | null;
    rpm_limit: number | null;
    rpd_limit: number | null;
    tpm_limit: number | null;
  }>;

  // Every key row once: the routable pool needs enabled+healthy rows, while the
  // custom-endpoint pool is keyed on base_url and has to resolve a model's own
  // key_id even when that row is disabled.
  const allKeys = db.prepare(`
    SELECT id, platform, base_url, model_scope_json, enabled, status FROM api_keys
  `).all() as Array<{
    id: number;
    platform: string;
    base_url: string | null;
    model_scope_json: string | null;
    enabled: number;
    status: string;
  }>;

  const baseUrlByKeyId = new Map(allKeys.map(k => [k.id, k.base_url]));
  const routableByPlatform = new Map<string, Array<{ id: number; baseUrl: string | null; scope: Set<string> | null }>>();
  for (const k of allKeys) {
    if (k.enabled !== 1 || (k.status !== 'healthy' && k.status !== 'unknown')) continue;
    const list = routableByPlatform.get(k.platform) ?? [];
    list.push({ id: k.id, baseUrl: k.base_url, scope: parseModelScope(k.model_scope_json) });
    routableByPlatform.set(k.platform, list);
  }

  // One grouped scan replaces three counts per model × key. Same windows the
  // ratelimit service enforces: a sliding minute for RPM/TPM, and for RPD the
  // provider's day (from midnight Pacific for Google, a sliding day otherwise,
  // #2166). Rows older than a day are pruned on write, but the WHERE keeps
  // this correct even if a prune has not run yet.
  const day = dailyWindowSql(now);
  const usageRows = db.prepare(`
    SELECT platform, model_id, key_id,
           SUM(CASE WHEN kind = 'request' AND created_at_ms > ? THEN 1 ELSE 0 END) AS rpm_used,
           SUM(CASE WHEN kind = 'request' AND ${day.sql} THEN 1 ELSE 0 END) AS rpd_used,
           SUM(CASE WHEN kind = 'tokens' AND created_at_ms > ? THEN tokens ELSE 0 END) AS tpm_used
      FROM rate_limit_usage
     WHERE created_at_ms > ?
     GROUP BY platform, model_id, key_id
  `).all(now - RATE_LIMIT_MINUTE_MS, ...day.params, now - RATE_LIMIT_MINUTE_MS, now - RATE_LIMIT_DAY_MS) as Array<{
    platform: string; model_id: string; key_id: number;
    rpm_used: number; rpd_used: number; tpm_used: number;
  }>;
  const usageByKey = new Map<string, KeyUsage>();
  for (const u of usageRows) {
    usageByKey.set(`${u.platform}\u0000${u.model_id}\u0000${u.key_id}`, {
      rpm: u.rpm_used, rpd: u.rpd_used, tpm: u.tpm_used,
    });
  }

  const rows = models.map(m => {
    const limits = { rpm: m.rpm_limit, rpd: m.rpd_limit, tpm: m.tpm_limit };
    const pool = routableByPlatform.get(m.platform) ?? [];
    // A custom model belongs to one endpoint; only that endpoint's credentials
    // can serve it. Legacy rows (key_id NULL) keep the any-key match.
    const endpointBaseUrl = m.platform === 'custom' && m.key_id != null
      ? baseUrlByKeyId.get(m.key_id) ?? null
      : null;

    let best: KeyUsage | null = null;
    let bestPressure = Infinity;
    for (const k of pool) {
      if (!scopeAllows(k.scope, m.model_id)) continue;
      if (m.platform === 'custom' && m.key_id != null) {
        if (endpointBaseUrl == null ? k.id !== m.key_id : k.baseUrl !== endpointBaseUrl) continue;
      }
      const usage = usageByKey.get(`${m.platform}\u0000${m.model_id}\u0000${k.id}`) ?? NO_USAGE;
      const pressure = keyPressure(usage, limits);
      if (pressure < bestPressure) {
        bestPressure = pressure;
        best = usage;
      }
    }

    // No routable key at all: the model cannot be served, and a usage number
    // would be fiction. Report no windows so the dashboard shows no badge.
    if (!best) {
      return { modelDbId: m.model_db_id, platform: m.platform, modelId: m.model_id, rpm: null, rpd: null, tpm: null };
    }
    return {
      modelDbId: m.model_db_id,
      platform: m.platform,
      modelId: m.model_id,
      rpm: m.rpm_limit != null ? { used: best.rpm, limit: m.rpm_limit } : null,
      rpd: m.rpd_limit != null ? { used: best.rpd, limit: m.rpd_limit } : null,
      tpm: m.tpm_limit != null ? { used: best.tpm, limit: m.tpm_limit } : null,
    };
  });

  res.json({ generatedAtMs: now, rows });
});

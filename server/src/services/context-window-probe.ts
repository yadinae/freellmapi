// Context-window probe (Phase 3, ported from OpenLLM #310–#313).
//
// Measures the real context window of models whose stored
// `models.context_window` is NULL, by sending prompts of increasing size
// (32K → 64K → 128K → 256K cap) and reading the provider's rejection:
// an exact window when the error names one, 0.9x the refused size when
// it does not. Only measured values are ever written, never guesses;
// a run that walks the whole ladder without a rejection concludes
// ">cap" and writes nothing.
//
// Transport reuses the probe machinery, it does not build a new client:
// per-model calls go through the provider adapter's chatCompletion, the
// same way model-probe.ts does (key's own proxy + model's own egress
// route), with the key picked the same way quality-bench does in OpenLLM
// (the model's bound key first, else the first enabled key of the
// platform). Error parsing reuses parseProviderContextWindow /
// windowFromRefusedSize (services/ratelimit.ts) verbatim, and writes reuse
// learnContextWindowFromError (only-more-conservative).
//
// Scope guards (all recorded as `skipped`, never probed):
//   - no enabled catalog row for (platform, modelId);
//   - stored window already non-NULL (unless `force`, the control
//     override — a force-probed known row is still never written);
//   - non-chat row (specialist-task registry / toolcall-decision ids —
//     upstream has no models.kind column, so these are the equivalent
//     signals to OpenLLM's kind gate);
//   - explicitly priced (paid_input_per_m / paid_output_per_m > 0 —
//     upstream has no free/paid predicate; a priced row is the only
//     explicit signal, NULL prices fail open).
// A 429 stops the whole platform for the rest of the run (no key
// switching). A timeout or a missing marker is inconclusive, never a
// lower bound. The endpoint runs dryRun by default (report only); a real
// run writes each concluded window as soon as its ladder finishes, so a
// run killed mid-flight keeps its partial results. Idempotency comes from
// the scope predicate, like the backfills: a re-run finds filled rows
// already known and skips them. The report carries
// estimatedMaxInputTokens — the worst-case input tokens the run could
// send (ladder ceiling × probed models) — because NULL pricing fails
// open and this number, not a price column, is the cost control: read
// it on the dry run before approving a real one. The route caps a call
// at 10 models; the endpoint is a synchronous long task, so keep runs
// small (a 10-model × 4-rung run is the practical ceiling; worst-case
// wall time is ~40 minutes at the 60 s step timeout, and the caller
// sees nothing until the response returns).
// The probe measures CATALOG rows only (endpoint_scope = ''): a
// relay-scoped custom-endpoint copy sharing (platform, model_id) is
// reported not-in-catalog, not probed through the relay.

import { getDb } from '../db/index.js';
import { resolveProvider } from '../providers/index.js';
import { decrypt } from '../lib/crypto.js';
import { decryptProxyUrl } from '../lib/key-proxy.js';
import { withKeyProxy, withModelEgress } from '../lib/proxy.js';
import { getModelEgress } from './model-egress.js';
import { inferQuotaPoolKey } from './provider-quota.js';
import { specialistTask } from './specialist-text.js';
import { isToolcallDecision } from '../lib/specialist-ids.js';
import {
  parseProviderContextWindow,
  windowFromRefusedSize,
  learnContextWindowFromError,
  isThroughputRejection,
} from './ratelimit.js';
import type { ChatCompletionResponse } from '@freellmapi/shared/types.js';

/** Ladder rungs in estimated tokens (OpenLLM plan §4.1), largest first-stop. */
export const PROBE_LADDER_TOKENS: ReadonlyArray<number> = [32768, 65536, 131072, 262144];

/** Default cap: 256K (OpenLLM plan §10 recommendation). */
export const PROBE_CAP_TOKENS_DEFAULT = 262144;

/** The marker reply needs only a few tokens for a plain model, but a
 * reasoning model spends its output budget thinking first: with 16 the
 * OpenLLM pilot's minimax rung came back an empty reply and no marker.
 * 256 leaves room to think and then echo the marker; input still
 * dominates the cost, and the ladder cap (maxTokens 262144) is untouched. */
export const PROBE_MARKER_MAX_TOKENS = 256;

/** How much of a failed step's error text the report keeps (bounded output). */
export const PROBE_MAX_ERROR_TEXT_CHARS = 2000;

/** How much of a marker-missing reply the report keeps (bounded output). */
export const PROBE_REPLY_PREVIEW_CHARS = 200;

/**
 * Neutral filler: the opening sentence of Pride and Prejudice (1813,
 * public domain), repeated to length. Deliberately boring prose so no
 * platform's content filter has anything to trip on.
 */
export const PROBE_FILLER_TEXT =
  'It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. ';

export const PROBE_MARKER_PREFIX = 'PROBE-MARK-';

/** Gateway's own size estimate: chars/4 (estimateRequestTokens). */
export function estimateProbeTokens(prompt: string): number {
  return Math.ceil(prompt.length / 4);
}

/**
 * Build one ladder prompt: neutral filler sized to `targetTokens` (chars/4)
 * plus a trailing instruction to echo the random marker verbatim. The
 * marker is the only defence against silent truncation: a "success" that
 * does not echo it proves nothing.
 */
export function buildProbePrompt(targetTokens: number, marker: string): string {
  const instruction = `\n\nReply with exactly this marker and nothing else: ${marker}`;
  const fillerChars = Math.max(0, targetTokens * 4 - instruction.length);
  let filler = '';
  while (filler.length < fillerChars) filler += PROBE_FILLER_TEXT;
  return filler.slice(0, fillerChars) + instruction;
}

/** A random per-step marker, so an echo cannot come from a cached reply. */
export function randomProbeMarker(): string {
  const bytes = new Uint8Array(8);
  crypto.getRandomValues(bytes);
  return (
    PROBE_MARKER_PREFIX +
    [...bytes].map((b) => b.toString(16).padStart(2, '0')).join('')
  );
}

/** One ladder step's outcome, as the chat transport reports it. */
export interface ProbeStepCall {
  ok: boolean;
  latencyMs: number;
  httpStatus?: number;
  error?: string;
  text?: string;
  /** True when `text` was extracted from a reasoning field (content empty). */
  fromReasoning?: boolean;
}

export type ProbeWindowSource = 'error-exact' | 'error-approx';

/** What a failed step says about the window (pure).
 *
 * The throughput gate runs FIRST and is the SAME predicate the write
 * path uses (isThroughputRejection, services/ratelimit.ts): a message
 * carrying throughput wording — "rate limit", "per minute", "TPM", a
 * bare 429 — must never become a measured window, even when it quotes
 * one ("Rate limit exceeded: context window limit (24000)"). If this
 * gate and learn's gate disagreed, the ladder could conclude a window
 * the real run refuses to write, and the dry run would promise a
 * write that never happens (review R2 P1). The non-window gate runs
 * next (quota/credit/auth/not-found/filter wording).
 * The 0.9x fallback is different —
 * `windowFromRefusedSize` returns a number for ANY non-throughput
 * message, so it would turn "model not found" or "insufficient
 * credits" into a bogus window. The fallback therefore requires
 * either length wording in the error, or an earlier rung that already
 * passed with its marker (a model that just worked and then rejects a
 * bigger prompt is rejecting on length), and it refuses outright on
 * quota/credit/auth/not-found/filter wording — and on rate-limit
 * wording too ("Too Many Requests" / 429 with no status must never
 * become a window, even after a confirmed rung: the ladder treats a
 * bare 429 text as rate-limited before classification, and this regex
 * is the second line of defence for direct callers).
 */
const LENGTH_REJECTION_HINT =
  /too\s+long|context\s*(length|window)|prompt\s+too\s+(long|large|big)|input\s+too\s+(long|large|big)|exceed\w*\s+(the\s+)?(maximum\s+)?context/i;
const NON_WINDOW_REJECTION =
  /quota|credit|balance|insufficient|payment|billing|not\s+found|unauthorized|forbidden|invalid\s+(api\s+)?key|content\s+filter|moderat|too\s+many\s+requests|\b429\b/i;

export function classifyFailedStep(
  error: string | undefined,
  refusedTokens: number,
  hadConfirmedStep = false,
): { source: ProbeWindowSource; window: number } | null {
  if (isThroughputRejection(error)) return null;
  if (NON_WINDOW_REJECTION.test(error ?? '')) return null;
  const exact = parseProviderContextWindow(error);
  if (exact != null) return { source: 'error-exact', window: exact };
  if (!LENGTH_REJECTION_HINT.test(error ?? '') && !hadConfirmedStep) return null;
  const approx = windowFromRefusedSize(error, refusedTokens);
  if (approx != null) return { source: 'error-approx', window: approx };
  return null;
}

/** HTTP 429 is the stop-the-platform signal — by status, by the bare
 * error text when an adapter drops the status, or by any throughput
 * wording ("rate limit", "per minute", "TPM"): a TPM/rate-limit
 * rejection is a rate limit too, and the platform must stop rather
 * than burn the next rung on it. Uses the same predicate the write
 * path uses (isThroughputRejection), so the ladder, the classifier
 * and the learner agree on what counts as throughput. */
const RATE_LIMIT_TEXT = /too many requests|\b429\b/i;

export function isRateLimitedOutcome(o: { httpStatus?: number; error?: string }): boolean {
  return o.httpStatus === 429 || RATE_LIMIT_TEXT.test(o.error ?? '') || isThroughputRejection(o.error);
}

/** A timeout says nothing about the window. */
export function isTimeoutOutcome(o: { httpStatus?: number; error?: string }): boolean {
  return o.httpStatus === 408 || /timeout|timed out|abort/i.test(o.error ?? '');
}

function truncateError(text: string | undefined): string | undefined {
  if (text == null) return undefined;
  return text.length > PROBE_MAX_ERROR_TEXT_CHARS
    ? text.slice(0, PROBE_MAX_ERROR_TEXT_CHARS)
    : text;
}

export interface ProbeStepResult {
  sizeTokens: number;
  estimatedTokens: number;
  ok: boolean;
  /** Null when the call failed (no answer to check the marker against). */
  markerReturned: boolean | null;
  /**
   * True when the step's text came from a reasoning field (content was
   * empty): the marker was echoed from thinking, not from content.
   * Present only when true; absent means content (or the call failed).
   */
  fromReasoning?: boolean;
  latencyMs: number | null;
  httpStatus?: number;
  error?: string;
  /**
   * First 200 chars of the model's reply, only when an ok step did not
   * return the marker (diagnostic: tells a P&P continuation from an
   * empty reply from a truncated one). Present-but-"" means the reply
   * was empty; absent means the marker was returned (or the call
   * failed). Report-only: the write path never reads it.
   */
  replyPreview?: string;
}

export type ProbeLadderConclusion = 'window' | 'above-cap' | 'inconclusive' | 'rate-limited';

export interface ProbeLadderResult {
  conclusion: ProbeLadderConclusion;
  window?: number;
  source?: ProbeWindowSource;
  /** Machine-readable reason for inconclusive / rate-limited. */
  reason?: string;
  /** Last marker-confirmed step (null when none confirmed). */
  lowerBoundTokens: number | null;
  /** The cap the ladder ran against (above-cap means "> cap"). */
  capTokens: number;
  refusedSizeTokens?: number;
  errorText?: string;
  /**
   * The rejection's full error text, untruncated — internal only, never
   * copied into the API report. The write path re-parses this (not the
   * truncated `errorText`): an exact value past the truncation cut must
   * not fall back to a larger 0.9x approximation on write.
   */
  fullErrorText?: string;
  steps: ProbeStepResult[];
  /** True when the caller must stop the rest of this platform (429). */
  stopPlatform?: boolean;
}

/**
 * Walk the ladder for one model. Pure except for the injected `chat`:
 * every step is one chat call with the marker prompt; the first
 * rejection ends the walk, a full walk without rejection is ">cap".
 * A failure in one step never throws — it is a result, not an exception.
 */
export async function probeModelLadder(opts: {
  platform: string;
  modelId: string;
  maxTokens?: number;
  chat: (prompt: string) => Promise<ProbeStepCall>;
}): Promise<ProbeLadderResult> {
  const cap = opts.maxTokens ?? PROBE_CAP_TOKENS_DEFAULT;
  const steps = PROBE_LADDER_TOKENS.filter((t) => t <= cap);
  if (steps.length === 0) {
    throw new Error(
      `maxTokens ${cap} is below the first ladder step ${PROBE_LADDER_TOKENS[0]}`,
    );
  }
  let lowerBound: number | null = null;
  const stepResults: ProbeStepResult[] = [];
  for (const size of steps) {
    const marker = randomProbeMarker();
    const prompt = buildProbePrompt(size, marker);
    const estimated = estimateProbeTokens(prompt);
    let outcome: ProbeStepCall;
    try {
      outcome = await opts.chat(prompt);
    } catch (e) {
      outcome = {
        ok: false,
        latencyMs: 0,
        error: e instanceof Error ? e.message : String(e),
      };
    }
    if (outcome.ok) {
      const markerReturned = (outcome.text ?? '').includes(marker);
      stepResults.push({
        sizeTokens: size,
        estimatedTokens: estimated,
        ok: true,
        markerReturned,
        ...(outcome.fromReasoning ? { fromReasoning: true } : {}),
        latencyMs: outcome.latencyMs,
        ...(!markerReturned
          ? { replyPreview: (outcome.text ?? '').slice(0, PROBE_REPLY_PREVIEW_CHARS) }
          : {}),
      });
      if (!markerReturned) {
        // The prompt may have been silently truncated: the step proves
        // nothing, and no lower bound is claimed from it.
        return {
          conclusion: 'inconclusive',
          reason: 'marker-not-returned',
          lowerBoundTokens: lowerBound,
          capTokens: cap,
          steps: stepResults,
        };
      }
      lowerBound = size;
      continue;
    }
    const errText = truncateError(outcome.error);
    stepResults.push({
      sizeTokens: size,
      estimatedTokens: estimated,
      ok: false,
      markerReturned: null,
      latencyMs: outcome.latencyMs,
      httpStatus: outcome.httpStatus,
      error: errText,
    });
    if (isRateLimitedOutcome(outcome)) {
      return {
        conclusion: 'rate-limited',
        reason: outcome.httpStatus === 429 ? 'http-429' : 'rate-limit-text',
        lowerBoundTokens: lowerBound,
        capTokens: cap,
        steps: stepResults,
        stopPlatform: true,
      };
    }
    if (isTimeoutOutcome(outcome)) {
      return {
        conclusion: 'inconclusive',
        reason: 'timeout',
        lowerBoundTokens: lowerBound,
        capTokens: cap,
        errorText: errText,
        steps: stepResults,
      };
    }
    const finding = classifyFailedStep(outcome.error, estimated, lowerBound != null);
    if (finding) {
      return {
        conclusion: 'window',
        window: finding.window,
        source: finding.source,
        lowerBoundTokens: lowerBound,
        capTokens: cap,
        refusedSizeTokens: estimated,
        errorText: errText,
        fullErrorText: outcome.error,
        steps: stepResults,
      };
    }
    return {
      conclusion: 'inconclusive',
      reason: 'no-window-info',
      lowerBoundTokens: lowerBound,
      capTokens: cap,
      errorText: errText,
      steps: stepResults,
    };
  }
  return {
    conclusion: 'above-cap',
    lowerBoundTokens: lowerBound,
    capTokens: cap,
    steps: stepResults,
  };
}

// ── Production transport (mirrors model-probe.ts probeChat) ────────────────

interface ProbeKeyRow {
  id: number;
  platform: string;
  label: string | null;
  encrypted_key: string | null;
  iv: string | null;
  auth_tag: string | null;
  enabled: number;
  base_url: string | null;
  proxy_encrypted: string | null;
  proxy_iv: string | null;
  proxy_auth_tag: string | null;
}

/** Narrow status extraction from an adapter error message ("API error 429",
 * "HTTP 429", "status 429"). The rate-limit text regex is the backstop when
 * no status survives. */
function statusFromErrorMessage(message: string | undefined): number | undefined {
  if (!message) return undefined;
  const m = message.match(/(?:API error|HTTP|status)\s+(\d{3})\b/i);
  if (!m) return undefined;
  const status = Number(m[1]);
  return Number.isFinite(status) ? status : undefined;
}

/** One ladder-step chat call against (platform, modelId) via its adapter. */
async function defaultCallModel(
  platform: string,
  modelId: string,
  modelDbId: number,
  prompt: string,
): Promise<ProbeStepCall> {
  const db = getDb();
  const modelRow = db.prepare(
    'SELECT key_id FROM models WHERE id = ?',
  ).get(modelDbId) as { key_id: number | null } | undefined;
  const keyId = modelRow?.key_id ?? null;
  let keyRow: ProbeKeyRow | undefined;
  if (keyId != null) {
    keyRow = db.prepare(
      'SELECT * FROM api_keys WHERE id = ? AND enabled = 1',
    ).get(keyId) as ProbeKeyRow | undefined;
  }
  if (!keyRow) {
    keyRow = db.prepare(
      'SELECT * FROM api_keys WHERE platform = ? AND enabled = 1 ORDER BY id LIMIT 1',
    ).get(platform) as ProbeKeyRow | undefined;
  }
  if (!keyRow) {
    return { ok: false, latencyMs: 0, error: 'no enabled key' };
  }
  if (!keyRow.encrypted_key || !keyRow.iv || !keyRow.auth_tag) {
    return { ok: false, latencyMs: 0, error: 'key cannot be decrypted' };
  }
  const provider = resolveProvider(platform as never, keyRow.base_url ?? undefined);
  if (!provider) {
    return { ok: false, latencyMs: 0, error: `provider ${platform} not registered` };
  }
  const started = Date.now();
  try {
    const apiKey = decrypt(keyRow.encrypted_key, keyRow.iv, keyRow.auth_tag);
    const response = await withModelEgress(getModelEgress(db, modelDbId), () =>
      withKeyProxy(decryptProxyUrl(keyRow), () =>
        provider.chatCompletion(
          apiKey,
          [{ role: 'user', content: prompt }],
          modelId,
          { max_tokens: PROBE_MARKER_MAX_TOKENS, timeoutMs: 60 * 1000 } as never,
          {
            platform: platform as never,
            keyId: keyRow!.id,
            quotaPoolKey: inferQuotaPoolKey(platform as never, null),
            endpoint: 'chat',
            origin: 'probe',
          } as never,
        ),
      ),
    ) as ChatCompletionResponse;
    const choice = response?.choices?.[0];
    const content = typeof choice?.message?.content === 'string' ? choice.message.content : '';
    const reasoning =
      typeof (choice?.message as { reasoning_content?: unknown } | undefined)?.reasoning_content === 'string'
        ? (choice!.message as { reasoning_content: string }).reasoning_content
        : '';
    const fromReasoning = content === '' && reasoning !== '';
    return {
      ok: true,
      latencyMs: Date.now() - started,
      text: fromReasoning ? reasoning : content,
      ...(fromReasoning ? { fromReasoning: true } : {}),
    };
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    return {
      ok: false,
      latencyMs: Date.now() - started,
      httpStatus: statusFromErrorMessage(message),
      error: message,
    };
  }
}

// ── The run ────────────────────────────────────────────────────────────────

export interface ProbeRequestedModel {
  platform: string;
  modelId: string;
}

export type ProbeSkipReason =
  | 'not-in-catalog'
  | 'known-window'
  | 'non-chat-kind'
  | 'paid-pricing'
  | 'platform-rate-limited';

export interface ProbeModelResult {
  platform: string;
  modelId: string;
  status: 'probed' | 'skipped';
  skipReason?: ProbeSkipReason;
  knownWindow?: number | null;
  modelDbId?: number;
  conclusion?: ProbeLadderConclusion;
  window?: number;
  source?: ProbeWindowSource;
  reason?: string;
  lowerBoundTokens?: number | null;
  refusedSizeTokens?: number;
  errorText?: string;
  steps?: ProbeStepResult[];
  /** Value written (real run only). */
  written?: number | null;
  /** Value that would be written (dry run only). */
  wouldWrite?: number | null;
  /** A concluded window was not written because the row already had one. */
  writeSkipped?: 'known-window';
}

export interface ProbeRunResult {
  dryRun: boolean;
  maxTokens: number;
  force: boolean;
  models: ProbeModelResult[];
  probed: number;
  skipped: number;
  written: number;
  /**
   * Upper bound on input tokens the run could send: the sum, over every
   * model actually probed, of the ladder rungs at or under maxTokens.
   * The ladder stops at the first rejection, so a real run normally
   * spends far less; this is the worst case the operator approves when
   * they turn dryRun off. Rows with NULL pricing fail open (upstream
   * has no free/paid predicate), so this number — not a price column —
   * is the cost control: read it on the dry run before approving a
   * real one.
   */
  estimatedMaxInputTokens: number;
}

interface CatalogProbeRow {
  id: number;
  context_window: number | null;
  paid_input_per_m: number | null;
  paid_output_per_m: number | null;
}

/**
 * Probe the requested models in order, one ladder at a time. A failure
 * in one model is recorded and never aborts the run. In a real run each
 * concluded window is written as soon as its ladder finishes; a dry run
 * writes nothing and reports what would be written — but a dry run
 * makes exactly the same chat calls as a real run, so it costs the
 * same: the estimate is the cost of the dry run itself, not only of
 * the run it previews. At most PROBE_MAX_MODELS_PER_RUN models per
 * call (enforced here, not only at the route: a direct service caller
 * must not bypass it); the worst-case input spend is that cap times
 * the ladder ceiling (10 × 491,520 ≈ 4.9M tokens at the default cap).
 */
export const PROBE_MAX_MODELS_PER_RUN = 10;

export async function runContextWindowProbe(opts: {
  dryRun: boolean;
  models: ProbeRequestedModel[];
  maxTokens?: number;
  force?: boolean;
  callModel?: (
    platform: string,
    modelId: string,
    modelDbId: number,
    prompt: string,
  ) => Promise<ProbeStepCall>;
}): Promise<ProbeRunResult> {
  const { dryRun } = opts;
  const maxTokens = opts.maxTokens ?? PROBE_CAP_TOKENS_DEFAULT;
  const force = opts.force ?? false;
  if (
    !PROBE_LADDER_TOKENS.some((t) => t <= maxTokens) ||
    !Number.isInteger(maxTokens) ||
    maxTokens <= 0
  ) {
    throw new Error(
      `maxTokens ${maxTokens} is below the first ladder step ${PROBE_LADDER_TOKENS[0]}`,
    );
  }
  const db = getDb();

  // Case-normalize the request up front: the catalog lookup is
  // case-insensitive (LOWER() below), the dedup key and the
  // rate-limited set are lower-cased too, so "NVIDIA" cannot slip past
  // the not-in-catalog check, dodge dedup, or evade a platform stop.
  // Results echo the row's stored (canonical) platform/model_id, not
  // the request's spelling.
  const seen = new Set<string>();
  const requested: ProbeRequestedModel[] = [];
  for (const m of opts.models) {
    const key = `${m.platform.trim().toLowerCase()}||${m.modelId.trim().toLowerCase()}`;
    if (seen.has(key)) continue;
    seen.add(key);
    requested.push({ platform: m.platform.trim(), modelId: m.modelId.trim() });
  }
  // The cap counts distinct models, not raw request entries: 11
  // entries that dedup to 10 unique models are a legal run.
  if (requested.length > PROBE_MAX_MODELS_PER_RUN) {
    throw new Error(
      `at most ${PROBE_MAX_MODELS_PER_RUN} models per probe run, got ${requested.length}`,
    );
  }

  const callModel =
    opts.callModel ?? defaultCallModel;
  const rateLimited = new Set<string>();
  const results: ProbeModelResult[] = [];
  let written = 0;
  let estimatedMaxInputTokens = 0;
  // The ladder spends at most the sum of its rungs on one model; that
  // per-model ceiling is the run's cost estimate (see ProbeRunResult).
  const ladderCeilingTokens = PROBE_LADDER_TOKENS.filter((t) => t <= maxTokens)
    .reduce((sum, t) => sum + t, 0);

  for (const m of requested) {
    const platformKey = m.platform.toLowerCase();
    // Look the row up first, before any skip: every result echoes the
    // row's stored (canonical) spelling, including the
    // platform-rate-limited skip, which the old order reported with
    // the request's spelling. Catalog rows only (endpoint_scope =
    // ''): a custom-endpoint copy sharing (platform, model_id) must
    // not shadow the catalog row the probe is meant to measure.
    const row = db.prepare(
      `SELECT id, platform, model_id, context_window, paid_input_per_m, paid_output_per_m FROM models
       WHERE LOWER(platform) = ? AND LOWER(model_id) = ? AND endpoint_scope = '' AND enabled = 1 ORDER BY id LIMIT 1`,
    ).get(platformKey, m.modelId.toLowerCase()) as unknown as (CatalogProbeRow & { platform: string; model_id: string }) | undefined;
    const platform = row?.platform ?? m.platform;
    const modelId = row?.model_id ?? m.modelId;
    if (rateLimited.has(platformKey)) {
      results.push({
        platform,
        modelId,
        status: 'skipped',
        skipReason: 'platform-rate-limited',
      });
      continue;
    }
    if (!row) {
      results.push({
        platform: m.platform,
        modelId: m.modelId,
        status: 'skipped',
        skipReason: 'not-in-catalog',
      });
      continue;
    }
    // Echo the stored canonical spelling from here on.
    const modelDbId = Number(row.id);
    const storedWindow = row.context_window == null ? null : Number(row.context_window);
    // Upstream has no models.kind column (OpenLLM's kind gate, PR #326,
    // was never ported). The equivalent non-chat signals are the
    // specialist-task registry and the toolcall-decision ids.
    if (specialistTask(modelId, platform) != null || isToolcallDecision(platform, modelId)) {
      results.push({
        platform,
        modelId,
        status: 'skipped',
        skipReason: 'non-chat-kind',
        modelDbId,
      });
      continue;
    }
    // Explicitly priced rows only: NULL prices fail open (upstream has no
    // free/paid predicate; a positive price is the only explicit signal).
    if ((row.paid_input_per_m ?? 0) > 0 || (row.paid_output_per_m ?? 0) > 0) {
      results.push({
        platform,
        modelId,
        status: 'skipped',
        skipReason: 'paid-pricing',
        modelDbId,
      });
      continue;
    }
    if (storedWindow != null && !force) {
      results.push({
        platform,
        modelId,
        status: 'skipped',
        skipReason: 'known-window',
        knownWindow: storedWindow,
        modelDbId,
      });
      continue;
    }
    estimatedMaxInputTokens += ladderCeilingTokens;
    const ladder = await probeModelLadder({
      platform,
      modelId,
      maxTokens,
      chat: (prompt) => callModel(platform, modelId, modelDbId, prompt),
    });
    if (ladder.stopPlatform) rateLimited.add(platformKey);
    const base: ProbeModelResult = {
      platform,
      modelId,
      status: 'probed',
      modelDbId,
      conclusion: ladder.conclusion,
      ...(ladder.window !== undefined ? { window: ladder.window } : {}),
      ...(ladder.source ? { source: ladder.source } : {}),
      ...(ladder.reason ? { reason: ladder.reason } : {}),
      lowerBoundTokens: ladder.lowerBoundTokens,
      ...(ladder.refusedSizeTokens !== undefined
        ? { refusedSizeTokens: ladder.refusedSizeTokens }
        : {}),
      ...(ladder.errorText ? { errorText: ladder.errorText } : {}),
      steps: ladder.steps,
    };
    if (ladder.conclusion === 'window' && ladder.window !== undefined) {
      if (dryRun) {
        // A dry run must prefigure the real run exactly: a force-probed
        // known row is never written for real, so it must not report
        // wouldWrite either — it reports writeSkipped, like the real
        // run does.
        if (storedWindow == null) {
          base.wouldWrite = ladder.window;
        } else {
          base.writeSkipped = 'known-window';
        }
      } else if (storedWindow == null) {
        // Write from the ladder's full error text, not the truncated
        // report copy: re-parsing the truncated text could lose an exact
        // value past the cut and fall back to a larger 0.9x
        // approximation (wrong direction — above the real window).
        // Re-parsing the same full text reproduces the ladder's
        // conclusion exactly, still guarded by learn's own
        // only-more-conservative rule.
        const wrote = learnContextWindowFromError(
          modelDbId,
          { message: ladder.fullErrorText ?? ladder.errorText },
          ladder.refusedSizeTokens,
        );
        // Only set `written` when a row actually changed: a null would
        // serialise as "written": null, which reads as a write that
        // produced nothing (learn's guard kept the row, e.g. a lower
        // stored window already holds).
        if (wrote != null) {
          base.written = wrote;
          written++;
        }
      } else {
        // Control override (force) probed a known row: the ladder ran,
        // but a stored value is never overwritten, whatever it says.
        base.writeSkipped = 'known-window';
      }
    }
    results.push(base);
  }

  return {
    dryRun,
    maxTokens,
    force,
    models: results,
    probed: results.filter((r) => r.status === 'probed').length,
    skipped: results.filter((r) => r.status === 'skipped').length,
    written,
    estimatedMaxInputTokens,
  };
}

import { OpenAICompatProvider } from '../providers/openai-compat.js';
import type { QuotaObservationContext } from './provider-quota.js';
import { isAbortLikeError } from '../lib/error-classify.js';
import type { ChatCompletionResponse, ChatMessage, ChatToolDefinition } from '@freellmapi/shared/types.js';

// ── Model discovery on a user's own custom endpoint (#488) ──────────────────
//
// Relay services add and drop models weekly, so registering them by hand from a
// `curl .../v1/models | jq` goes stale immediately. This asks the operator's
// OWN endpoint, with the operator's OWN key, what it currently serves.
//
// Scope: this reads one user-configured base_url. It does not read, refresh or
// publish the provider catalog — nothing here touches catalog sync.
//
// Everything in here assumes the upstream is hostile-by-accident: relays are
// wildly inconsistent about the /models envelope, some answer HTML, and a
// misconfigured base_url can point at something that streams forever. So: cap
// the body, cap the list, accept every envelope we've actually seen, and turn
// any surprise into a clean error instead of a 500.

/** Hard cap on the catalog body we will read (#488, #1975). Raised default to
 *  10 MB to accommodate extensive local model listings (Ollama, vLLM, local gateways),
 *  configurable via CUSTOM_MODEL_CATALOG_MAX_MB. */
export const DEFAULT_MAX_CATALOG_BYTES = 10 * 1024 * 1024;
export const MAX_CATALOG_BYTES = DEFAULT_MAX_CATALOG_BYTES;

export function getMaxCatalogBytes(): number {
  const envVal = Number(process.env.CUSTOM_MODEL_CATALOG_MAX_MB);
  if (Number.isFinite(envVal) && envVal > 0) {
    return Math.round(envVal * 1024 * 1024);
  }
  return DEFAULT_MAX_CATALOG_BYTES;
}

/** Hard cap on how many ids we hand back — a checkbox list, not a data dump. */
export const MAX_DISCOVERED_MODELS = 500;

/** Ids longer than this are certainly not model ids; skip rather than store. */
const MAX_MODEL_ID_LENGTH = 256;

/** What a discovered model IS, when it discernibly isn't a chat model (#1051).
 *  Absent means "chat as far as anyone can tell" — the field is emitted only
 *  when a non-chat kind is detected, so plain chat rows keep their shape. */
export type DiscoveredModelKind = 'embedding' | 'image' | 'audio' | 'transcription' | 'video';

export interface DiscoveredModel {
  id: string;
  ownedBy: string | null;
  /** Approximate context window in tokens when the upstream advertises one
   *  (OpenRouter's context_length, Ollama's ctx_len, max_model_len, ...). */
  contextWindow?: number;
  /** Human-readable price hint ("free", "$1.25/M in $2/M out") when the
   *  upstream ships one. Token prices are normalized to USD per MILLION
   *  tokens (#685); request/image charges retain their per-unit prices.
   *  Points-priced platforms (POINTS_PRICED_PLATFORMS) keep their own unit
   *  instead: "0.14 pts/M in" is points, never dollars. */
  priceNote?: string;
  /** True when every price component the upstream advertises is zero, or it
   *  plainly says "free", or the platform prices in points (pts aren't
   *  money). Set only alongside priceNote, and the only thing the picker
   *  badges green — the note itself is never pattern-matched. */
  isFree?: boolean;
  /** True when the upstream advertises image input (modalities/vision). */
  vision?: boolean;
  /** Present only when the model is discernibly NOT a chat model (#1051). */
  kind?: DiscoveredModelKind;
  /** Present only when the id names a router/aggregator/decision endpoint
   *  (Phase 6): openrouter/auto, kilo-auto/*, *-fusion, *-switchyard,
   *  *-jev-router, *-pareto-*, *-flint-*, *-decider, *-toolcall.
   *  These answer, but they route or decide rather than chat — the
   *  automatic pass skips them (autoRegistrable counts them separately) so
   *  they never mix into ordinary chat models, while the dashboard Fetch
   *  flow still lists them for an explicit pick. */
  router?: boolean;
}

/** Carries the HTTP status the route should answer with, so a relay's 401 stays
 *  a 401 and an unreachable box reads as a gateway problem. */
export class ModelDiscoveryError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = 'ModelDiscoveryError';
    this.status = status;
  }
}

// Envelope keys seen in the wild: OpenAI/most relays use `data`, Ollama and a
// few gateways use `models`, some wrap the list one level deeper.
const LIST_KEYS = ['data', 'models', 'result', 'results', 'items'] as const;
// Id aliases: `id` (OpenAI), `name`/`model` (Ollama), plus the snake/camel and
// slug spellings assorted relays ship.
const ID_KEYS = ['id', 'name', 'model', 'model_id', 'modelId', 'slug'] as const;
const OWNER_KEYS = ['owned_by', 'ownedBy', 'organization', 'owner', 'provider', 'publisher'] as const;
// Context-window spellings seen on OpenAI-style /models (OpenRouter), Ollama
// /api/tags (ctx_len), and assorted relays. Only present on some envelopes;
// absent means "unknown", which the picker renders as nothing.
const CONTEXT_KEYS = ['context_length', 'context_window', 'max_model_len', 'max_context_length', 'max_context_tokens', 'ctx_len', 'contextWindow'] as const;
// Price hint spellings: OpenRouter nests { prompt, completion }, others ship a
// plain string. Absent means "unknown price".
const PRICE_KEYS = ['price', 'pricing'] as const;
const VISION_KEYS = ['vision', 'supports_vision', 'supportsVision', 'image_input', 'multimodal'] as const;
// Modality spellings. OpenRouter keeps the real signal one level down, under
// `architecture`, as an ["text","image"] array AND as a "text+image->text"
// string; flatter relays put an array at the top level.
const MODALITY_KEYS = ['modalities', 'input_modalities', 'inputModalities', 'modality'] as const;
// A modality entry (or a substring of the modality string) that means images.
const VISION_MODALITIES = ['image', 'vision', 'image-input'] as const;
// #1051: some OpenAI-compatible upstreams (SiliconFlow among them) answer
// /v1/models with entries that carry an id and nothing else, so visionOf finds
// no signal at all and a VL model is indistinguishable from a chat one. These
// id markers are the last resort. They are matched per token (the id split on
// non-alphanumerics), never as a substring, so a relay that ships `vllm` in an
// id cannot read as `vl`.
const VISION_ID_MARKERS = ['llava', 'internvl', 'pixtral', 'moondream', 'cogvlm', 'vision'] as const;
// A price hint sits in a chip next to the model id, so a chatty relay must not
// be able to squeeze the id out of the row.
const MAX_PRICE_NOTE_LENGTH = 40;
// Below a cent per unit the figure can only be per-token (OpenRouter quotes
// "0.00000125"); at or above it the relay already quoted per million.
const PER_TOKEN_CEILING = 0.01;

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/** The model array inside whatever envelope this relay chose. Descends at most
 *  one nesting level ({ data: { models: [...] } }) before giving up. */
function findModelArray(payload: unknown, depth = 0): unknown[] | null {
  if (Array.isArray(payload)) return payload;
  const record = asRecord(payload);
  if (!record) return null;
  for (const key of LIST_KEYS) {
    const value = record[key];
    if (Array.isArray(value)) return value;
    if (depth < 1 && asRecord(value)) {
      const nested = findModelArray(value, depth + 1);
      if (nested) return nested;
    }
  }
  return null;
}

function firstString(record: Record<string, unknown>, keys: readonly string[]): string | null {
  for (const key of keys) {
    const value = record[key];
    if (typeof value === 'string' && value.trim().length > 0) return value.trim();
  }
  return null;
}

function firstNumber(record: Record<string, unknown>, keys: readonly string[]): number | undefined {
  for (const key of keys) {
    const value = record[key];
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) return value;
  }
  return undefined;
}

/** A finite nonnegative price, in the unit the upstream advertised. */
function priceValue(raw: unknown): number | null {
  if (typeof raw !== 'number' && typeof raw !== 'string') return null;
  if (typeof raw === 'string' && raw.trim().length === 0) return null;
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0) return null;
  // Number() can round a nonzero string to zero through underflow. Only an
  // explicit decimal zero is evidence of a free price component.
  if (value === 0 && typeof raw === 'string'
    && !/^[+-]?(?:0+(?:\.0*)?|\.0+)(?:e[+-]?\d+)?$/i.test(raw.trim())) return null;
  return value;
}

/** One price component in USD per MILLION tokens, or null when the upstream
 *  did not ship a usable figure. OpenRouter quotes strings ("0.00000125"),
 *  others quote numbers, and a few already quote per-million — so parse
 *  string-or-number and scale by magnitude rather than by source. */
function perMillionTokens(raw: unknown): number | null {
  const value = priceValue(raw);
  if (value === null) return null;
  return value > 0 && value < PER_TOKEN_CEILING ? value * 1_000_000 : value;
}

/** A tidy USD figure: at most four decimals, and no `1.2500000000000002`
 *  float noise from the per-token scaling. */
function formatUsd(value: number): string {
  return `$${Number(value.toFixed(4))}`;
}

/** The same tidy figure in points (pts), for points-priced platforms. */
function formatPts(value: number): string {
  return `${Number(value.toFixed(4))}`;
}

/**
 * Platforms whose /models prices are denominated in points (pts), not USD.
 * AMD's TokenFactory meters usage in points — "Points aren't money and are
 * separate from your credits"
 * (https://amd-aim.github.io/radeon-cloud-docs/models/overview/, Usage rates).
 * A radeon prompt price of 1.4e-7 is 0.14 pts per million tokens, not $0.14 —
 * reading it as USD judged every radeon model paid and kept all 16 out of
 * automatic discovery (Phase 5 probe: 15 paid / 1 non-chat / 0 accepted).
 * Port of OpenLLM #305's points-based pricing exemption: on these platforms
 * a pts rate is never evidence of a paid model. The note keeps the pts unit
 * spelled out, so it can never be read as a USD price.
 */
export const POINTS_PRICED_PLATFORMS: ReadonlySet<string> = new Set(['radeon']);

function capNote(note: string): string {
  return note.length > MAX_PRICE_NOTE_LENGTH
    ? `${note.slice(0, MAX_PRICE_NOTE_LENGTH - 1).trimEnd()}…`
    : note;
}

/** Price hint out of OpenRouter-style `pricing: { prompt, completion }` or a
 *  plain `price: "free"` string, plus the free/not-free verdict the picker
 *  badges on. Anything unrecognizable is left alone — no chip at all.
 *  `platform` matters only for points-priced platforms (see
 *  POINTS_PRICED_PLATFORMS): their numbers are pts, not USD. */
function priceHintOf(record: Record<string, unknown>, platform?: string): { note: string; isFree: boolean } | undefined {
  let hasFreePrice = false;
  let hasUnknownPrice = false;
  for (const key of PRICE_KEYS) {
    const value = record[key];
    if (typeof value === 'string') {
      const text = value.trim();
      if (text.length === 0) { hasUnknownPrice = true; continue; }
      // Only the literal word counts as free — never a pattern over the note,
      // which is how "$10/M in" ends up painted green.
      if (text.toLowerCase() === 'free') { hasFreePrice = true; continue; }
      // A numeric string price on a points-priced platform is pts, not USD
      // (same exemption as the pricing object below, review round 2 P3-1).
      // A non-numeric string keeps the existing behavior: it is a price
      // note the parser cannot value, not evidence either way.
      if (platform !== undefined && POINTS_PRICED_PLATFORMS.has(platform)) {
        const numeric = Number(text);
        if (Number.isFinite(numeric) && numeric >= 0) return { note: `${text} pts`, isFree: true };
      }
      return { note: capNote(text), isFree: false };
    }
    const pricing = asRecord(value);
    if (!pricing) {
      if (value !== undefined) hasUnknownPrice = true;
      continue;
    }
    // Points-priced platforms: the numbers are pts per token, not USD, so
    // they are never evidence of a paid model. Report the pts rate with its
    // unit and judge free; no usable pts figures is unknown, not free.
    if (platform !== undefined && POINTS_PRICED_PLATFORMS.has(platform)) {
      const promptPts = perMillionTokens(pricing.prompt);
      const completionPts = perMillionTokens(pricing.completion);
      const requestPts = priceValue(pricing.request);
      const imagePts = priceValue(pricing.image);
      const ptsParts: string[] = [];
      if (promptPts) ptsParts.push(`${formatPts(promptPts)} pts/M in`);
      if (completionPts) ptsParts.push(`${formatPts(completionPts)} pts/M out`);
      // Request and image charges are per unit, never per million tokens —
      // same rule as the USD branch below.
      if (requestPts) ptsParts.push(`${formatPts(requestPts)} pts/request`);
      if (imagePts) ptsParts.push(`${formatPts(imagePts)} pts/image`);
      if (ptsParts.length > 0) return { note: capNote(ptsParts.join(' ')), isFree: true };
      // Mirror the USD branch: every advertised component explicitly zero
      // is free, not unknown — but record the verdict and let the final
      // hasFreePrice && !hasUnknownPrice decide, so a numeric/boolean
      // `price` key on the same record can still veto it (review round 2
      // P3-1). (A null component is not a zero — same rule.)
      if (promptPts === 0 && completionPts === 0 && Object.values(pricing).every(raw => priceValue(raw) === 0)) {
        hasFreePrice = true;
        continue;
      }
      hasUnknownPrice = true;
      continue;
    }
    const prompt = perMillionTokens(pricing.prompt);
    const completion = perMillionTokens(pricing.completion);
    const request = priceValue(pricing.request);
    const image = priceValue(pricing.image);
    const parts: string[] = [];
    if (prompt) parts.push(`${formatUsd(prompt)}/M in`);
    if (completion) parts.push(`${formatUsd(completion)}/M out`);
    // Request and image charges are per unit, never per million tokens.
    if (request) parts.push(`$${request}/request`);
    if (image) parts.push(`$${image}/image`);
    if (parts.length > 0) return { note: capNote(parts.join(' ')), isFree: false };

    // Missing or invalid token prices are unknown, not zero. Any additional
    // advertised component must also be explicitly zero before claiming free.
    if (prompt === 0 && completion === 0 && Object.values(pricing).every(raw => priceValue(raw) === 0)) {
      hasFreePrice = true;
    } else {
      hasUnknownPrice = true;
    }
  }
  return hasFreePrice && !hasUnknownPrice ? { note: 'free', isFree: true } : undefined;
}

/** Image input out of a modality array (["text", "image"]) or a modality
 *  string ("text+image->text", where only the input side counts). */
function modalityVision(record: Record<string, unknown>): boolean | undefined {
  for (const key of MODALITY_KEYS) {
    const value = record[key];
    if (Array.isArray(value)) {
      return value.some(m => (VISION_MODALITIES as readonly string[]).includes(String(m).toLowerCase()));
    }
    if (typeof value === 'string' && value.trim().length > 0) {
      const input = value.toLowerCase().split('->')[0];
      return VISION_MODALITIES.some(modality => input.includes(modality));
    }
  }
  return undefined;
}

/** Vision support: a boolean `vision`/`multimodal` flag, an OpenAI-style
 *  `modalities: ["text", "image"]`, or OpenRouter's `architecture` object one
 *  level down. Absent is "unknown" (no badge). */
function visionOf(record: Record<string, unknown>): boolean | undefined {
  for (const key of VISION_KEYS) {
    const value = record[key];
    if (typeof value === 'boolean') return value;
  }
  const top = modalityVision(record);
  if (top !== undefined) return top;
  const architecture = asRecord(record['architecture']);
  return architecture ? modalityVision(architecture) : undefined;
}

/** Vision read off the model id, for upstreams that advertise no modality
 *  metadata whatsoever (#1051). Returns true or undefined and never false: a
 *  missing marker is not evidence that a model lacks vision, and a false here
 *  would stamp `vision: false` onto every bare `{ id }` entry. */
function visionFromId(id: string): true | undefined {
  for (const token of id.toLowerCase().split(/[^a-z0-9]+/)) {
    // `vl`/`vlm` plus the version digits some ids carry (`vl2`), anchored to a
    // whole token so `vllm` and `vlab` stay out.
    if (/^vlm?\d*$/.test(token)) return true;
    if (VISION_ID_MARKERS.some(marker => token.includes(marker))) return true;
  }
  return undefined;
}

// #1051, the non-vision half: an upstream that answers with bare ids gives us
// no `object`/`type` to read (SiliconFlow ships none at all), so a diffusion,
// whisper or video model registers as a chat model and then 404s forever. The
// id is the only signal left. Same rules as VISION_ID_MARKERS: matched per
// token (the id split on non-alphanumerics), never as a raw substring, so
// `sdk`, `tootsie` or `pastta` can't smuggle a kind in. Chat is the default —
// classifyModelId returns undefined unless a marker is unambiguous, because a
// wrong "media" verdict makes a working chat model unreachable, which is worse
// than the status quo.
const KIND_ID_MARKERS: ReadonlyArray<readonly [DiscoveredModelKind, RegExp]> = [
  // Embedding first: "embedding" ids sometimes also carry family tokens.
  // `embed` with any tail covers embedqa (NV-EmbedQA), embedder and friends;
  // `retriev*` covers retrieval models (NeMo Retriever), a trailing `clip`
  // covers CLIP-style vision-embedding models (NV-CLIP) without reading
  // `clip` out of `eclipse`, and `gliner*` covers GLiNER PII/NER models.
  ['embedding', /^embed\w*$/],
  ['embedding', /^(bge|gte|e5|minilm|mpnet|text2vec|embeddinggemma)$/],
  ['embedding', /retriev/],
  ['embedding', /clip$/],
  ['embedding', /^gliner\d*$/],
  // Speech-to-text families. `asr`/`stt` also appear glued to a brand token
  // ("XingChenASR"), which the per-token split never yields as a bare word.
  ['transcription', /^whisper$/],
  ['transcription', /^(asr|stt)$/],
  ['transcription', /asr$/],
  ['transcription', /stt$/],
  ['transcription', /^transcri(be|ption)$/],
  ['transcription', /^sensevoice(small|large)?$/],
  ['transcription', /^voxtral$/],
  // Text-to-speech families. `tts` is often glued to a brand ("IndexTTS2").
  ['audio', /^tts$/],
  ['audio', /tts\d*$/],
  ['audio', /^cosyvoice\d*$/],
  ['audio', /^(kokoro|chatterbox|csm|higgsaudio(v\d+)?)$/],
  // Video generation families only (Phase 6 review P2-2): Wan2.2's own tokens
  // (`wan2`, `t2v`, `i2v`) plus named generation families (HunyuanVideo,
  // CogVideo). A bare `video` token used to count, but video-UNDERSTANDING
  // chat models carry it too (VideoLLaMA3, InternVideo2-Chat) and were
  // wrongly excluded as media — a wrong "video" verdict hides a working chat
  // model, which is worse than a missed generation model (chat is the
  // default; it 404s once and retires). Brand names (Sora, Kling, ...) live
  // in the brand tier below so a modality word beats them
  // ("kling-image-3" is an image model).
  ['video', /^wan\d*$/],
  ['video', /^[ti]2v$/],
  ['video', /^hunyuanvideo$/],
  ['video', /^cogvideo\w*$/],
  ['video', /^videogen\w*$/],
  ['video', /^video[-_]?gen\w*$/],
  // Image generation: diffusion/SD/FLUX/DALL-E/Kolors families. `sd` only as a
  // whole token with optional xl/digits (sd3, sdxl, sd35) so `sdk` stays out.
  ['image', /^diffusion$/],
  ['image', /^sd(xl)?\d*$/],
  ['image', /^flux$/],
  ['image', /^dall-?e?\d*$/],
  ['image', /^dalle\d*$/],
  ['image', /^kolors$/],
  ['image', /^imagen\d*$/],
  ['image', /^photomaker(v\d+)?$/],
];

// Weaker evidence, tried only when no marker above matched ANY token of the id.
// First the bare `image` word (gpt-5-image-mini, agnes-image-2.7): it must not
// beat a `video` token later in the same id ("minimax-...-image-to-video").
// Then brand names with no modality word at all. A brand that ships both image
// and video models (Luma: Photon / Ray) is left out, and a modality word beats
// a brand ("kling-image-3" is an image model).
const KIND_ID_WORD_MARKERS: ReadonlyArray<readonly [DiscoveredModelKind, RegExp]> = [
  ['image', /^images?$/],
];
const KIND_ID_BRAND_MARKERS: ReadonlyArray<readonly [DiscoveredModelKind, RegExp]> = [
  ['video', /^kling\d*$/],
  ['video', /^seedance\d*$/],
  ['video', /^sora\d*$/],
  ['video', /^veo\d*$/],
  ['video', /^pika\d*$/],
  ['video', /^hailuo\d*$/],
  ['video', /^runway$/],
  // Phase 6 generation families upstream's brand tier lacks; same tier, so a
  // modality word still beats the brand ("mochi-image" would be image).
  ['video', /^(mochi|vidu|ltx)\d*$/],
  ['image', /^seedream\d*$/],
  ['image', /^midjourney$/],
  ['image', /^ideogram\d*$/],
  ['image', /^recraft\d*$/],
  ['image', /^bria$/],
  ['image', /^banana$/],
];
const KIND_ID_MARKER_TIERS = [KIND_ID_MARKERS, KIND_ID_WORD_MARKERS, KIND_ID_BRAND_MARKERS] as const;

// Upstream type metadata beats the id when it exists: a few relays ship a
// `type`/`task`/`object` per entry ("embedding", "text-to-image", ...). OpenAI's
// own `object: "model"` says nothing and maps to undefined here.
const KIND_METADATA_KEYS = ['type', 'task', 'object', 'model_type', 'modelType'] as const;
const KIND_METADATA_VALUES: ReadonlyArray<readonly [DiscoveredModelKind, RegExp]> = [
  ['embedding', /embedding/],
  ['transcription', /(speech-?to-?text|transcri|asr\b|\bstt\b)/],
  ['audio', /(text-?to-?speech|\btts\b|speech-?synthesis|^audio$)/],
  ['video', /video/],
  ['image', /(text-?to-?image|image-?generation|diffusion|^images?$)/],
];

/** Image-editing models name the task, not a family: "Qwen-Image-Edit"
 *  ships no type metadata, and neither token alone is a marker ('image'
 *  is a VL input word, 'edit' is generic) — the pair is the signal. */
function isImageEditId(id: string): boolean {
  return /(^|[^a-z0-9])image[-_]?edit([^a-z0-9]|$)/.test(id.toLowerCase());
}

/** The model's kind read off its id, for upstreams that advertise no usable
 *  type metadata (#1051). Returns a kind or undefined and never 'chat': absence
 *  of a marker is not evidence of anything, and chat stays the default. */
export function classifyModelId(id: string): DiscoveredModelKind | undefined {
  const lower = id.toLowerCase();
  // Whole-id task pairs, matched before the per-token loop: image-edit
  // (above), and image/text-to-video generation — the bare `image` word
  // tier must not read "minimax-...-image-to-video" as an image model,
  // and a bare `video` token stays unmarked so video-understanding chat
  // models (VideoLLaMA3) are not excluded as media (Phase 6).
  if (isImageEditId(id)) return 'image';
  if (/(^|[^a-z0-9])(image|text)[-_]?to[-_]?video([^a-z0-9]|$)/.test(lower)) return 'video';
  const tokens = lower.split(/[^a-z0-9]+/);
  for (const markers of KIND_ID_MARKER_TIERS) {
    for (const token of tokens) {
      for (const [kind, pattern] of markers) {
        if (pattern.test(token)) return kind;
      }
    }
  }
  return undefined;
}

// Router/aggregator/decision endpoints (Phase 6): ids that route, aggregate
// or decide rather than answer as an ordinary chat model — `openrouter/auto`,
// `kilo-auto/*`, `*/fusion`, `*/pareto-*`, `*/switchyard`, `*/jev-router`,
// `*/flint-*` (Recursive's routing model), `*/decider`, `*/toolcall`,
// `openrouter/free` (the Free Models Router: it picks a random free model
// per request), `*/decision-*` (NVIDIA's decision models answer with
// probabilities, not text).
//
// Matching is positional, not bare-substring (Phase 6 review P1-1/P1-2/P2-1):
// a router token can also be an ordinary word in a chat model's name
// (`some-org/auto-chat` is a chat model, `openrouter/auto` is a router):
//  - `decider`/`decision` match in ANY position: a model whose name carries
//    either is a judge/decision endpoint, never a chat model;
//  - `openrouter/free` is an exact id: `:free`-suffixed models are real chat
//    models, only the bare `openrouter/free` id is the router;
//  - the other tokens (`auto`, `router`, `fusion`, `pareto`, `switchyard`,
//    `flint*`, `toolcall`) match only as the FIRST or LAST token of the model
//    part, or anywhere in the OWNER part (`kilo-auto/*`), and never when a
//    `chat` token is present (`acme/fusion-7b-chat` stays chat).
// A wrong "router" verdict only keeps the model out of the automatic pass
// (the dashboard Fetch flow still lists it), never out of reach; a wrong
// "chat" verdict registers a router into the chain, so the edge cases err
// toward router (`auto-gpt` still reads as one — no such chat model exists
// in the catalogs we discover from).
const ROUTER_EXACT_IDS: ReadonlySet<string> = new Set(['openrouter/free']);
const ROUTER_ANY_TOKENS: ReadonlyArray<RegExp> = [/^decider$/, /^decision$/];
const ROUTER_EDGE_TOKENS: ReadonlyArray<RegExp> = [
  /^auto$/,
  /^router$/,
  /^fusion$/,
  /^pareto$/,
  /^switchyard$/,
  /^flint\d*$/,
  /^toolcall$/,
];

/** True when the id names a router/aggregator/decision endpoint rather than
 *  an ordinary chat model. See the comment on ROUTER_EXACT_IDS. */
export function isRouterModelId(id: string): boolean {
  const lower = id.toLowerCase();
  if (ROUTER_EXACT_IDS.has(lower)) return true;
  const slash = lower.indexOf('/');
  const owner = slash === -1 ? '' : lower.slice(0, slash);
  const model = slash === -1 ? lower : lower.slice(slash + 1);
  const ownerTokens = owner ? owner.split(/[^a-z0-9]+/).filter(Boolean) : [];
  const modelTokens = model.split(/[^a-z0-9]+/).filter(Boolean);
  // The owner is a router family (`kilo-auto/*`): every model under it routes.
  if (ownerTokens.some(t => ROUTER_EDGE_TOKENS.some(p => p.test(t)))) return true;
  // A judge/decision token anywhere in the model name: never a chat model.
  if (modelTokens.some(t => ROUTER_ANY_TOKENS.some(p => p.test(t)))) return true;
  // A `chat` token is a chat model naming itself, not a router.
  if (modelTokens.includes('chat')) return false;
  if (modelTokens.length === 0) return false;
  const edge = [modelTokens[0]!, modelTokens[modelTokens.length - 1]!];
  return edge.some(t => ROUTER_EDGE_TOKENS.some(p => p.test(t)));
}

/** A vision verdict keeps a model on chat unless its kind is one a chat model
 *  can never be. "LLaVA-NeXT-Video" is a chat model that watches video, and
 *  OpenRouter's gemini-*-image answers on /chat/completions, so vision still
 *  beats video and image (#1051). An embedding, speech-to-text or speech model
 *  that carries a VL token ("Qwen3-VL-Embedding-8B") can only 400 on chat. */
function kindDespiteVision(kind: DiscoveredModelKind | undefined, vision: boolean | undefined): DiscoveredModelKind | undefined {
  if (vision === true && (kind === 'video' || kind === 'image')) return undefined;
  return kind;
}

function kindFromMetadata(record: Record<string, unknown>): DiscoveredModelKind | undefined {
  for (const key of KIND_METADATA_KEYS) {
    const value = record[key];
    if (typeof value !== 'string') continue;
    const normalized = value.trim().toLowerCase();
    if (!normalized || normalized === 'model') continue;
    for (const [kind, pattern] of KIND_METADATA_VALUES) {
      if (pattern.test(normalized)) return kind;
    }
  }
  return undefined;
}

/** True when the upstream says this model outputs decisions, not text
 *  (AMD's Clef/d3/d3-flash: output ["decision"], answered by
 *  POST /v1/systemone with probabilities, not /v1/chat/completions).
 *  A decision endpoint is a router for discovery purposes — it decides
 *  rather than answering as an ordinary chat model — so the automatic pass
 *  skips it while the dashboard Fetch flow still lists it for an explicit
 *  pick. Checked on the metadata, never on the id: no model is hardcoded.
 *  Both shapes are read: a top-level `output` array (what the live radeon
 *  roster carries) and `architecture.output_modalities` (what AMD's API
 *  docs describe). The live roster carries both with identical values;
 *  reading both means the detector works on either shape alone. The
 *  shapes are judged SEPARATELY and OR-ed: if either shape alone says
 *  decision-without-text, the model is a router — a disagreement errs
 *  toward router, because a wrong "chat" verdict is worse than a wrong
 *  "router" verdict (same principle as isRouterModelId's comment).
 *  (kindFromOutput merges the shapes instead, where the text veto is the
 *  correct conservative direction — a wrong media verdict would hide a
 *  working chat model. The two detectors disagree on purpose.)
 *  Known limitation: MinerU2.5-Pro (POST /v1/ocr) carries no metadata
 *  signal at all in the roster — if AMD ever lists it, it needs an id
 *  guard. Bare-string entries carry no metadata either, so the decision
 *  signal cannot travel in them. */
function isDecisionOutput(record: Record<string, unknown>): boolean {
  // Each shape judged on its own, OR-ed (see the comment above).
  for (const raw of [record['output'], asRecord(record['architecture'])?.['output_modalities']]) {
    if (!Array.isArray(raw)) continue;
    const values = raw.map(v => String(v).toLowerCase());
    if (values.includes('decision') && !values.includes('text')) return true;
  }
  return false;
}

/** Output modalities from either shape the upstream sends: a top-level
 *  `output` array or `architecture.output_modalities`. */
function outputModalities(record: Record<string, unknown>): string[] {
  const values: string[] = [];
  for (const raw of [record['output'], asRecord(record['architecture'])?.['output_modalities']]) {
    if (Array.isArray(raw)) for (const v of raw) values.push(String(v).toLowerCase());
  }
  return values;
}

/** Non-chat kind read off the output modalities, for upstreams that
 *  advertise them (radeon: output ["embedding"] on Qwen3-Embedding-8B,
 *  ["audio"] on a TTS endpoint such as OmniVoice). 'text' means chat and
 *  returns undefined; 'decision' is not a kind — it is a router (see
 *  isDecisionOutput). A model outputting text alongside another modality
 *  stays chat: only a text-free output is a kind verdict. */
function kindFromOutput(record: Record<string, unknown>): DiscoveredModelKind | undefined {
  const values = outputModalities(record);
  if (values.length === 0 || values.includes('text')) return undefined;
  if (values.includes('embedding')) return 'embedding';
  if (values.includes('audio')) return 'audio';
  if (values.includes('image')) return 'image';
  if (values.includes('video')) return 'video';
  return undefined;
}

function toDiscovered(entry: unknown, platform?: string): DiscoveredModel | null {
  if (typeof entry === 'string') {
    const id = entry.trim();
    if (!id) return null;
    const bare: DiscoveredModel = { id, ownedBy: null };
    const bareVision = visionFromId(id);
    if (bareVision !== undefined) bare.vision = bareVision;
    // An embedding/speech family outranks the VL token (`Qwen3-VL-Embedding-8B`);
    // see kindDespiteVision. The image-edit pair is exempt from that
    // suppression: it names a task that cannot answer chat, and a VL token
    // alongside it (`...-image-edit-vl`) is image INPUT, not chat ability.
    const bareKind = isImageEditId(id) ? 'image' : kindDespiteVision(classifyModelId(id), bareVision);
    if (bareKind !== undefined) bare.kind = bareKind;
    if (isRouterModelId(id)) bare.router = true;
    return bare;
  }
  const record = asRecord(entry);
  if (!record) return null;
  const id = firstString(record, ID_KEYS);
  if (!id) return null;

  const model: DiscoveredModel = { id, ownedBy: firstString(record, OWNER_KEYS) };
  // Optional detail fields are only set when the upstream actually advertises
  // them, so a minimal `{ data: [{ id }] }` envelope keeps an identical shape.
  const contextWindow = firstNumber(record, CONTEXT_KEYS);
  if (contextWindow !== undefined) model.contextWindow = contextWindow;
  const price = priceHintOf(record, platform);
  if (price !== undefined) {
    model.priceNote = price.note;
    model.isFree = price.isFree;
  }
  // `??` not `||`: an upstream that explicitly says false keeps saying false.
  const vision = visionOf(record) ?? visionFromId(id);
  if (vision !== undefined) model.vision = vision;
  // Metadata wins over the id, then the output modalities (Phase 9), then
  // the id itself. A VL model is a chat model that sees (#1051), but an
  // embedding/speech family that carries a VL token is not: see
  // kindDespiteVision. Two verdicts are exempt from that suppression
  // because they prove the model cannot answer chat regardless of vision
  // INPUT: a text-free output (kindFromOutput — an image-edit model
  // advertises image in AND image out) and the image-edit id pair.
  const metaKind = kindFromMetadata(record);
  const kind = metaKind !== undefined
    ? kindDespiteVision(metaKind, vision)
    : kindFromOutput(record)
      ?? (isImageEditId(id) ? 'image' : kindDespiteVision(classifyModelId(id), vision));
  if (kind !== undefined) model.kind = kind;
  if (isRouterModelId(id) || isDecisionOutput(record)) model.router = true;
  return model;
}

/** Whether this payload carries a model list at all — the difference between
 *  an endpoint that genuinely serves nothing and one whose answer we can't
 *  read (an HTML error page, a login redirect, a bare error object). */
export function hasModelList(payload: unknown): boolean {
  return findModelArray(payload) !== null;
}

/**
 * Model ids out of any /models envelope we recognize, deduped, sorted and
 * capped. Returns an empty list for a payload with no list in it — the caller
 * decides whether that's an error worth surfacing. `platform` is forwarded
 * to price parsing only (points-priced platforms, see
 * POINTS_PRICED_PLATFORMS); a names-only payload carries no pricing, so the
 * Cloudflare search path leaves it out.
 */
export function parseModelCatalog(payload: unknown, platform?: string): DiscoveredModel[] {
  const entries = findModelArray(payload);
  if (!entries) return [];

  const byId = new Map<string, DiscoveredModel>();
  for (const entry of entries) {
    const model = toDiscovered(entry, platform);
    if (!model || model.id.length > MAX_MODEL_ID_LENGTH) continue;
    if (!byId.has(model.id)) byId.set(model.id, model);
  }

  return [...byId.values()]
    .sort((a, b) => a.id.localeCompare(b.id))
    .slice(0, MAX_DISCOVERED_MODELS);
}

/**
 * Read a response body with a hard byte cap. A declared Content-Length over the
 * cap is refused without reading anything; otherwise the stream is abandoned
 * the moment it runs past the cap, so a base_url pointed at something that
 * never stops can't take the process with it.
 */
export async function readCappedBody(res: Response, maxBytes = getMaxCatalogBytes()): Promise<string> {
  const tooLarge = () => new ModelDiscoveryError(
    502, `The endpoint's model list is larger than ${Math.round(maxBytes / 1024)} KB — refusing to read it.`,
  );

  const declared = Number(res.headers?.get?.('content-length') ?? '');
  if (Number.isFinite(declared) && declared > maxBytes) throw tooLarge();

  const body = res.body as ReadableStream<Uint8Array> | null | undefined;
  if (!body || typeof body.getReader !== 'function') {
    const text = await res.text();
    if (Buffer.byteLength(text, 'utf8') > maxBytes) throw tooLarge();
    return text;
  }

  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      total += value.byteLength;
      if (total > maxBytes) throw tooLarge();
      chunks.push(value);
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
  return Buffer.concat(chunks.map(c => Buffer.from(c))).toString('utf8');
}

/** The provider's own error text, when it bothered to send one. */
function upstreamMessage(bodyText: string): string | null {
  try {
    const parsed = JSON.parse(bodyText) as Record<string, unknown>;
    const error = asRecord(parsed.error);
    const detail = [
      typeof error?.message === 'string' ? error.message : null,
      typeof parsed.message === 'string' ? parsed.message : null,
      typeof parsed.detail === 'string' ? parsed.detail : null,
      typeof parsed.error === 'string' ? parsed.error : null,
    ].find(value => typeof value === 'string' && value.trim().length > 0);
    return detail ? detail.trim().slice(0, 300) : null;
  } catch {
    return null;
  }
}

/**
 * Ask a custom OpenAI-compatible endpoint what it serves. Reuses the provider
 * adapter's own catalog fetch (auth header, proxy, timeout, quota bookkeeping)
 * rather than re-implementing an HTTP call here.
 */
export async function discoverEndpointModels(baseUrl: string, apiKey: string): Promise<DiscoveredModel[]> {
  const provider = new OpenAICompatProvider({
    platform: 'custom',
    name: 'Custom (OpenAI-compatible)',
    baseUrl,
    // Discovery is interactive — the operator is watching a spinner — so don't
    // inherit the 120s custom-provider chat timeout.
    timeoutMs: 30_000,
  });
  return discoverProviderModels(provider, apiKey, baseUrl);
}

export interface DiscoverProviderModelsOptions {
  /** Quota context for the /models fetch, so rate-limit observations are
   *  attributed to the key that fetched them instead of landing under key 0. */
  quotaContext?: QuotaObservationContext;
  /** False skips recording quota observations from the /models response.
   *  A dry-run preview must not steer routing: the fetch still happens
   *  (the preview needs the live list), but its rate-limit headers must
   *  not upsert provider_quota_state (Phase 6 review P1-3). Default true. */
  recordQuotaObservations?: boolean;
}

/**
 * The shared half of discovery: GET `${provider}/models` through the adapter
 * and parse whatever envelope comes back. Built-in OpenAI-compatible platforms
 * (#1348) call this with their REGISTERED adapter, so the registry's base URL,
 * extra headers (User-Agent quirks) and auth scheme apply exactly as they do
 * for health checks. `label` only names the endpoint in error messages.
 */
export async function discoverProviderModels(
  provider: OpenAICompatProvider,
  apiKey: string,
  label: string,
  options: DiscoverProviderModelsOptions = {},
): Promise<DiscoveredModel[]> {
  let res: Response;
  try {
    res = await provider.fetchModelCatalog(apiKey, options.quotaContext, {
      recordQuotaObservations: options.recordQuotaObservations,
    });
  } catch (err) {
    const reason = isAbortLikeError(err) ? 'timed out' : ((err as Error)?.message ?? 'unknown error');
    throw new ModelDiscoveryError(502, `Could not reach ${label}/models: ${reason}`);
  }

  const bodyText = await readCappedBody(res);

  if (!res.ok) {
    const detail = upstreamMessage(bodyText);
    if (res.status === 401 || res.status === 403) {
      throw new ModelDiscoveryError(401, `The endpoint rejected the key (HTTP ${res.status})${detail ? `: ${detail}` : ''}`);
    }
    throw new ModelDiscoveryError(502, `${label}/models returned HTTP ${res.status}${detail ? `: ${detail}` : ''}`);
  }

  let payload: unknown;
  try {
    payload = JSON.parse(bodyText);
  } catch {
    throw new ModelDiscoveryError(502, `${label}/models did not return a model list (response was not JSON).`);
  }

  // An endpoint that genuinely serves nothing answers `{"data": []}` and that
  // is a valid (if disappointing) result; an unreadable envelope is an error.
  if (!hasModelList(payload)) {
    throw new ModelDiscoveryError(502, `${label}/models did not return a model list in a format this gateway understands.`);
  }
  return parseModelCatalog(payload, provider.platform);
}

/** Output cap on the probe request. Exported so the test can assert the floor
 *  rather than a magic number. See the call site for why it is not 1 — and
 *  not 4 either: a reasoning model spends its first ~25 tokens thinking and
 *  answers a 4-token ping with an empty reply (#903 follow-up). 64 matches the
 *  background model probe (services/model-probe.ts). */
export const PROBE_MAX_TOKENS = 64;

/** Output cap on the reasoning capability probe. 16 used to be enough for
 *  "63", but a reasoning model burns that budget on hidden reasoning before
 *  any visible text, so "Probe now" reported a reasoning model as
 *  "reasoning: no" (#903 follow-up). Still a rounding error in cost. */
export const REASONING_PROBE_MAX_TOKENS = 256;

/** Result of a capability probe (#874, phase 1). The `ping` latency/sample
 *  fields are unchanged from the original probe; `reasoning` and `toolCalls`
 *  are OPTIONAL additions so a client reading only `{ modelId, latencyMs }`
 *  keeps working (backward compatible). A probe that answers `ping` but then
 *  errors on a capability probe leaves that capability undefined — the caller
 *  only writes `supports_tools` when `toolCalls === true`. */
export interface ProbeCapabilities {
  /** True when the reasoning probe's answer contained the expected token;
   *  false when it answered something else; undefined when the probe errored
   *  or timed out (unknown). */
  reasoning?: boolean;
  /** True when the tool probe returned `finish_reason: 'tool_calls'`; false
   *  when it finished some other way; undefined when the probe errored or
   *  timed out (unknown). */
  toolCalls?: boolean;
}

export interface ProbeEndpointModelResult extends ProbeCapabilities {
  modelId: string;
  latencyMs: number;
  inputTokens: number;
  outputTokens: number;
}

/**
 * Fire one minimal real chat request at a custom endpoint to measure latency
 * and confirm the key works end-to-end ("probe now", #685 follow-up). When the
 * caller already knows which model to probe (a model registered on this
 * endpoint — the one whose bandit stats the sample feeds), it passes
 * `preferredModelId` and the discovery round-trip is skipped entirely; only an
 * endpoint with nothing registered falls back to discovering a model id.
 *
 * Phase 1 (#874): after the `ping` latency probe succeeds, two extra probes
 * fire while the operator is still watching — a deterministic reasoning probe
 * and a tool-call probe. These are best-effort: a capability probe that errors
 * or times out simply leaves that capability flag unset, so a flaky relay can
 * still clear a cooldown and record a success sample from the `ping`. Only a
 * capability probe that returns positive evidence sets its flag.
 *
 * Returns the probed model id, the round-trip latency and the token counts so
 * the caller can write a stats row; throws ModelDiscoveryError with a clean
 * message on any failure (the caller must NOT record a sample then).
 */
export async function probeEndpointModel(
  baseUrl: string,
  apiKey: string,
  preferredModelId?: string | null,
): Promise<ProbeEndpointModelResult> {
  let modelId = preferredModelId?.trim() || null;
  if (!modelId) {
    const discovered = await discoverEndpointModels(baseUrl, apiKey);
    if (discovered.length === 0) {
      throw new ModelDiscoveryError(502, 'The endpoint returned no models to probe.');
    }
    modelId = discovered[0].id;
  }

  const provider = new OpenAICompatProvider({
    platform: 'custom',
    name: 'Custom (OpenAI-compatible)',
    baseUrl,
    // Interactive: the operator is watching, so a bounded timeout beats the
    // 120s custom-provider chat default.
    timeoutMs: 30_000,
  });

  const startedAt = Date.now();
  let response: ChatCompletionResponse;
  try {
    response = await provider.chatCompletion(
      apiKey,
      [{ role: 'user', content: 'ping' }],
      modelId,
      // Not 1: several relays enforce a floor above it and 400 the probe
      // outright ("max_tokens must be greater than 2" on b.ai's
      // deepseek-v4-flash, #903), so a probe that only wanted to measure
      // latency reported the endpoint as broken. 64 clears those floors and
      // the budget a reasoning model spends before any visible text, and
      // still costs a rounding error.
      { max_tokens: PROBE_MAX_TOKENS },
    );
  } catch (err) {
    const reason = isAbortLikeError(err) ? 'timed out' : ((err as Error)?.message ?? 'unknown error');
    throw new ModelDiscoveryError(502, `Probe request to ${modelId} failed: ${reason}`);
  }
  // Stop the clock HERE. `latencyMs` is the endpoint's per-request round trip
  // — it feeds the bandit's speed axis and the operator's toast — so it must
  // measure the ping alone. Reading it after the capability probes below would
  // report the sum of three round trips and make every probed endpoint look
  // roughly three times slower than it is.
  const latencyMs = Date.now() - startedAt;

  // Phase 1 (#874): the ping only proved the key works and the model answers.
  // Fire two extra best-effort probes — reasoning + tool calls — so the
  // operator gets a capability snapshot on the same "probe now" click. Neither
  // can fail the whole probe: the ping's success is the sample-of-record, and a
  // relay that 500s on tools but answers chat still gets its cooldown lifted.
  const capabilities = await probeModelCapabilities(provider, apiKey, modelId).catch(() => {
    // A capability probe that throws (timeout, non-OpenAI error, …) is not a
    // probe failure — the ping already succeeded. Swallow and leave flags unset.
    return {} as ProbeCapabilities;
  });

  return {
    modelId,
    latencyMs,
    inputTokens: response.usage?.prompt_tokens ?? 0,
    outputTokens: response.usage?.completion_tokens ?? 0,
    ...capabilities,
  };
}

// ── Capability probes (#874, phase 1) ─────────────────────────────────────
//
// Two focused probes run after the ping, while the operator is still watching
// the probe spinner. Neither writes a `requests` row — the ping is the
// sample-of-record — and neither can fail the probe: the ping already proved
// the key works, and a relay that 500s on tools but answers chat still deserves
// its cooldown lifted. Only POSITIVE evidence sets a flag (the "only write
// success samples" philosophy), so `supports_tools` is written back to the
// models row only when the tool probe returns `finish_reason: 'tool_calls'`.

/** A deterministic arithmetic probe: the answer is always 63, so a correct
 *  reply is strong evidence the model actually reasons (not that it echoed the
 *  prompt). The `63` substring check tolerates " 63" / "63." / "sixty-three"
 *  misspellings only insofar as the digits appear; we keep it deliberately
 *  loose because relays wrap answers in markdown/formats. */
const REASONING_PROBE_PROMPT = 'What is 9*7? Reply with just the number.';
const REASONING_PROBE_ANSWER_TOKEN = '63';

/** The tool probe's dummy function: an empty-parameter `get_weather`. We send
 *  `tool_choice: 'auto'` (not `'required'`) so the test is "does the model
 *  CHOOSE to call a tool when one is offered" — the same signal the router
 *  relies on when filtering tool-capable models. */
const TOOL_PROBE: ChatToolDefinition = {
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Get the current weather for a city.',
    parameters: {
      type: 'object',
      properties: {
        city: { type: 'string', description: 'The city to get weather for.' },
      },
      required: ['city'],
    },
  },
};

/**
 * Run the reasoning and tool-call capability probes against a model (#874,
 * phase 1). Best-effort: a probe that errors leaves its flag unset rather than
 * throwing — the caller treats "unset" as "unknown" and only writes
 * `supports_tools` on a positive `toolCalls`.
 *
 * Exposed separately so a future caller can run capability probes without the
 * ping (or reuse the probe set under a different transport). The current probe
 * chain calls this from `probeEndpointModel`.
 */
export async function probeModelCapabilities(
  provider: OpenAICompatProvider,
  apiKey: string,
  modelId: string,
): Promise<ProbeCapabilities> {
  // Reasoning probe: a deterministic arithmetic puzzle. A reply containing the
  // expected answer token is counted as "reasons". The budget
  // (REASONING_PROBE_MAX_TOKENS) leaves room for a reasoning model's hidden
  // thinking before it emits "63", so it is not cut off into a false "no".
  // `undefined` is the honest starting value: it means "we did not find out".
  // Only a completed probe may downgrade it to `false`.
  let reasoning: boolean | undefined;
  try {
    const reasoningMessages: ChatMessage[] = [
      { role: 'user', content: REASONING_PROBE_PROMPT },
    ];
    const reasoningRes = await provider.chatCompletion(apiKey, reasoningMessages, modelId, {
      max_tokens: REASONING_PROBE_MAX_TOKENS,
      temperature: 0,
    });
    const text = textOfCompletion(reasoningRes);
    reasoning = text.includes(REASONING_PROBE_ANSWER_TOKEN);
  } catch {
    // An error means "unknown", not "false" — leave it undefined so the caller
    // (and the UI) can tell "the model does not reason" apart from "the probe
    // never got an answer".
    reasoning = undefined;
  }

  // Tool probe: offer a dummy `get_weather` tool with `tool_choice: 'auto'` and
  // inspect `finish_reason`. A `tool_calls` finish is positive evidence the
  // model speaks the OpenAI tool-call protocol; anything else (stop, length,
  // content_filter, …) means "not via this protocol" and leaves the flag false.
  let toolCalls: boolean | undefined;
  try {
    const toolMessages: ChatMessage[] = [
      { role: 'user', content: 'What is the weather in Paris? Use the get_weather tool.' },
    ];
    const toolRes = await provider.chatCompletion(apiKey, toolMessages, modelId, {
      max_tokens: 64,
      temperature: 0,
      tools: [TOOL_PROBE],
      tool_choice: 'auto',
    });
    const finishReason = toolRes.choices?.[0]?.finish_reason;
    toolCalls = finishReason === 'tool_calls';
  } catch {
    // An error means "unknown", not "false" — see the reasoning probe above.
    toolCalls = undefined;
  }

  return { reasoning, toolCalls };
}

/** Pull the assistant's text content out of a chat completion response, robust
 *  to the choice/message/content nesting relays ship. Returns the empty string
 *  when there is no text content (e.g. a pure tool_calls response). */
function textOfCompletion(res: ChatCompletionResponse): string {
  const choice = res.choices?.[0];
  if (!choice) return '';
  const message = choice.message;
  if (!message) return '';
  const content = message.content;
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map(block => (typeof block === 'string' ? block : (block?.text ?? '')))
      .join('');
  }
  return '';
}

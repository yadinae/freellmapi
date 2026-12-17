// Documented context windows (ported from OpenLLM, PRs #304/#329).
//
// Vendor-documented SERVED context windows for models whose upstream
// /models list does not report one (NVIDIA's list is bare; the generic
// builder used to stamp the platform default 8192 as a per-model fact).
// Researched 2026-12-13 / 2026-12-16 from the vendor's own pages; every
// entry carries its source. Table: 87 rows (nvidia 21, google 19,
// anthropic 12, cloudflare 24, aihorde 1, radeon 10), high/medium
// confidence only. Low-confidence rows are deliberately NOT in the table
// (aihorde GGUF quants' base-model windows are worker-set, not served);
// those rows go to the probe plan.
//
// Match is EXACT on (platform, full model id), lower-cased: a served
// window is a property of the platform's deployment, not of the bare
// model name — the same id on another platform may serve a different
// window.
//
// Consumers: the catalog sync fills a missing window from this table
// (and never lets the feed's platform stamp overwrite a documented
// value); the documented-context-window backfill repairs already-stored
// rows. The precedence rule, in order:
//  1. a window learned from a provider error (source 'error-exact' /
//     'error-approx') is a live measurement and is never overwritten
//     by the sync or any backfill;
//  2. a stored window that is neither NULL nor a known platform stamp
//     (isKnownPlatformStamp) may also be a live measurement — source
//     NULL predates provenance tracking, so the value is the only
//     evidence — and is likewise never overwritten. This is the
//     OpenLLM backfill's own rule ("a row already holding any other
//     value is never overwritten — the documented value corrects a
//     missing/wrong value, it does not outrank a live measurement");
//  3. only a gap (NULL) or a known platform stamp is repaired from
//     the documented table, and only when the feed carries no
//     per-model information either (feed NULL or the platform stamp);
//     any other feed value is adapter-reported and wins over the
//     table.
// A row frozen by rule 2 stays frozen until an operator repairs it by
// hand: that is the price of never destroying a measurement without an
// audit trail. An oversized stored value self-heals downward through
// error learning when the endpoint rejects; an undersized one does
// not heal upward (learn never raises a window).
//
// Origin: OpenLLM worker/src/lib/model-capabilities.ts
// (DOCUMENTED_CONTEXT_WINDOWS), copied verbatim 2026-12-17; keep the
// entries in sync with that table when it grows.
//
// Review 2026-12-17 (R1): the aihorde id below ends in a hyphen in the
// live DB too (verified byte-for-byte, not a truncation); radeon
// Hy4-flash 1048320 is confirmed against AMD's own catalog page
// (https://amd-aim.github.io/radeon-cloud-docs/models/overview/).
// pplx-decider-v1.3 keeps the Perplexity-documented 262144 even though
// the NIM H20 profile caps context at 131065 — the table records the
// vendor-documented window; a too-large value is corrected live by
// error learning when the endpoint rejects an oversized prompt.
// Review 2026-12-17 (R2): google has NO stamp in the map below. The
// R1 backfill header listed "google's 32768" as a known stamp, but
// that was wrong: 32768 is a generic value carried by 9 platforms in
// the live DB (aion, airforce, cloudflare, google, mistral, nvidia,
// ovh, sealion, waterfall), and OpenLLM's google rows were NULL, not
// 32768. The two google gemma rows stored at 32768 are therefore NOT
// repaired by the backfill — 32768 may be what Google's API actually
// serves for gemma-4 (the weights support 256K; the served limit may
// be lower), and "repairing" a real served window would cause
// oversized requests to fail. They stay 32768 until an operator
// verifies the served limit.

export interface DocumentedContextWindow {
  platform: string;
  modelId: string;
  /** Served context window in tokens, as the vendor documents it. */
  window: number;
  /** Vendor page stating the window for this exact served model. */
  source: string;
}

export const DOCUMENTED_CONTEXT_WINDOWS: readonly DocumentedContextWindow[] = [
  // nvidia (NIM served values; the 8192s they replace were the platform-default stamp).
  { platform: "nvidia", modelId: "bigcode/starcoder2-15b", window: 16384, source: "https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/sc_15b_16k/-" },
  { platform: "nvidia", modelId: "google/gemma-3-12b-it", window: 131072, source: "https://huggingface.co/google/gemma-3-12b-it" },
  { platform: "nvidia", modelId: "google/gemma-3-4b-it", window: 131072, source: "https://huggingface.co/google/gemma-3-4b-it" },
  { platform: "nvidia", modelId: "minimaxai/minimax-m3.1-flash", window: 1048576, source: "https://docs.api.nvidia.com/nim/reference/minimaxai-minimax-m3-1-flash" },
  { platform: "nvidia", modelId: "mistralai/mistral-large-4-1t-a52b", window: 1048576, source: "https://build.nvidia.com/mistralai/mistral-large-4-1t-a52b/modelcard" },
  { platform: "nvidia", modelId: "moonshotai/kimi-k3.1-pro", window: 1048576, source: "https://docs.api.nvidia.com/nim/reference/moonshotai-kimi-k3_1-pro" },
  { platform: "nvidia", modelId: "nvidia/cosmos-reason2-8b", window: 262144, source: "https://docs.nvidia.com/nim/cosmos/latest/configuration.html" },
  { platform: "nvidia", modelId: "nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1", window: 4096, source: "https://docs.api.nvidia.com/nim/reference/nvidia-llama-3_2-nemoretriever-1b-vlm-embed-v1-infer" },
  { platform: "nvidia", modelId: "nvidia/llama-3.2-nv-embedqa-1b-v1", window: 512, source: "https://docs.api.nvidia.com/nim/reference/nvidia-llama-3_2-nv-embedqa-1b-v1" },
  { platform: "nvidia", modelId: "nvidia/nemotron-3.5-bolt-e4b", window: 65536, source: "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16" },
  { platform: "nvidia", modelId: "nvidia/nemotron-3.5-embed-1b", window: 32768, source: "https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-embed-1b" },
  { platform: "nvidia", modelId: "nvidia/nemotron-3.5-embed-8b", window: 32768, source: "https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-embed-8b" },
  { platform: "nvidia", modelId: "nvidia/nemotron-3.5-super-vl-120b-a12b", window: 1048576, source: "https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-super-vl-120b-a12b" },
  { platform: "nvidia", modelId: "nvidia/nv-embedqa-mistral-7b-v2", window: 512, source: "https://docs.nvidia.com/nim/nemo-retriever/text-embedding/1.8.0/support-matrix.html" },
  { platform: "nvidia", modelId: "nvidia/nvclip", window: 77, source: "https://docs.nvidia.com/nim/nvclip/2.0.0/getting-started.html" },
  // Decision model: Perplexity docs state a 256K window; the NIM H20
  // profile caps context at 131065 — the table records the documented
  // window, and the row is non-chat (kind classification follow-up).
  { platform: "nvidia", modelId: "perplexity-ai/pplx-decider-v1.3", window: 262144, source: "https://docs.perplexity.ai/docs/decisions/decisions" },
  { platform: "nvidia", modelId: "snowflake/arctic-embed-l", window: 512, source: "https://docs.nvidia.com/nim/nemo-retriever/text-embedding/1.8.0/support-matrix.html" },
  { platform: "nvidia", modelId: "stepfun-ai/step-5-preview", window: 1048576, source: "https://docs.api.nvidia.com/nim/reference/stepfun-ai-step-5-preview" },
  { platform: "nvidia", modelId: "thinkingmachines/inkling-2-mini", window: 1048576, source: "https://thinkingmachines.ai/model-card/inkling-2-mini/" },
  { platform: "nvidia", modelId: "thinkingmachines/inkling-2-small", window: 1048576, source: "https://docs.nvidia.com/nim/large-language-models/2.1.4/get-started/advanced/model-specific-deployment-considerations.html" },
  { platform: "nvidia", modelId: "z-ai/glm-5.3-flash", window: 1048576, source: "https://docs.api.nvidia.com/nim/reference/z-ai-glm-5-3-flash" },
  // google (1M across the Flash family; -latest are moving aliases).
  // 2026-12-16: 16 more entries — the 9 Flash rows at 1048576 (each
  // model's own ai.google.dev page, Token limits table), robotics-er-2
  // at 131072 (Google's token-limits table), gemma-4-26b/31b at 262144
  // (gemma.ai model card, 256K; exact 262144 = max_position_embeddings),
  // the two Live API rows at 131072 and the two TTS rows at 8192 (each
  // model's own ai.google.dev page — the four rows previously assumed
  // unverified, corrected by interrogate R1).
  // gemini-2.5-flash / gemini-3.5-flash / gemini-3.7-flash are deprecated
  // upstream (API requests auto-route to a newer Flash), but their
  // documented windows stand.
  { platform: "google", modelId: "gemini-3.1-flash-lite-preview", window: 1048576, source: "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-1-flash-lite" },
  { platform: "google", modelId: "gemini-flash-latest", window: 1048576, source: "https://models.litellm.ai/models/gemini-flash" },
  { platform: "google", modelId: "gemini-flash-lite-latest", window: 1048576, source: "https://models.litellm.ai/models/gemini-flash-lite" },
  { platform: "google", modelId: "gemini-2.5-flash", window: 1048576, source: "https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash" },
  { platform: "google", modelId: "gemini-2.5-flash-lite", window: 1048576, source: "https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash-lite" },
  { platform: "google", modelId: "gemini-3-flash-preview", window: 1048576, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3-flash-preview" },
  { platform: "google", modelId: "gemini-3.1-flash-lite", window: 1048576, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite" },
  { platform: "google", modelId: "gemini-3.5-flash", window: 1048576, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash" },
  { platform: "google", modelId: "gemini-3.5-flash-lite", window: 1048576, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite" },
  { platform: "google", modelId: "gemini-3.6-flash", window: 1048576, source: "https://docs.cloud.google.com/gemini/platform/models/gemini/3-6-flash" },
  { platform: "google", modelId: "gemini-3.7-flash", window: 1048576, source: "https://cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-7-flash" },
  { platform: "google", modelId: "gemini-3.8-flash", window: 1048576, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash" },
  { platform: "google", modelId: "gemini-robotics-er-2-preview", window: 131072, source: "https://cloud.google.com/gemini-enterprise-agent-platform/models/gemini/robotics-er-2" },
  { platform: "google", modelId: "gemma-4-26b-a4b-it", window: 262144, source: "https://gemma.ai/models/gemma-4/model-card/" },
  { platform: "google", modelId: "gemma-4-31b-it", window: 262144, source: "https://gemma.ai/models/gemma-4/model-card/" },
  { platform: "google", modelId: "gemini-3.8-live", window: 131072, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live" },
  { platform: "google", modelId: "gemini-3.8-live-extended-thinking", window: 131072, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live-extended-thinking" },
  { platform: "google", modelId: "gemini-2.5-flash-preview-tts", window: 8192, source: "https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash-preview-tts" },
  { platform: "google", modelId: "gemini-3.1-flash-tts-preview", window: 8192, source: "https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-tts-preview" },
  // anthropic (2026-12-16): vendor docs give 1M for the 5.x and 4.6–4.8
  // models and 200K for Haiku 4.5 / Opus 4.5. The old 200000 platform
  // stamp was right for 2 of 12 and wrong for 10. Caveat: Anthropic's
  // paid-plan chat help page lists Opus 4.8/4.7/4.6 and Sonnet 4.6 at
  // 500K in chat; the gateway routes via the Messages API, where the
  // docs give 1M as the default with no beta header — 1000000 is the
  // backfill value for gateway use.
  { platform: "anthropic", modelId: "claude-opus-5-5", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-sonnet-5-5", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-haiku-5-5", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-opus-5", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-sonnet-5", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-fable-5-2", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-opus-4-8", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-opus-4-7", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-opus-4-6", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-sonnet-4-6", window: 1000000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-haiku-4-5", window: 200000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  { platform: "anthropic", modelId: "claude-opus-4-5", window: 200000, source: "https://platform.claude.com/docs/en/build-with-claude/context-windows" },
  // cloudflare (2026-12-16): CF-served values from each model's own
  // Workers AI doc page (developers.cloudflare.com/workers-ai/models/<slug>/,
  // "Context Window" field). modelId is the full stored id including the
  // @cf/ prefix — documentedContextWindow matches it exactly. The old
  // 131072 platform stamp was false for 7 of the 9 enabled models
  // carrying it; the true values are mostly 128000 or 131000.
  { platform: "cloudflare", modelId: "@cf/aisingapore/gemma-sea-lion-v4-27b-it", window: 128000, source: "https://developers.cloudflare.com/workers-ai/models/gemma-sea-lion-v4-27b-it/" },
  { platform: "cloudflare", modelId: "@cf/google/gemma-4-26b-a4b-it", window: 256000, source: "https://developers.cloudflare.com/workers-ai/models/gemma-4-26b-a4b-it/" },
  { platform: "cloudflare", modelId: "@cf/ibm-granite/granite-4.0-h-micro", window: 131000, source: "https://developers.cloudflare.com/workers-ai/models/granite-4.0-h-micro/" },
  { platform: "cloudflare", modelId: "@cf/meta/llama-3.2-11b-vision-instruct", window: 128000, source: "https://developers.cloudflare.com/workers-ai/models/llama-3.2-11b-vision-instruct/" },
  { platform: "cloudflare", modelId: "@cf/meta/llama-3.3-70b-instruct-fp8-fast", window: 24000, source: "https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/" },
  { platform: "cloudflare", modelId: "@cf/meta/llama-4-scout-17b-16e-instruct", window: 131000, source: "https://developers.cloudflare.com/workers-ai/models/llama-4-scout-17b-16e-instruct/" },
  { platform: "cloudflare", modelId: "@cf/meta/llama-guard-3-8b", window: 131072, source: "https://developers.cloudflare.com/workers-ai/models/llama-guard-3-8b/" },
  { platform: "cloudflare", modelId: "@cf/mistral/mistral-7b-instruct-v0.2-lora", window: 15000, source: "https://developers.cloudflare.com/workers-ai/models/mistral-7b-instruct-v0.2-lora/" },
  { platform: "cloudflare", modelId: "@cf/mistralai/mistral-small-3.1-24b-instruct", window: 128000, source: "https://developers.cloudflare.com/workers-ai/models/mistral-small-3.1-24b-instruct/" },
  { platform: "cloudflare", modelId: "@cf/openai/gpt-oss-120b", window: 128000, source: "https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/" },
  { platform: "cloudflare", modelId: "@cf/openai/gpt-oss-20b", window: 128000, source: "https://developers.cloudflare.com/workers-ai/models/gpt-oss-20b/" },
  { platform: "cloudflare", modelId: "@cf/qwen/qwen2.5-coder-32b-instruct", window: 32768, source: "https://developers.cloudflare.com/workers-ai/models/qwen2.5-coder-32b-instruct/" },
  { platform: "cloudflare", modelId: "@cf/qwen/qwen3.8-27b", window: 262144, source: "https://developers.cloudflare.com/workers-ai/models/qwen3.8-27b/" },
  { platform: "cloudflare", modelId: "@cf/zai-org/glm-4.7-flash", window: 131072, source: "https://developers.cloudflare.com/workers-ai/models/glm-4.7-flash/" },
  { platform: "cloudflare", modelId: "@cf/deepseek-ai/deepseek-r1-distill-qwen-32b", window: 80000, source: "https://developers.cloudflare.com/workers-ai/models/deepseek-r1-distill-qwen-32b/" },
  { platform: "cloudflare", modelId: "@cf/google/gemma-2b-it-lora", window: 8192, source: "https://developers.cloudflare.com/workers-ai/models/gemma-2b-it-lora/" },
  { platform: "cloudflare", modelId: "@cf/google/gemma-7b-it-lora", window: 3500, source: "https://developers.cloudflare.com/workers-ai/models/gemma-7b-it-lora/" },
  { platform: "cloudflare", modelId: "@cf/meta-llama/llama-2-7b-chat-hf-lora", window: 8192, source: "https://developers.cloudflare.com/workers-ai/models/llama-2-7b-chat-hf-lora/" },
  { platform: "cloudflare", modelId: "@cf/meta/llama-3.1-8b-instruct-fp8", window: 32000, source: "https://developers.cloudflare.com/workers-ai/models/llama-3.1-8b-instruct-fp8/" },
  { platform: "cloudflare", modelId: "@cf/meta/llama-3.2-1b-instruct", window: 60000, source: "https://developers.cloudflare.com/workers-ai/models/llama-3.2-1b-instruct/" },
  { platform: "cloudflare", modelId: "@cf/meta/llama-3.2-3b-instruct", window: 80000, source: "https://developers.cloudflare.com/workers-ai/models/llama-3.2-3b-instruct/" },
  { platform: "cloudflare", modelId: "@cf/nvidia/nemotron-3-120b-a12b", window: 256000, source: "https://developers.cloudflare.com/workers-ai/models/nemotron-3-120b-a12b/" },
  { platform: "cloudflare", modelId: "@cf/qwen/qwen3-30b-a3b-fp8", window: 32768, source: "https://developers.cloudflare.com/workers-ai/models/qwen3-30b-a3b-fp8/" },
  { platform: "cloudflare", modelId: "@cf/qwen/qwq-32b", window: 24000, source: "https://developers.cloudflare.com/workers-ai/models/qwq-32b/" },
  // aihorde: the served window is embedded in the model id itself
  // (worker-declared), the one aihorde row with a documented value.
  { platform: "aihorde", modelId: "koboldcpp/[ctx:65536] Magidonia-24B-heretic-", window: 65536, source: "https://freellmapi.co/model/ctx-65536-magidonia-24b-heretic" },
  // radeon (Token Factory): the served windows come from AMD's own model
  // catalog — the Specifications table on the overview page. The 15
  // models were restored by PR #305 with NULL windows because the manual
  // frontend Discover only ships ids; the sync's adapter does report
  // context_length, but reconcile step 2a is INSERT-only, so the stored
  // rows need this backfill. Clef/d3/d3-flash are decision endpoints
  // (POST /v1/systemone) with no token window and stay out of the table.
  { platform: "radeon", modelId: "DeepSeek-V4.1-Flash", window: 1048576, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "GLM-5.3-Flash", window: 262144, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "Gemma-4-31B-IT", window: 262144, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "Hy4-flash", window: 1048320, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "MiMo-V2.6-Flash", window: 1048576, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "MiniCPM-V-4.7-1B", window: 262144, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "MiniCPM-V-4.7-35B-A3B", window: 262144, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "MiniCPM5-2B", window: 131072, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "Qwen3.8-27B", window: 262144, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
  { platform: "radeon", modelId: "Qwen4-35B-A3B", window: 1048576, source: "https://amd-aim.github.io/radeon-cloud-docs/models/overview/" },
];
/** The vendor-documented served window for this (platform, model), or undefined. */
export function documentedContextWindow(platform: string, modelId: string): number | undefined {
  const p = platform.trim().toLowerCase();
  const id = modelId.trim().toLowerCase();
  for (const entry of DOCUMENTED_CONTEXT_WINDOWS) {
    if (entry.platform === p && entry.modelId.toLowerCase() === id) return entry.window;
  }
  return undefined;
}

/** The vendor source backing a documented window for this (platform, model), or undefined. */
export function documentedContextWindowSource(platform: string, modelId: string): string | undefined {
  const p = platform.trim().toLowerCase();
  const id = modelId.trim().toLowerCase();
  for (const entry of DOCUMENTED_CONTEXT_WINDOWS) {
    if (entry.platform === p && entry.modelId.toLowerCase() === id) return entry.source;
  }
  return undefined;
}

/**
 * Platform-default context windows the signed catalog feed stamps onto
 * rows when it has no per-model value (not a measurement — the feed
 * carries the same number for every model on the platform). This set is
 * the single "known stamp" authority for both sides of the sync:
 *  - feed side: a feed value equal to its platform's stamp (or NULL)
 *    carries no per-model information, so the documented table may
 *    override it; any other feed value is adapter-reported and wins.
 *  - stored side: a stored value equal to its platform's stamp (or
 *    NULL) is certainly not a measurement, so the documented backfill
 *    and the sync may repair it; any other stored value may be a live
 *    measurement and is never overwritten.
 * Only values with positive evidence of being a platform default
 * belong here: nvidia 8192 (the generic builder stamped the platform
 * default), cloudflare 131072 (false for 7 of 9 enabled rows), and
 * anthropic 200000 (right for 2 of 12). google is absent on purpose:
 * its feed rows carry NULL, and 32768 — sometimes claimed as its
 * stamp — is a generic value across 9 platforms, not a google
 * default (see the header note). 1000000, 262144 and 32768 are likewise
 * NOT stamps: they are common real windows and rounded feed values,
 * so rows holding them are left alone even when the table disagrees.
 *
 * Staleness note (review R3 P2-10): these three values were verified
 * against the live Altare DB and the OpenLLM #304/#329 notes on
 * 2026-12-17. Drift fails in the unsafe direction for pre-provenance
 * rows — a live measurement that happens to equal a stale stamp is
 * treated as repairable and can be overwritten — so re-verify this
 * map whenever the signed catalog feed changes a platform default
 * (a new stamp value appearing on many rows of one platform in the
 * live DB is the signal), and whenever a new platform joins the
 * documented table.
 */
export const PLATFORM_CONTEXT_WINDOW_STAMPS: Readonly<Record<string, ReadonlySet<number>>> = {
  nvidia: new Set([8192]),
  cloudflare: new Set([131072]),
  anthropic: new Set([200000]),
};

/** True when this window is a known platform-default stamp for this platform. */
export function isKnownPlatformStamp(platform: string, window: number): boolean {
  return PLATFORM_CONTEXT_WINDOW_STAMPS[platform.trim().toLowerCase()]?.has(window) ?? false;
}

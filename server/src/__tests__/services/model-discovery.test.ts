import { describe, it, expect } from 'vitest';
import { parseModelCatalog, readCappedBody, MAX_CATALOG_BYTES, MAX_DISCOVERED_MODELS, ModelDiscoveryError } from '../../services/model-discovery.js';

// #488: relays that speak "OpenAI-compatible" agree on the chat route and then
// each invent their own /models envelope. Parsing has to be tolerant or the
// Fetch-models button reads as broken against half the endpoints people use.

describe('parseModelCatalog tolerance (#488)', () => {
  it('reads the canonical OpenAI envelope', () => {
    expect(parseModelCatalog({
      object: 'list',
      data: [
        { id: 'gpt-4o-mini', object: 'model', owned_by: 'openai' },
        { id: 'sonnet-5', object: 'model', owned_by: 'anthropic' },
      ],
    })).toEqual([
      { id: 'gpt-4o-mini', ownedBy: 'openai' },
      { id: 'sonnet-5', ownedBy: 'anthropic' },
    ]);
  });

  it('reads a bare array of objects', () => {
    expect(parseModelCatalog([{ id: 'a' }, { id: 'b' }]).map(m => m.id)).toEqual(['a', 'b']);
  });

  it('reads a bare array of strings', () => {
    expect(parseModelCatalog(['b', 'a']).map(m => m.id)).toEqual(['a', 'b']);
  });

  it('reads an array of strings under data', () => {
    expect(parseModelCatalog({ data: ['a', 'b'] }).map(m => m.id)).toEqual(['a', 'b']);
  });

  it('reads the Ollama-style models/name envelope', () => {
    expect(parseModelCatalog({
      models: [{ name: 'qwen3:4b', model: 'qwen3:4b' }, { name: 'llama3:8b' }],
    }).map(m => m.id)).toEqual(['llama3:8b', 'qwen3:4b']);
  });

  it('reads a nested data.models envelope', () => {
    expect(parseModelCatalog({ data: { models: [{ id: 'nested' }] } }).map(m => m.id)).toEqual(['nested']);
  });

  it('falls back through the id aliases relays use', () => {
    expect(parseModelCatalog({
      data: [{ model_id: 'via-model-id' }, { slug: 'via-slug' }, { modelId: 'via-model-id-camel' }],
    }).map(m => m.id).sort()).toEqual(['via-model-id', 'via-model-id-camel', 'via-slug']);
  });

  it('picks up owner aliases and defaults to null', () => {
    const byId = new Map(parseModelCatalog({
      data: [
        { id: 'a', organization: 'org-a' },
        { id: 'b', provider: 'prov-b' },
        { id: 'c', publisher: 'pub-c' },
        { id: 'd' },
      ],
    }).map(m => [m.id, m.ownedBy]));
    expect(byId.get('a')).toBe('org-a');
    expect(byId.get('b')).toBe('prov-b');
    expect(byId.get('c')).toBe('pub-c');
    expect(byId.get('d')).toBeNull();
  });

  // #685 details are aimed at OpenRouter first — it is what people actually
  // point a custom base_url at — so the fixtures below are shaped like the real
  // /api/v1/models rows: prices are STRINGS of USD per TOKEN, and the modality
  // signal is buried one level down under `architecture`.
  it('reads an OpenRouter row: per-token string prices and nested modalities (#685)', () => {
    const [m] = parseModelCatalog({
      data: [
        {
          id: 'anthropic/claude-3.5-sonnet',
          name: 'Anthropic: Claude 3.5 Sonnet',
          context_length: 200000,
          architecture: {
            input_modalities: ['text', 'image'],
            output_modalities: ['text'],
            modality: 'text+image->text',
          },
          pricing: { prompt: '0.00000125', completion: '0.000002', request: '0', image: '0' },
        },
      ],
    });
    expect(m).toEqual({
      id: 'anthropic/claude-3.5-sonnet',
      ownedBy: null,
      contextWindow: 200000,
      priceNote: '$1.25/M in $2/M out',
      isFree: false,
      vision: true,
    });
  });

  it('calls an OpenRouter zero-priced model free rather than "$0" (#685)', () => {
    const [m] = parseModelCatalog({
      data: [
        {
          id: 'deepseek/deepseek-r1:free',
          context_length: 163840,
          architecture: { input_modalities: ['text'], modality: 'text->text' },
          pricing: { prompt: '0', completion: '0', request: '0' },
        },
      ],
    });
    expect(m).toEqual({
      id: 'deepseek/deepseek-r1:free',
      ownedBy: null,
      contextWindow: 163840,
      priceNote: 'free',
      isFree: true,
      vision: false,
    });
  });

  it.each([0, '0.000', '0e-400', '0e400'])('preserves explicit zero pricing (%s)', zero => {
    expect(parseModelCatalog({
      data: [{ id: 'zero', pricing: { prompt: zero, completion: zero, request: zero, image: zero } }],
    })).toEqual([{ id: 'zero', ownedBy: null, priceNote: 'free', isFree: true }]);
  });

  it.each([
    ['request', '0.000001', '$0.000001/request'],
    ['image', '0.005', '$0.005/image'],
  ])('keeps a positive %s charge in its advertised unit', (component, price, priceNote) => {
    expect(parseModelCatalog({
      data: [{ id: 'charged', pricing: { prompt: '0', completion: '0', [component]: price } }],
    })).toEqual([{ id: 'charged', ownedBy: null, priceNote, isFree: false }]);
  });

  it('preserves a positive request-only price without token pricing', () => {
    expect(parseModelCatalog({
      data: [{ id: 'per-request', pricing: { request: 0.01 } }],
    })).toEqual([{ id: 'per-request', ownedBy: null, priceNote: '$0.01/request', isFree: false }]);
  });

  it.each(['request', 'image'])('does not let a literal free alias hide an advertised %s charge', component => {
    for (const [freeKey, pricingKey] of [['price', 'pricing'], ['pricing', 'price']]) {
      expect(parseModelCatalog({
        data: [{ id: 'charged', [freeKey]: 'Free', [pricingKey]: { prompt: '0', completion: '0', [component]: '0.01' } }],
      })).toEqual([{ id: 'charged', ownedBy: null, priceNote: `$0.01/${component}`, isFree: false }]);
    }
  });

  it.each([
    ['incomplete token prices', { prompt: '0' }],
    ['invalid completion', { prompt: '0', completion: 'unknown' }],
    ['boolean pricing', false],
    ['numeric pricing', 0],
    ['null pricing', null],
    ['array pricing', []],
    ['blank pricing', ' '],
    ['empty pricing', {}],
  ])('leaves a free hint with conflicting %s unknown', (_name, pricing) => {
    for (const [freeKey, pricingKey] of [['price', 'pricing'], ['pricing', 'price']]) {
      expect(parseModelCatalog({
        data: [{ id: 'unknown', [freeKey]: 'Free', [pricingKey]: pricing }],
      })).toEqual([{ id: 'unknown', ownedBy: null }]);
    }
  });

  it.each([
    ['request underflow', { prompt: '0', completion: '0', request: '1e-400' }],
    ['negative completion underflow', { prompt: '0', completion: '-1e-400' }],
  ])('leaves %s unknown instead of accepting a rounded zero', (_name, pricing) => {
    expect(parseModelCatalog({ data: [{ id: 'unknown', pricing }] })).toEqual([
      { id: 'unknown', ownedBy: null },
    ]);
  });

  it.each([
    ['missing completion', { prompt: '0' }],
    ['invalid completion', { prompt: '0', completion: 'unknown' }],
    ['null completion', { prompt: '0', completion: null }],
    ['blank completion', { prompt: '0', completion: ' ' }],
    ['negative completion', { prompt: '0', completion: -1 }],
    ['nonfinite completion', { prompt: '0', completion: Infinity }],
    ['boolean completion', { prompt: '0', completion: false }],
    ['missing prompt', { completion: '0' }],
    ['invalid extra charge', { prompt: '0', completion: '0', request: 'unknown' }],
    ['unsupported extra charge', { prompt: '0', completion: '0', web_search: '0.01' }],
  ])('leaves %s pricing unknown instead of claiming free', (_name, pricing) => {
    expect(parseModelCatalog({ data: [{ id: 'unknown', pricing }] })).toEqual([
      { id: 'unknown', ownedBy: null },
    ]);
  });

  it('accepts a relay that ships ctx_len and a plain "free" price string (#685)', () => {
    // A generic relay, not Ollama: real /api/tags ships neither field.
    const [m] = parseModelCatalog({
      models: [{ name: 'qwen3-4b', ctx_len: 32768, price: 'Free' }],
    });
    expect(m).toEqual({ id: 'qwen3-4b', ownedBy: null, contextWindow: 32768, priceNote: 'free', isFree: true });
  });

  it('caps a chatty price string so it cannot crowd out the model id (#685)', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'chatty', price: 'promo: $0.15 per million in, $0.60 per million out' }],
    });
    expect(m.priceNote!.length).toBeLessThanOrEqual(40);
    expect(m.priceNote!.endsWith('…')).toBe(true);
    expect(m.isFree).toBe(false);
  });

  it('keeps a minimal envelope shape when details are absent (#685)', () => {
    const [m] = parseModelCatalog({ data: [{ id: 'bare' }] });
    expect(m).toEqual({ id: 'bare', ownedBy: null });
    expect(Object.keys(m).sort()).toEqual(['id', 'ownedBy']);
  });

  it('drops blanks, non-strings and duplicates', () => {
    expect(parseModelCatalog({
      data: ['dup', { id: 'dup' }, { id: '   ' }, { id: 42 }, null, 'kept'],
    }).map(m => m.id)).toEqual(['dup', 'kept']);
  });

  it('drops absurdly long ids instead of storing them', () => {
    expect(parseModelCatalog({ data: [{ id: 'x'.repeat(400) }, { id: 'ok' }] }).map(m => m.id)).toEqual(['ok']);
  });

  it('returns nothing for a payload with no recognizable list', () => {
    expect(parseModelCatalog({ error: 'nope' })).toEqual([]);
    expect(parseModelCatalog('plain text')).toEqual([]);
    expect(parseModelCatalog(null)).toEqual([]);
  });

  it('caps the list so a hostile relay cannot flood the picker', () => {
    const huge = Array.from({ length: MAX_DISCOVERED_MODELS + 50 }, (_, i) => ({ id: `m${String(i).padStart(4, '0')}` }));
    expect(parseModelCatalog({ data: huge })).toHaveLength(MAX_DISCOVERED_MODELS);
  });
});

describe('readCappedBody (#488)', () => {
  it('reads a normal body', async () => {
    const res = new Response('{"data":[]}', { headers: { 'content-type': 'application/json' } });
    expect(await readCappedBody(res)).toBe('{"data":[]}');
  });

  it('rejects a declared content-length over the cap without reading it', async () => {
    const res = new Response('{}', {
      headers: { 'content-length': String(MAX_CATALOG_BYTES + 1) },
    });
    await expect(readCappedBody(res)).rejects.toBeInstanceOf(ModelDiscoveryError);
  });

  it('rejects a body that runs past the cap while streaming', async () => {
    const chunk = 'x'.repeat(64 * 1024);
    let sent = 0;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent > MAX_CATALOG_BYTES + chunk.length) {
          controller.close();
          return;
        }
        sent += chunk.length;
        controller.enqueue(new TextEncoder().encode(chunk));
      },
    });
    await expect(readCappedBody(new Response(body))).rejects.toBeInstanceOf(ModelDiscoveryError);
  });

  it('reads a 5 MB catalog within the default 10 MB limit (#1975)', async () => {
    // A 5 MB catalog would have failed under the legacy 2048 KB limit
    const largeBody = JSON.stringify({ data: [{ id: 'local-large-catalog' }] }) + ' '.repeat(5 * 1024 * 1024);
    const res = new Response(largeBody, { headers: { 'content-type': 'application/json' } });
    const text = await readCappedBody(res);
    expect(text.startsWith('{"data":[{"id":"local-large-catalog"}]}')).toBe(true);
  });

  it('respects CUSTOM_MODEL_CATALOG_MAX_MB environment variable override (#1975)', async () => {
    const prev = process.env.CUSTOM_MODEL_CATALOG_MAX_MB;
    try {
      process.env.CUSTOM_MODEL_CATALOG_MAX_MB = '1'; // 1 MB cap
      const res = new Response('{}', {
        headers: { 'content-length': String(1.5 * 1024 * 1024) },
      });
      await expect(readCappedBody(res)).rejects.toThrow(/larger than 1024 KB/);
    } finally {
      if (prev === undefined) {
        delete process.env.CUSTOM_MODEL_CATALOG_MAX_MB;
      } else {
        process.env.CUSTOM_MODEL_CATALOG_MAX_MB = prev;
      }
    }
  });
});

// #1051: an upstream that returns bare ids gives visionOf nothing to read, so
// a VL model arrives looking exactly like a chat one. The id is the only
// signal left.
describe('vision inferred from the model id (#1051)', () => {
  it('flags a VL model an upstream ships with no modality metadata', () => {
    expect(parseModelCatalog({
      data: [{ id: 'Qwen/Qwen2.5-VL-72B-Instruct' }],
    })).toEqual([
      { id: 'Qwen/Qwen2.5-VL-72B-Instruct', ownedBy: null, vision: true },
    ]);
  });

  it('reads the version digits some VL ids carry', () => {
    const [m] = parseModelCatalog({ data: [{ id: 'deepseek-ai/deepseek-vl2' }] });
    expect(m.vision).toBe(true);
  });

  it('flags the named vision families', () => {
    const ids = ['llava-1.5-7b', 'OpenGVLab/InternVL2-8B', 'mistralai/Pixtral-12B', 'llama-3.2-11b-vision'];
    for (const id of ids) {
      const [m] = parseModelCatalog({ data: [{ id }] });
      expect(m.vision, id).toBe(true);
    }
  });

  it('flags a bare string entry the same way', () => {
    expect(parseModelCatalog(['Qwen2-VL-7B'])).toEqual([
      { id: 'Qwen2-VL-7B', ownedBy: null, vision: true },
    ]);
  });

  it('does not read `vl` out of a longer token', () => {
    // A relay that puts its own stack in the id must not read as multimodal.
    for (const id of ['vllm-proxy/qwen3-4b', 'acme-vlab-7b']) {
      const [m] = parseModelCatalog({ data: [{ id }] });
      expect(m.vision, id).toBeUndefined();
    }
  });

  it('leaves a text-only id with no vision key at all', () => {
    expect(parseModelCatalog({ data: [{ id: 'qwen3-4b' }] })).toEqual([
      { id: 'qwen3-4b', ownedBy: null },
    ]);
  });

  it('keeps an explicit upstream false over the id marker', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'some-vl-router', vision: false }],
    });
    expect(m.vision).toBe(false);
  });

  it('keeps upstream modality metadata authoritative when present', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'plain-chat-model', architecture: { input_modalities: ['text', 'image'] } }],
    });
    expect(m.vision).toBe(true);
  });
});

// #1051, the non-vision half: SiliconFlow-style upstreams answer /v1/models
// with bare ids, so a diffusion, whisper or video model used to register as a
// chat model and 404 forever. The id (or explicit type metadata) now yields a
// `kind`; absent kind still means "chat as far as anyone can tell".
describe('non-chat kind inferred from the model id (#1051)', () => {
  const kindOf = (id: string) => parseModelCatalog({ data: [{ id }] })[0]!.kind;

  it('classifies the SiliconFlow ids from the issue', () => {
    expect(kindOf('stabilityai/stable-diffusion-3-5-large')).toBe('image');
    expect(kindOf('black-forest-labs/FLUX.1-dev')).toBe('image');
    expect(kindOf('Kwai-Kolors/Kolors')).toBe('image');
    expect(kindOf('FunAudioLLM/SenseVoiceSmall')).toBe('transcription');
    expect(kindOf('FunAudioLLM/CosyVoice2-0.5B')).toBe('audio');
    expect(kindOf('Wan-AI/Wan2.2-T2V-A14B')).toBe('video');
    expect(kindOf('Wan-AI/Wan2.2-I2V-A14B')).toBe('video');
  });

  it('classifies the common whisper/tts/video families', () => {
    expect(kindOf('whisper-large-v3')).toBe('transcription');
    expect(kindOf('openai/whisper-large-v3-turbo')).toBe('transcription');
    expect(kindOf('gpt-tts-1')).toBe('audio');
    expect(kindOf('Lightricks/LTX-Video-0.9.5')).toBe('video');
    expect(kindOf('tencent/HunyuanVideo')).toBe('video');
    expect(kindOf('sdxl-turbo')).toBe('image');
    expect(kindOf('sd3-medium')).toBe('image');
    expect(kindOf('dall-e-3')).toBe('image');
  });

  it('classifies embedding ids, including bare `embed` tokens', () => {
    expect(kindOf('text-embedding-3-small')).toBe('embedding');
    expect(kindOf('nomic-embed-text')).toBe('embedding');
    expect(kindOf('BAAI/bge-m3')).toBe('embedding');
  });

  it('leaves chat models without a kind key at all', () => {
    expect(parseModelCatalog({ data: [{ id: 'qwen3-4b' }] })).toEqual([
      { id: 'qwen3-4b', ownedBy: null },
    ]);
    expect(kindOf('deepseek-chat')).toBeUndefined();
    expect(kindOf('claude-sonnet-5')).toBeUndefined();
  });

  it('a VL model stays a chat model that sees, never a media model', () => {
    const [m] = parseModelCatalog({ data: [{ id: 'Qwen/Qwen2.5-VL-72B-Instruct' }] });
    expect(m.vision).toBe(true);
    expect(m.kind).toBeUndefined();
  });

  it('does not read markers out of longer tokens', () => {
    expect(kindOf('sdk-helper-7b')).toBeUndefined();       // sdk is not sd
    expect(kindOf('tootsie-8b')).toBeUndefined();          // no tts token
    expect(kindOf('wandering-llama-3b')).toBeUndefined();  // wandering is not wan
    // Phase 6 review P2-2: a bare `video` token no longer counts — only
    // named generation families do. A made-up id with `video` in it stays
    // chat, and video-understanding chat models are no longer excluded.
    expect(kindOf('videosaurus')).toBeUndefined();
    expect(kindOf('DAMO-NLP-SG/VideoLLaMA3-7B')).toBeUndefined();
    expect(kindOf('OpenGVLab/InternVideo2-Chat-8B')).toBeUndefined();
  });

  it('classifies bare string entries the same way', () => {
    expect(parseModelCatalog(['whisper-1'])).toEqual([
      { id: 'whisper-1', ownedBy: null, kind: 'transcription' },
    ]);
  });

  it('prefers explicit upstream type metadata over the id', () => {
    const [m] = parseModelCatalog({ data: [{ id: 'mystery-model-9', type: 'text-to-image' }] });
    expect(m.kind).toBe('image');
    const [n] = parseModelCatalog({ data: [{ id: 'plain-9', object: 'embedding' }] });
    expect(n.kind).toBe('embedding');
  });

  it('classifies bare "audio" and "image" type metadata (#1506)', () => {
    // OpenRouter and similar OpenAI-compatible relays use bare `type` values.
    // A model whose id carries no keyword at all must still be classified by
    // its metadata, not silently fall through to chat and 404 every chain.
    const [a] = parseModelCatalog({ data: [{ id: 'generic-model-7b', type: 'audio' }] });
    expect(a.kind).toBe('audio');
    const [i] = parseModelCatalog({ data: [{ id: 'generic-model-3b', type: 'image' }] });
    expect(i.kind).toBe('image');
    // The same bare value on a different metadata key classifies the same way.
    const [m] = parseModelCatalog({ data: [{ id: 'm1', model_type: 'audio' }] });
    expect(m.kind).toBe('audio');
    const [n] = parseModelCatalog({ data: [{ id: 'm2', object: 'image' }] });
    expect(n.kind).toBe('image');
  });

  it('keeps vision-chat task metadata as chat, not image or audio generation (#1506)', () => {
    // Hugging Face style tasks name an input modality; only the bare values
    // above mean a generation model.
    for (const type of ['image-text-to-text', 'image-to-text', 'audio-text-to-text', 'any-to-any']) {
      const [m] = parseModelCatalog({ data: [{ id: 'generic-model-9b', type }] });
      expect(m.kind, type).toBeUndefined();
    }
  });

  it('classifies the Phase 6 dry-run leaks: image-edit, embedqa, retriever, clip, gliner', () => {
    // 2026-12-17 dry-run: these 8 shipped as chat and would 404 forever.
    expect(kindOf('Qwen/Qwen-Image-Edit')).toBe('image');
    expect(kindOf('MusePublic/Qwen-Image-Edit')).toBe('image');
    expect(kindOf('nvidia/llama-3.2-nv-embedqa-1b-v1')).toBe('embedding');
    expect(kindOf('nvidia/nv-embedqa-mistral-7b-v2')).toBe('embedding');
    expect(kindOf('nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1')).toBe('embedding');
    expect(kindOf('nvidia/nvclip')).toBe('embedding');
    expect(kindOf('fastino/gliner2-pii')).toBe('embedding');
  });

  it('does not read clip out of eclipse, or image-edit out of a VL id', () => {
    expect(kindOf('eclipse-7b')).toBeUndefined();
    expect(kindOf('Qwen/Qwen2.5-VL-72B-Instruct')).toBeUndefined();
  });

  it("ignores OpenAI's uninformative object:'model'", () => {
    const [m] = parseModelCatalog({ data: [{ id: 'gpt-x', object: 'model' }] });
    expect(m.kind).toBeUndefined();
  });
});

// Phase 6: router/aggregator/decision endpoints are flagged, not chat models.
// The flag is what autoRegistrable skips on; the dashboard Fetch flow still
// lists them for an explicit pick.
describe('router endpoints flagged on the discovered model (Phase 6)', () => {
  const routerOf = (id: string) => parseModelCatalog({ data: [{ id }] })[0]!.router;

  it('flags the dry-run router ids', () => {
    for (const id of [
      'openrouter/auto',
      'openrouter/auto-beta',
      'openrouter/auto-code',
      'openrouter/fusion',
      'openrouter/pareto-code',
      'openrouter/free',
      'kilo-auto/balanced',
      'kilo-auto/efficient',
      'kilo-auto/frontier',
      'nvidia/switchyard',
      'nvidia/nemotron-3.5-decision-8b',
      'typesafe/jev-router',
      'recursive/flint-v1.1',
      'perplexity-ai/pplx-decider-v1.3',
      'scaledown/toolcall',
      'scaledown/toolcall-fast:free',
    ]) {
      expect(routerOf(id), id).toBe(true);
    }
  });

  it('leaves ordinary chat models unflagged', () => {
    for (const id of ['qwen3-4b', 'deepseek-ai/DeepSeek-V4-Flash', 'Qwen/Qwen3.5-27B', 'google/gemma-3-4b-it']) {
      expect(routerOf(id), id).toBeUndefined();
    }
  });

  it('does not flag a chat model that merely names a router token (Phase 6 review P2-1)', () => {
    // A router token as an ordinary word in a chat model's name: the `chat`
    // token wins, and a mid-name `toolcall` is not a router either.
    for (const id of ['some-org/auto-chat', 'acme/fusion-7b-chat', 'acme/flint-chat', 'my-model-toolcall-v2']) {
      expect(routerOf(id), id).toBeUndefined();
    }
    // But a `:free` suffix does not save a real router id, and a decision
    // token anywhere still means a judge endpoint, not a chat model.
    expect(routerOf('recursive/flint-v1.1:free')).toBe(true);
    expect(routerOf('acme/decision-maker-7b')).toBe(true);
  });

  it('flags bare string entries the same way', () => {
    expect(parseModelCatalog(['openrouter/auto'])).toEqual([
      { id: 'openrouter/auto', ownedBy: null, router: true },
    ]);
  });
});

describe('points-priced platforms and decision outputs (Phase 9)', () => {
  // Radeon prices in points (pts), not USD — AMD TokenFactory docs: "Points
  // aren't money". The live roster's 1.4e-7 is 0.14 pts/M tokens; reading it
  // as $0.14/M judged every radeon model paid (Phase 5 probe: 15 paid /
  // 1 non-chat / 0 accepted). Port of OpenLLM #305's points exemption.
  it('reads a radeon pts rate as points and free, never as dollars', () => {
    const [m] = parseModelCatalog({
      data: [{
        id: 'DeepSeek-V4-Flash',
        context_length: 1048576,
        output: ['text'],
        pricing: { prompt: '1.4e-7', completion: '2.8e-7', input_cache_read: '2.8e-9' },
      }],
    }, 'radeon');
    expect(m).toEqual({
      id: 'DeepSeek-V4-Flash',
      ownedBy: null,
      contextWindow: 1048576,
      priceNote: '0.14 pts/M in 0.28 pts/M out',
      isFree: true,
    });
  });

  it('still reads the same numbers as USD without a platform', () => {
    const [m] = parseModelCatalog({
      data: [{
        id: 'DeepSeek-V4-Flash',
        pricing: { prompt: '1.4e-7', completion: '2.8e-7' },
      }],
    });
    expect(m.priceNote).toBe('$0.14/M in $0.28/M out');
    expect(m.isFree).toBe(false);
  });

  it('leaves a radeon model with no usable pts figures unknown, not free', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'no-price', pricing: {} }],
    }, 'radeon');
    expect(m).toEqual({ id: 'no-price', ownedBy: null });
  });

  // AMD's Clef/d3/d3-flash answer POST /v1/systemone with probabilities, not
  // /v1/chat/completions — their roster rows carry output ["decision"].
  // The live roster carries the signal twice (top-level `output` and
  // `architecture.output_modalities`, identical values); the docs page
  // describes only the architecture shape, so both are pinned here.
  it('flags a decision-output record as a router, not a chat model', () => {
    const [topLevel] = parseModelCatalog({
      data: [{ id: 'Clef', output: ['decision'], pricing: { prompt: '3.5e-8', completion: '0' } }],
    }, 'radeon');
    expect(topLevel.router).toBe(true);
    const [archShape] = parseModelCatalog({
      data: [{
        id: 'd3',
        architecture: { input_modalities: ['text', 'image'], output_modalities: ['decision'] },
        pricing: { prompt: '3.5e-8', completion: '0' },
      }],
    }, 'radeon');
    expect(archShape.router).toBe(true);
    const [chat] = parseModelCatalog({
      data: [{ id: 'DeepSeek-V4-Flash', output: ['text'], pricing: { prompt: '1.4e-7', completion: '2.8e-7' } }],
    }, 'radeon');
    expect(chat.router).toBeUndefined();
  });

  it('reads an audio-only output as an audio kind, not a chat model', () => {
    const [m] = parseModelCatalog({
      data: [{
        id: 'OmniVoice',
        architecture: { input_modalities: ['text'], output_modalities: ['audio'] },
        pricing: { prompt: '3.5e-8', completion: '0' },
      }],
    }, 'radeon');
    expect(m.kind).toBe('audio');
  });

  // Merge review P1: vision INPUT must not suppress a text-free-output or
  // image-edit verdict — an image-edit model advertises image in and out,
  // and still cannot answer chat.
  it('keeps an image-edit model with image in/out modalities off chat', () => {
    const [m] = parseModelCatalog({
      data: [{
        id: 'qwen-image-edit',
        architecture: { input_modalities: ['text', 'image'], output_modalities: ['image'] },
      }],
    });
    expect(m.vision).toBe(true);
    expect(m.kind).toBe('image');
    const [bare] = parseModelCatalog({ data: ['acme/image-edit-vl'] });
    expect(bare.kind).toBe('image');
  });

  it('treats a numeric string price on a points-priced platform as pts, free', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'str-price', price: '0.14' }],
    }, 'radeon');
    expect(m.priceNote).toBe('0.14 pts');
    expect(m.isFree).toBe(true);
  });

  it('calls explicit-zero pts prices free, like the USD branch', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'zero-pts', pricing: { prompt: '0', completion: '0' } }],
    }, 'radeon');
    expect(m.priceNote).toBe('free');
    expect(m.isFree).toBe(true);
  });

  it('keeps pts request/image charges in the note, in pts', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'per-request-pts', pricing: { prompt: '1.4e-7', completion: '2.8e-7', request: '0.5' } }],
    }, 'radeon');
    // Capped at 40 chars like every other price note (see the #685 cap test).
    expect(m.priceNote).toBe('0.14 pts/M in 0.28 pts/M out 0.5 pts/re…');
    expect(m.isFree).toBe(true);
  });

  it('lets an unknown price veto a zero-pts free verdict, like the USD branch (review round 2 P3-1)', () => {
    const [pts] = parseModelCatalog({
      data: [{ id: 'zero-plus-unknown', price: 123, pricing: { prompt: '0', completion: '0' } }],
    }, 'radeon');
    const [usd] = parseModelCatalog({
      data: [{ id: 'zero-plus-unknown', price: 123, pricing: { prompt: '0', completion: '0' } }],
    });
    expect(pts.priceNote).toBeUndefined();
    expect(pts.isFree).toBeUndefined();
    expect(usd.priceNote).toBeUndefined();
    expect(usd.isFree).toBeUndefined();
  });

  it('errs toward router when the two output shapes disagree (review round 2 P3-2)', () => {
    const [m] = parseModelCatalog({
      data: [{ id: 'split-brain', output: ['text'], architecture: { output_modalities: ['decision'] } }],
    }, 'radeon');
    expect(m.router).toBe(true);
  });
});

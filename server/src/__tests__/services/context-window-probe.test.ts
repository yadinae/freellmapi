import { describe, it, expect, beforeAll } from 'vitest';
import { initDb, getDb } from '../../db/index.js';
import {
  buildProbePrompt,
  estimateProbeTokens,
  classifyFailedStep,
  isRateLimitedOutcome,
  isTimeoutOutcome,
  probeModelLadder,
  runContextWindowProbe,
  type ProbeStepCall,
} from '../../services/context-window-probe.js';

describe('buildProbePrompt', () => {
  it('sizes the filler to the target and ends with the marker instruction', () => {
    const prompt = buildProbePrompt(32768, 'PROBE-MARK-abc');
    expect(estimateProbeTokens(prompt)).toBe(32768);
    expect(prompt.endsWith('Reply with exactly this marker and nothing else: PROBE-MARK-abc')).toBe(true);
  });
});

describe('classifyFailedStep', () => {
  it('returns the exact window from the Cloudflare pattern', () => {
    expect(classifyFailedStep('exceeded this model context window limit (24000)', 32768)).toEqual({
      source: 'error-exact',
      window: 24000,
    });
  });

  it('falls back to 0.9x the refused size on length wording with no named window', () => {
    expect(classifyFailedStep('prompt too long, please shorten it', 65536)).toEqual({
      source: 'error-approx',
      window: 58982,
    });
  });

  it('falls back to 0.9x after a confirmed rung even without length wording', () => {
    expect(classifyFailedStep('something went wrong', 65536, true)).toEqual({
      source: 'error-approx',
      window: 58982,
    });
  });

  it('never turns a 429, quota, auth or not-found error into a window', () => {
    expect(classifyFailedStep('API error 429: Too Many Requests', 65536, true)).toBeNull();
    expect(classifyFailedStep('insufficient credits', 65536, true)).toBeNull();
    expect(classifyFailedStep('model not found', 65536, true)).toBeNull();
    expect(classifyFailedStep('invalid api key', 65536, true)).toBeNull();
  });

  it('never reads an exact window out of a throughput error that quotes one (review R1 P2-7)', () => {
    // A 429 body quoting the window is a rate limit, not a measurement.
    expect(classifyFailedStep('API error 429: exceeded this model context window limit (24000)', 32768)).toBeNull();
    expect(classifyFailedStep('API error 429: exceeded this model context window limit (24000)', 32768, true)).toBeNull();
  });

  it('never reads an exact window out of a "rate limit" / TPM error that quotes one (review R2 P1)', () => {
    // The write path gates on the same throughput predicate: if the
    // classifier concluded a window here, the dry run would promise a
    // write the real run refuses to make.
    expect(classifyFailedStep('Rate limit exceeded: context window limit (24000)', 32768)).toBeNull();
    expect(classifyFailedStep('Request too large for model `x` on tokens per minute (TPM): Limit 30000, context window limit (24000)', 32768, true)).toBeNull();
  });

  it('refuses the fallback without length wording and without a confirmed rung', () => {
    expect(classifyFailedStep('something went wrong', 65536)).toBeNull();
  });
});

describe('isRateLimitedOutcome / isTimeoutOutcome', () => {
  it('treats a bare 429 text as rate-limited', () => {
    expect(isRateLimitedOutcome({ error: 'Too Many Requests' })).toBe(true);
    expect(isRateLimitedOutcome({ httpStatus: 429 })).toBe(true);
    expect(isRateLimitedOutcome({ httpStatus: 400, error: 'bad request' })).toBe(false);
  });

  it('treats throughput wording as rate-limited (review R2 P1)', () => {
    expect(isRateLimitedOutcome({ error: 'Rate limit exceeded' })).toBe(true);
    expect(isRateLimitedOutcome({ error: 'Request too large for model `x` on tokens per minute (TPM)' })).toBe(true);
    expect(isRateLimitedOutcome({ error: 'exceeded this model context window limit (24000)' })).toBe(false);
  });

  it('treats timeouts as timeouts', () => {
    expect(isTimeoutOutcome({ error: 'request timed out' })).toBe(true);
    expect(isTimeoutOutcome({ httpStatus: 408 })).toBe(true);
    expect(isTimeoutOutcome({ error: 'bad request' })).toBe(false);
  });
});

function markerChat(okAt: number[], failAt?: { size: number; error: string; httpStatus?: number }): (prompt: string) => Promise<ProbeStepCall> {
  return async (prompt: string) => {
    const marker = prompt.match(/PROBE-MARK-[0-9a-f]+/)?.[0] ?? '';
    const size = estimateProbeTokens(prompt);
    if (failAt && size >= failAt.size) {
      return { ok: false, latencyMs: 10, httpStatus: failAt.httpStatus, error: failAt.error };
    }
    if (okAt.includes(size)) return { ok: true, latencyMs: 10, text: marker };
    return { ok: true, latencyMs: 10, text: 'some other reply' };
  };
}

describe('probeModelLadder', () => {
  it('concludes an exact window from the first rejection after a confirmed rung', async () => {
    const result = await probeModelLadder({
      platform: 'nvidia',
      modelId: 'm',
      chat: markerChat([32768], { size: 65536, error: 'exceeded this model context window limit (49152)' }),
    });
    expect(result.conclusion).toBe('window');
    expect(result.window).toBe(49152);
    expect(result.source).toBe('error-exact');
    expect(result.lowerBoundTokens).toBe(32768);
    expect(result.steps).toHaveLength(2);
  });

  it('concludes above-cap when every rung echoes its marker', async () => {
    const result = await probeModelLadder({
      platform: 'nvidia',
      modelId: 'm',
      chat: markerChat([32768, 65536, 131072, 262144]),
    });
    expect(result.conclusion).toBe('above-cap');
    expect(result.lowerBoundTokens).toBe(262144);
    expect(result.steps).toHaveLength(4);
  });

  it('is inconclusive when a rung does not echo its marker', async () => {
    const result = await probeModelLadder({
      platform: 'nvidia',
      modelId: 'm',
      chat: async () => ({ ok: true, latencyMs: 10, text: 'a continuation of the filler prose...' }),
    });
    expect(result.conclusion).toBe('inconclusive');
    expect(result.reason).toBe('marker-not-returned');
    expect(result.lowerBoundTokens).toBeNull();
  });

  it('stops the platform on a 429', async () => {
    const result = await probeModelLadder({
      platform: 'nvidia',
      modelId: 'm',
      chat: markerChat([32768], { size: 65536, error: 'Too Many Requests', httpStatus: 429 }),
    });
    expect(result.conclusion).toBe('rate-limited');
    expect(result.stopPlatform).toBe(true);
  });

  it('stops the platform on throughput wording with no status (review R2 P1)', async () => {
    // "Rate limit exceeded" quoting a window must stop the platform,
    // not conclude a window: the classifier and the learner both
    // refuse it as throughput.
    const result = await probeModelLadder({
      platform: 'nvidia',
      modelId: 'm',
      chat: markerChat([32768], { size: 65536, error: 'Rate limit exceeded: context window limit (24000)' }),
    });
    expect(result.conclusion).toBe('rate-limited');
    expect(result.stopPlatform).toBe(true);
  });

  it('is inconclusive on an error with no window information', async () => {
    const result = await probeModelLadder({
      platform: 'nvidia',
      modelId: 'm',
      chat: markerChat([32768], { size: 65536, error: 'model not found' }),
    });
    expect(result.conclusion).toBe('inconclusive');
    expect(result.reason).toBe('no-window-info');
  });

  it('is inconclusive on a timeout', async () => {
    const result = await probeModelLadder({
      platform: 'nvidia',
      modelId: 'm',
      chat: markerChat([32768], { size: 65536, error: 'request timed out' }),
    });
    expect(result.conclusion).toBe('inconclusive');
    expect(result.reason).toBe('timeout');
  });
});

describe('runContextWindowProbe', () => {
  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    const db = getDb();
    const insert = db.prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, enabled)
       VALUES (?, ?, 'M', 50, 50, ?, ?, 1)`,
    );
    insert.run('nvidia', 'probe-a', null, null);
    insert.run('nvidia', 'probe-b', 131072, null);
    // Toolcall-decision id: the non-chat-kind guard's signal (upstream has
    // no models.kind column).
    insert.run('openrouter', 'scaledown/toolcall:free', null, null);
    insert.run('nvidia', 'probe-d', null, 0.01);
  });

  const exactErrorChat = async (_platform: string, _modelId: string, _id: number, prompt: string): Promise<ProbeStepCall> => {
    const marker = prompt.match(/PROBE-MARK-[0-9a-f]+/)?.[0] ?? '';
    const size = estimateProbeTokens(prompt);
    if (size >= 65536) {
      return { ok: false, latencyMs: 10, error: 'exceeded this model context window limit (49152)' };
    }
    return { ok: true, latencyMs: 10, text: marker };
  };

  it('dryRun reports what would be written and writes nothing', async () => {
    const result = await runContextWindowProbe({
      dryRun: true,
      models: [
        { platform: 'nvidia', modelId: 'probe-a' },
        { platform: 'nvidia', modelId: 'probe-b' },
        { platform: 'openrouter', modelId: 'scaledown/toolcall:free' },
        { platform: 'nvidia', modelId: 'probe-d' },
        { platform: 'nvidia', modelId: 'probe-missing' },
      ],
      callModel: exactErrorChat,
    });
    expect(result.dryRun).toBe(true);
    expect(result.probed).toBe(1);
    expect(result.skipped).toBe(4);
    expect(result.written).toBe(0);
    const [a, b, c, d, missing] = result.models;
    expect(a.status).toBe('probed');
    expect(a.conclusion).toBe('window');
    expect(a.window).toBe(49152);
    expect(a.wouldWrite).toBe(49152);
    expect(b.skipReason).toBe('known-window');
    expect(c.skipReason).toBe('non-chat-kind');
    expect(d.skipReason).toBe('paid-pricing');
    expect(missing.skipReason).toBe('not-in-catalog');
    const row = getDb().prepare('SELECT context_window FROM models WHERE model_id = ?').get('probe-a') as { context_window: number | null };
    expect(row.context_window).toBeNull();
  });

  it('a real run writes the concluded window with error-exact provenance', async () => {
    const result = await runContextWindowProbe({
      dryRun: false,
      models: [{ platform: 'nvidia', modelId: 'probe-a' }],
      callModel: exactErrorChat,
    });
    expect(result.written).toBe(1);
    expect(result.models[0].written).toBe(49152);
    const row = getDb().prepare('SELECT context_window, context_window_source FROM models WHERE model_id = ?').get('probe-a') as {
      context_window: number | null;
      context_window_source: string | null;
    };
    expect(row).toEqual({ context_window: 49152, context_window_source: 'error-exact' });
  });

  it('force probes a known row but never writes over it', async () => {
    const result = await runContextWindowProbe({
      dryRun: false,
      force: true,
      models: [{ platform: 'nvidia', modelId: 'probe-b' }],
      callModel: exactErrorChat,
    });
    expect(result.models[0].status).toBe('probed');
    expect(result.models[0].writeSkipped).toBe('known-window');
    const row = getDb().prepare('SELECT context_window FROM models WHERE model_id = ?').get('probe-b') as { context_window: number | null };
    expect(row.context_window).toBe(131072);
  });

  it('dryRun + force reports writeSkipped, not wouldWrite (review R1 P1-2)', async () => {
    const result = await runContextWindowProbe({
      dryRun: true,
      force: true,
      models: [{ platform: 'nvidia', modelId: 'probe-b' }],
      callModel: exactErrorChat,
    });
    expect(result.models[0].status).toBe('probed');
    expect(result.models[0].conclusion).toBe('window');
    expect(result.models[0].window).toBe(49152);
    // A real run would not write this (known row); the dry run must
    // prefigure that exactly, not report wouldWrite.
    expect(result.models[0].wouldWrite).toBeUndefined();
    expect(result.models[0].writeSkipped).toBe('known-window');
    // One probed model × the full ladder ceiling (32K+64K+128K+256K).
    expect(result.estimatedMaxInputTokens).toBe(32768 + 65536 + 131072 + 262144);
  });

  it('matches platform/model case-insensitively and echoes the stored spelling (review R1 P2-4)', async () => {
    getDb().prepare(
      `INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, enabled)
       VALUES ('nvidia', 'probe-c', 'M', 50, 50, NULL, NULL, 1)`,
    ).run();
    const result = await runContextWindowProbe({
      dryRun: true,
      models: [
        { platform: 'NVIDIA', modelId: 'Probe-C' },
        // Same row in a different case: dedup must collapse it.
        { platform: 'nvidia', modelId: 'probe-c' },
        // A known row in the wrong case must find the row (known-window),
        // not report not-in-catalog.
        { platform: 'NVIDIA', modelId: 'PROBE-A' },
      ],
      callModel: exactErrorChat,
    });
    expect(result.probed).toBe(1);
    expect(result.skipped).toBe(1);
    expect(result.models[0]).toMatchObject({
      status: 'probed',
      platform: 'nvidia',
      modelId: 'probe-c',
    });
    expect(result.models[1].skipReason).toBe('known-window');
  });

  it('enforces the per-run model cap in the service, not only at the route (review R2 P2)', async () => {
    const models = Array.from({ length: 11 }, (_, i) => ({ platform: 'nvidia', modelId: `probe-cap-${i}` }));
    await expect(runContextWindowProbe({ dryRun: true, models, callModel: exactErrorChat })).rejects.toThrow(
      'at most 10 models per probe run, got 11',
    );
  });

  it('counts distinct models for the cap, not raw request entries (review R3 P2-7)', async () => {
    const models = Array.from({ length: 10 }, (_, i) => ({ platform: 'nvidia', modelId: `probe-cap-${i}` }));
    models.push({ platform: 'NVIDIA', modelId: 'PROBE-CAP-0' });
    const result = await runContextWindowProbe({ dryRun: true, models, callModel: exactErrorChat });
    expect(result.models).toHaveLength(10);
    expect(result.skipped).toBe(10);
  });

  it('a platform-rate-limited skip echoes the stored spelling (review R2 P2)', async () => {
    // INSERT OR IGNORE: this test must not depend on the earlier
    // case-insensitivity test having inserted probe-c (review R3 P2-3).
    getDb().prepare(
      `INSERT OR IGNORE INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, enabled)
       VALUES ('nvidia', 'probe-c', 'M', 50, 50, NULL, NULL, 1)`,
    ).run();
    getDb().prepare(
      `INSERT OR IGNORE INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, context_window, paid_input_per_m, enabled)
       VALUES ('nvidia', 'probe-e', 'M', 50, 50, NULL, NULL, 1)`,
    ).run();
    const rateLimitChat = async (_platform: string, modelId: string, _id: number, prompt: string): Promise<ProbeStepCall> => {
      if (modelId === 'probe-c') {
        return { ok: false, latencyMs: 10, httpStatus: 429, error: 'API error 429: Too Many Requests' };
      }
      const marker = prompt.match(/PROBE-MARK-[0-9a-f]+/)?.[0] ?? '';
      return { ok: true, latencyMs: 10, text: marker };
    };
    const result = await runContextWindowProbe({
      dryRun: true,
      models: [
        { platform: 'NVIDIA', modelId: 'Probe-C' },
        { platform: 'NVIDIA', modelId: 'Probe-E' },
      ],
      callModel: rateLimitChat,
    });
    expect(result.probed).toBe(1);
    expect(result.skipped).toBe(1);
    expect(result.models[0].conclusion).toBe('rate-limited');
    // Requested as 'Probe-E' on 'NVIDIA': the skip echoes the stored row.
    expect(result.models[1]).toMatchObject({
      status: 'skipped',
      skipReason: 'platform-rate-limited',
      platform: 'nvidia',
      modelId: 'probe-e',
    });
  });
});

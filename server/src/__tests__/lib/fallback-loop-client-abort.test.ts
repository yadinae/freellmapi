import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { initDb, getDb } from '../../db/index.js';
import { runFallbackLoop, newFallbackState, type FallbackState } from '../../lib/fallback-loop.js';
import { isClientAbortError, newClientAbortError, isRetryableError } from '../../lib/error-classify.js';
import { acquireLease, releaseLease, resetLeases, inFlightForKey } from '../../services/ratelimit.js';
import type { RouteResult } from '../../services/router.js';

/**
 * Client-abort semantics in the shared fallback loop (P1 AbortSignal work):
 * when the gateway's OWN client hangs up, the composed fetch signal rejects
 * the in-flight attempt with the marked error from newClientAbortError. That
 * throw must stop the ladder immediately, release the in-flight lease via the
 * existing finally, and leave NO provider-failure trace — no cooldown, no
 * skip-key entry, no logFailure row, no exhaustion render. What it DOES leave
 * (#752) is a 'canceled' requests row, so the dashboard shows the request
 * happened; stats/scoring queries exclude that status everywhere.
 */

let keySeq = 900;
function leasedRoute(): { route: RouteResult; keyId: number } {
  const keyId = ++keySeq;
  const id = acquireLease('fake', 'fake-model', keyId, 100);
  return {
    keyId,
    route: {
      provider: {} as any,
      modelId: 'fake-model',
      modelDbId: 900000 + keyId,
      apiKey: 'test-key',
      keyId,
      platform: 'fake',
      displayName: 'Fake Model',
      rpdLimit: null,
      tpdLimit: null,
      release: () => releaseLease(id),
    },
  };
}

function hooks(state: FallbackState, overrides: Record<string, unknown>) {
  return {
    state,
    timeBudgetMs: 0,
    logFailure: vi.fn(),
    onFatal: vi.fn(),
    onRoutingExhausted: vi.fn(),
    onExhausted: vi.fn(),
    ...overrides,
  } as any;
}

describe('fallback loop on client abort', () => {
  beforeEach(() => {
    initDb(':memory:');
    resetLeases();
    vi.spyOn(console, 'log').mockImplementation(() => {});
  });

  afterEach(() => {
    resetLeases();
    vi.restoreAllMocks();
  });

  it('classifies the marked error as client-abort, and not as retryable', () => {
    const err = newClientAbortError();
    expect(isClientAbortError(err)).toBe(true);
    // Must never enter the retryable ladder as a provider failure.
    expect(isRetryableError(err)).toBe(false);
    // Ordinary aborts/timeouts keep their provider-timeout classification.
    expect(isClientAbortError(new DOMException('The operation was aborted (groq, chat, 15s)', 'AbortError'))).toBe(false);
  });

  it('stops the ladder immediately — no further attempts, nothing rendered', async () => {
    const state = newFallbackState();
    const dispatch = vi.fn(async () => { throw newClientAbortError(); });
    const h = hooks(state, {
      maxRetries: 5,
      route: () => leasedRoute().route,
      dispatch,
    });

    await runFallbackLoop(h);

    expect(dispatch).toHaveBeenCalledTimes(1);
    // The socket is gone: no exhaustion body, no fatal render, no error row.
    expect(h.logFailure).not.toHaveBeenCalled();
    expect(h.onFatal).not.toHaveBeenCalled();
    expect(h.onExhausted).not.toHaveBeenCalled();
    expect(h.onRoutingExhausted).not.toHaveBeenCalled();
  });

  it('releases the in-flight lease (mid-stream abort surfaces as a dispatch throw)', async () => {
    const state = newFallbackState();
    const { route, keyId } = leasedRoute();
    // Mirror a stream pump: one chunk is consumed, then the client hangs up
    // and the next upstream read rejects with the marked abort.
    async function* abortedStream() {
      yield { choices: [{ delta: { content: 'hel' } }] };
      throw newClientAbortError();
    }
    await runFallbackLoop(hooks(state, {
      route: () => route,
      dispatch: async () => {
        for await (const _chunk of abortedStream()) { /* pump until the abort */ }
        return 'done' as const;
      },
    }));

    expect(inFlightForKey('fake', keyId)).toBe(0);
  });

  it('records no cooldown, no skip entry, and no failure bookkeeping', async () => {
    const state = newFallbackState();
    const { route, keyId } = leasedRoute();
    await runFallbackLoop(hooks(state, {
      route: () => route,
      dispatch: async () => { throw newClientAbortError(); },
    }));

    // No cooldown row: a vanished client is not a provider-health signal.
    const cooldown = getDb().prepare('SELECT 1 FROM rate_limit_cooldowns WHERE platform = ? AND key_id = ?').get('fake', keyId);
    expect(cooldown).toBeUndefined();
    // No per-request skip state either — nothing was "tried and failed".
    expect(state.skipKeys.size).toBe(0);
    expect(state.skipModels.size).toBe(0);
  });

  it("writes a 'canceled' requests row so the abort is visible in the dashboard (#752)", async () => {
    const state = newFallbackState();
    const { route } = leasedRoute();
    await runFallbackLoop(hooks(state, {
      route: () => route,
      dispatch: async () => { throw newClientAbortError(); },
    }));

    const row = getDb().prepare(
      'SELECT id, platform, model_id, key_id, status, error FROM requests ORDER BY id DESC LIMIT 1',
    ).get() as any;
    expect(row).toMatchObject({ platform: 'fake', model_id: 'fake-model', status: 'canceled' });
    expect(row.error).toContain('client disconnected');
    expect(row.error).toContain('upstream request canceled');
    // The attempt trace persists too, keyed to the canceled row — pure aborts
    // used to leave no parent row and therefore no ladder either.
    const attempts = getDb().prepare('SELECT outcome FROM request_attempts WHERE request_id = ?').all(row.id) as any[];
    expect(attempts.map(a => a.outcome)).toEqual(['client_abort']);
  });

  // Classification-leak backstop (2026-12-27): the SOCKS body stream used
  // to surface Node's bare literal `aborted` when the client hung up,
  // marker lost, so the attempt logged an error row and benched the route
  // as a provider timeout. Even if a transport drops the marker again,
  // clientGone + an abort-like error is the same event: canceled, no bench.
  it('clientGone + bare `aborted` (marker leaked) is a canceled row, no bench', async () => {
    const state = newFallbackState();
    const { route, keyId } = leasedRoute();
    const dispatch = vi.fn(async () => { throw new Error('aborted'); });
    const h = hooks(state, {
      maxRetries: 5,
      clientGone: () => true,
      route: () => route,
      dispatch,
    });

    await runFallbackLoop(h);

    expect(dispatch).toHaveBeenCalledTimes(1);
    expect(h.logFailure).not.toHaveBeenCalled();
    expect(h.onExhausted).not.toHaveBeenCalled();
    const cooldown = getDb().prepare('SELECT 1 FROM rate_limit_cooldowns WHERE platform = ? AND key_id = ?').get('fake', keyId);
    expect(cooldown).toBeUndefined();
    const row = getDb().prepare(
      'SELECT status, error FROM requests ORDER BY id DESC LIMIT 1',
    ).get() as any;
    expect(row.status).toBe('canceled');
    expect(row.error).toContain('client disconnected');
  });

  it('clientGone + status-bearing error mentioning "aborted" keeps its bookkeeping', async () => {
    // An upstream HTTP failure whose body text contains "aborted" is
    // provider bookkeeping (here a 429 cooldown), not a teardown echo —
    // the structured status excludes it from the leak backstop.
    const state = newFallbackState();
    const { route, keyId } = leasedRoute();
    const dispatch = vi.fn(async () => {
      throw Object.assign(new Error('fake API error 429: request aborted by upstream rate limiter'), { status: 429 });
    });
    const h = hooks(state, {
      maxRetries: 1,
      clientGone: () => true,
      route: () => route,
      dispatch,
    });

    await runFallbackLoop(h);

    expect(h.logFailure).toHaveBeenCalledTimes(1);
    const cooldown = getDb().prepare('SELECT 1 FROM rate_limit_cooldowns WHERE platform = ? AND key_id = ?').get('fake', keyId);
    expect(cooldown).toBeDefined();
    const canceled = getDb().prepare(
      "SELECT 1 FROM requests WHERE status = 'canceled'",
    ).get();
    expect(canceled).toBeUndefined();
  });

  it('client present + bare `aborted` stays retryable with bench (unchanged)', async () => {
    const state = newFallbackState();
    const { route, keyId } = leasedRoute();
    const dispatch = vi.fn(async () => { throw new Error('aborted'); });
    const h = hooks(state, {
      maxRetries: 1,
      clientGone: () => false,
      route: () => route,
      dispatch,
    });

    await runFallbackLoop(h);

    expect(dispatch).toHaveBeenCalledTimes(1);
    expect(h.logFailure).toHaveBeenCalledTimes(1);
    expect(h.onExhausted).toHaveBeenCalledTimes(1);
    const cooldown = getDb().prepare('SELECT 1 FROM rate_limit_cooldowns WHERE platform = ? AND key_id = ?').get('fake', keyId);
    expect(cooldown).toBeDefined();
    const canceled = getDb().prepare(
      "SELECT 1 FROM requests WHERE status = 'canceled'",
    ).get();
    expect(canceled).toBeUndefined();
  });

  it('clientGone still stops the loop before the next attempt after an ordinary failure', async () => {
    // The pre-existing boundary: a NON-abort provider failure that lands after
    // the disconnect is still recorded normally, but the loop must not start
    // another attempt for a client that is gone.
    const state = newFallbackState();
    const dispatch = vi.fn(async () => {
      throw Object.assign(new Error('fake API error 429: rate limit'), { status: 429 });
    });
    let gone = false;
    await runFallbackLoop(hooks(state, {
      maxRetries: 5,
      clientGone: () => gone,
      route: () => leasedRoute().route,
      dispatch: async () => {
        gone = true; // client vanishes during the first attempt
        return dispatch();
      },
    }));

    expect(dispatch).toHaveBeenCalledTimes(1);
  });
});

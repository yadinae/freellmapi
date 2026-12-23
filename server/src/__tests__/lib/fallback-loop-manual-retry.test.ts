import { describe, it, expect, beforeAll, beforeEach, afterEach, vi } from 'vitest';

// Unit tests for the Phase 7 priority (manual) same-hop retry: a transient
// failure retries the same route once, sequentially, after a 3s pause
// (provider Retry-After <= 10s wins), before the loop moves to the next row;
// and for the whole-row skip on 429/401 in priority mode.

const { mockCheckKeyHealth } = vi.hoisted(() => ({ mockCheckKeyHealth: vi.fn() }));
vi.mock('../../services/health.js', () => ({
  checkKeyHealth: mockCheckKeyHealth,
  markKeyHealthyFromRequest: vi.fn(),
}));

import { initDb, getDb } from '../../db/index.js';
import {
  runFallbackLoop,
  newFallbackState,
  recordRetryableFailure,
  recordAuthFailure,
  resetEmptyCompletionStreaks,
  resetTruncationStreaks,
  type AttemptRecord,
  type FallbackHooks,
} from '../../lib/fallback-loop.js';
import { newHedgeAbortError } from '../../lib/error-classify.js';
import { currentUpstreamWatch } from '../../lib/upstream-watch.js';
import { isToolBenched, resetToolCapability } from '../../lib/tool-capability.js';
import { getAllPenalties } from '../../services/router.js';
import type { RouteResult } from '../../services/router.js';

// Distinct keyId AND modelDbId per fake route: the router's penalty map and
// the cooldown store are module-global, so shared ids would leak state across
// tests.
let keySeq = 100;
function fakeRoute(overrides: Partial<RouteResult> = {}): RouteResult {
  const n = ++keySeq;
  return {
    provider: {} as any, modelId: 'fake-model', modelDbId: 524000 + n, apiKey: 'k',
    keyId: n, platform: 'fake', displayName: 'Fake Model',
    rpdLimit: null, tpdLimit: null,
    ...overrides,
  };
}

function err429(retryAfterMs?: number): any {
  return Object.assign(new Error('API error 429: Rate limit reached'), { status: 429, ...(retryAfterMs !== undefined ? { retryAfterMs } : {}) });
}
function err404(): any {
  return Object.assign(new Error('API error 404: model not found'), { status: 404 });
}
function errEmpty(): any {
  return new Error('empty completion');
}

function hooksSkeleton(overrides: Partial<FallbackHooks>): FallbackHooks {
  return {
    state: newFallbackState(),
    timeBudgetMs: 0, // disabled unless a test opts in
    route: () => fakeRoute(),
    dispatch: async () => 'done',
    logFailure: () => {},
    onFatal: () => {},
    onRoutingExhausted: () => {},
    onExhausted: () => {},
    ...overrides,
  };
}

beforeAll(() => {
  process.env.ENCRYPTION_KEY = '0'.repeat(64);
  initDb(':memory:');
});

beforeEach(() => {
  mockCheckKeyHealth.mockReset();
  mockCheckKeyHealth.mockResolvedValue('invalid');
  getDb().prepare('DELETE FROM rate_limit_cooldowns').run();
  resetEmptyCompletionStreaks();
  resetTruncationStreaks();
  resetToolCapability();
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('priority same-hop retry (Phase 7)', () => {
  it('retries the same route once after a 3s pause, then succeeds', async () => {
    const route = fakeRoute({ strategy: 'priority' });
    const dispatch = vi.fn(async () => {
      if (dispatch.mock.calls.length === 1) throw err429();
      return 'done' as const;
    });
    const onExhausted = vi.fn();
    const attemptLog: AttemptRecord[] = [];
    const p = runFallbackLoop(hooksSkeleton({ route: () => route, dispatch, onExhausted, attemptLog }));

    await vi.advanceTimersByTimeAsync(0);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(2999);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(dispatch).toHaveBeenCalledTimes(2);
    // Same route object, same hop — not a re-route.
    expect(dispatch.mock.calls[0]![0]).toBe(route);
    expect(dispatch.mock.calls[1]![0]).toBe(route);
    await p;
    expect(onExhausted).not.toHaveBeenCalled();
    expect(attemptLog).toHaveLength(1);
    expect(attemptLog[0]).toMatchObject({ platform: 'fake', modelId: 'fake-model', errorClass: 'rate_limited' });
  });

  it('moves to the next row after the retry also fails, skipping the whole row', async () => {
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) throw err429();
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      state,
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
    }));

    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(3000);
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeA.modelDbId, routeB.modelDbId,
    ]);
    // Whole-row skip: the 429 ruled A out for the rest of the request.
    expect(state.skipModels.has(routeA.modelDbId)).toBe(true);
  });

  it('does not retry on a non-priority route', async () => {
    const routeA = fakeRoute({ strategy: 'balanced' });
    const routeB = fakeRoute({ strategy: 'balanced' });
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) throw err429();
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
    }));
    await p;
    expect(dispatch).toHaveBeenCalledTimes(2);
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeB.modelDbId,
    ]);
  });

  it('does not retry a non-transient failure in priority mode', async () => {
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) throw err404();
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
    }));
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeB.modelDbId,
    ]);
  });

  it('does not same-hop retry a connect timeout in priority mode (dead host, 2026-12-22 radeon)', async () => {
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) {
        const err = new TypeError('fetch failed (UND_ERR_CONNECT_TIMEOUT developer.amd.com.cn)');
        (err as any).cause = Object.assign(new Error('Connect Timeout Error'), { code: 'UND_ERR_CONNECT_TIMEOUT' });
        throw err;
      }
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
    }));
    await p;
    // Straight to the next row: no second dispatch on the unreachable host.
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeB.modelDbId,
    ]);
  });

  it('retries an empty completion in priority mode', async () => {
    const route = fakeRoute({ strategy: 'priority' });
    const dispatch = vi.fn(async () => {
      if (dispatch.mock.calls.length === 1) throw errEmpty();
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({ route: () => route, dispatch }));
    await vi.advanceTimersByTimeAsync(0);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(2999);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(dispatch).toHaveBeenCalledTimes(2);
    await p;
  });

  it('does not retry a skipBench empty completion (model behavior, not transient)', async () => {
    const route = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === route.modelDbId) throw Object.assign(errEmpty(), { skipBench: true });
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => (routed++ === 0 ? route : routeB),
      dispatch,
    }));
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      route.modelDbId, routeB.modelDbId,
    ]);
  });

  it('honors a provider Retry-After up to the 10s cap', async () => {
    const route = fakeRoute({ strategy: 'priority' });
    const dispatch = vi.fn(async () => {
      if (dispatch.mock.calls.length === 1) throw err429(8000);
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({ route: () => route, dispatch }));
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(7999);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(dispatch).toHaveBeenCalledTimes(2);
    await p;
  });

  it('caps a long Retry-After at 10s', async () => {
    const route = fakeRoute({ strategy: 'priority' });
    const dispatch = vi.fn(async () => {
      if (dispatch.mock.calls.length === 1) throw err429(30000);
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({ route: () => route, dispatch }));
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(9999);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(dispatch).toHaveBeenCalledTimes(2);
    await p;
  });

  it('does not retry when the attempt cap leaves no room', async () => {
    const route = fakeRoute({ strategy: 'priority' });
    const dispatch = vi.fn(async () => { throw err429(); });
    const onExhausted = vi.fn();
    await runFallbackLoop(hooksSkeleton({ route: () => route, dispatch, onExhausted, maxRetries: 1 }));
    expect(dispatch).toHaveBeenCalledTimes(1);
    expect(onExhausted).toHaveBeenCalledTimes(1);
  });

  it('does not retry when the wall budget cannot fit the pause plus a minimum dispatch run (P2-4)', async () => {
    // 3000ms pause + 1000ms minimum dispatch run = 4000ms > 3500ms budget.
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) throw err429();
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
      timeBudgetMs: 3500,
    }));
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeB.modelDbId,
    ]);
  });

  it('retries when the wall budget fits the pause plus the minimum dispatch run (P2-4)', async () => {
    // 3000ms pause + 1000ms minimum dispatch run = 4000ms < 4500ms budget.
    const route = fakeRoute({ strategy: 'priority' });
    const dispatch = vi.fn(async () => {
      if (dispatch.mock.calls.length === 1) throw err429();
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({ route: () => route, dispatch, timeBudgetMs: 4500 }));
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(3000);
    await p;
    expect(dispatch).toHaveBeenCalledTimes(2);
  });

  it('does not retry when the client disconnects during the pause', async () => {
    const route = fakeRoute({ strategy: 'priority' });
    const onExhausted = vi.fn();
    let gone = false;
    const dispatch = vi.fn(async () => { throw err429(); });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => route, dispatch, onExhausted,
      clientGone: () => gone,
    }));
    await vi.advanceTimersByTimeAsync(0);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1000);
    gone = true;
    await vi.advanceTimersByTimeAsync(2000);
    await p;
    expect(dispatch).toHaveBeenCalledTimes(1);
    expect(onExhausted).not.toHaveBeenCalled();
  });

  it('revalidates the dead key when the retry fails with a 401 (P2-1 round 3)', async () => {
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) {
        const count = dispatch.mock.calls.filter(c => (c[0] as RouteResult).modelDbId === routeA.modelDbId).length;
        if (count === 1) throw err429();
        throw Object.assign(new Error('API error 401: Unauthorized'), { status: 401 });
      }
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      state,
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
    }));
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(3000);
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeA.modelDbId, routeB.modelDbId,
    ]);
    // The retry 401 goes through recordAuthFailure: the dead key is queued
    // for immediate revalidation instead of waiting for the health cycle.
    expect(mockCheckKeyHealth).toHaveBeenCalledTimes(1);
    expect(mockCheckKeyHealth).toHaveBeenCalledWith(routeA.keyId);
  });

  it('learns a provider-quoted TPM limit from the retry 429 (P2-2 round 3)', async () => {
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    getDb().prepare(`
      INSERT INTO models (id, platform, model_id, display_name, intelligence_rank, speed_rank, size_label, monthly_token_budget, enabled, supports_vision, supports_tools, context_window, tpm_limit)
      VALUES (?, 'fake', 'fake-model', 'FAKE-MODEL', 3, 1, 'Large', '~50M', 1, 0, 1, NULL, 100000)
    `).run(routeA.modelDbId);
    const state = newFallbackState();
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) {
        const count = dispatch.mock.calls.filter(c => (c[0] as RouteResult).modelDbId === routeA.modelDbId).length;
        if (count === 1) throw err429();
        throw Object.assign(new Error('API error 429: TPM: Limit 30000'), { status: 429 });
      }
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      state,
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
    }));
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(3000);
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeA.modelDbId, routeB.modelDbId,
    ]);
    const row = getDb().prepare('SELECT tpm_limit AS v FROM models WHERE id = ?').get(routeA.modelDbId) as { v: number };
    expect(row.v).toBe(30000);
    // Still a single booking for the hop: the retry 429 is not re-penalised.
    const penalty = getAllPenalties().find(p => p.modelDbId === routeA.modelDbId);
    expect(penalty?.count).toBe(1);
    expect(penalty?.penalty).toBe(3);
  });

  it('notes a tool rejection from the retry 400 on a wantsTools request (P2-2 round 3)', async () => {
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    // One retry error notes once; three requests accumulate to the bench
    // threshold (TOOL_REJECTION_LIMIT = 3).
    for (let i = 0; i < 3; i++) {
      const state = newFallbackState();
      state.wantsTools = true;
      let routed = 0;
      const dispatch = vi.fn(async (r: RouteResult) => {
        if (r.modelDbId === routeA.modelDbId) {
          const count = dispatch.mock.calls.filter(c => (c[0] as RouteResult).modelDbId === routeA.modelDbId).length;
          if (count === 1) throw err429();
          throw Object.assign(new Error('API error 400: tools not supported'), { status: 400 });
        }
        return 'done' as const;
      });
      const p = runFallbackLoop(hooksSkeleton({
        state,
        route: () => (routed++ === 0 ? routeA : routeB),
        dispatch,
      }));
      await vi.advanceTimersByTimeAsync(0);
      await vi.advanceTimersByTimeAsync(3000);
      await p;
    }
    expect(isToolBenched('fake', 'fake-model', undefined)).toBe(true);
  });

  it('books the first failure when the retry fails with a different error (P2-1)', async () => {
    // First error 429, retry error 503: the hop must be booked as the 429
    // (whole-row skip + the heavier 429 penalty, counted once) — not as
    // the retry's 503 (platform skip + the light penalty).
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    let routed = 0;
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) {
        if (dispatch.mock.calls.filter(c => (c[0] as RouteResult).modelDbId === routeA.modelDbId).length === 1) throw err429();
        throw Object.assign(new Error('API error 503: unavailable'), { status: 503 });
      }
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      state,
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
    }));
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(3000);
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeA.modelDbId, routeB.modelDbId,
    ]);
    expect(state.skipModels.has(routeA.modelDbId)).toBe(true);
    const penalty = getAllPenalties().find(p => p.modelDbId === routeA.modelDbId);
    expect(penalty?.count).toBe(1);
    expect(penalty?.penalty).toBe(3); // PENALTY_PER_429, not the 503's +1
    // Round-2 P2-1: the retry error's routing signals still apply — the
    // retry 503 rules the platform out for the rest of the request, even
    // though its cooldown/penalty were not booked twice.
    expect(state.skipPlatforms.has('fake')).toBe(true);
  });

  it('does not burn a retry when the breaker would trip on this failure (P2-2)', async () => {
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    let routed = 0;
    const onExhausted = vi.fn();
    const dispatch = vi.fn(async (r: RouteResult) => {
      if (r.modelDbId === routeA.modelDbId) throw err429();
      return 'done' as const;
    });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
      onExhausted,
      breakerLimit: 1,
    }));
    await p;
    expect(dispatch).toHaveBeenCalledTimes(1);
    expect(onExhausted).toHaveBeenCalledTimes(1);
  });

  it('a retry that stalls after opening a stream is silent-capped as a 504 (P2-5b round 2)', async () => {
    // The retry opens a stream and then sends no bytes: the rebuilt watch's
    // silent cap must fire (not the stale first-dispatch state), synthesize
    // the 504 stall error, and fail over to the next row.
    const routeA = fakeRoute({ strategy: 'priority' });
    const routeB = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    let routed = 0;
    let ctrl = new AbortController();
    const abortInFlight = vi.fn(() => { ctrl.abort(newHedgeAbortError()); ctrl = new AbortController(); });
    const onExhausted = vi.fn();
    const attemptLog: AttemptRecord[] = [];
    const dispatch = vi.fn()
      .mockImplementationOnce(async () => {
        // The first dispatch opens a stream (spending the watch) and then
        // fails fast: on pre-fix code the retry reuses this spent watch, so
        // its opened() is a no-op and the retry stalls forever. The fix
        // rebuilds the watch before the retry.
        currentUpstreamWatch()?.opened(60_000);
        throw err429();
      })
      .mockImplementationOnce(async () => {
        currentUpstreamWatch()?.opened(60_000);
        return await new Promise((_resolve, reject) => {
          ctrl.signal.addEventListener('abort', () => reject(newHedgeAbortError()), { once: true });
        });
      })
      .mockImplementation(async () => 'done' as const);
    const p = runFallbackLoop(hooksSkeleton({
      state,
      route: () => (routed++ === 0 ? routeA : routeB),
      dispatch,
      onExhausted,
      attemptLog,
      streaming: true,
      attemptSilentMs: 100,
      abortInFlight,
    }));
    await vi.advanceTimersByTimeAsync(0);
    expect(dispatch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(3000);
    expect(dispatch).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(100);
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeA.modelDbId, routeB.modelDbId,
    ]);
    expect(onExhausted).not.toHaveBeenCalled();
    // Two aborts: the first dispatch's stale silent timer firing mid-pause
    // (harmless — nothing is listening then), then the retry's fresh cap.
    expect(abortInFlight).toHaveBeenCalledTimes(2);
    expect(attemptLog).toHaveLength(2);
    expect(attemptLog[0]).toMatchObject({ errorClass: 'rate_limited' });
    expect(attemptLog[1]).toMatchObject({ errorClass: 'timeout' });
    // The 504's routing skips apply without a second booking.
    expect(state.skipPlatforms.has('fake')).toBe(true);
    const penalty = getAllPenalties().find(p => p.modelDbId === routeA.modelDbId);
    expect(penalty?.count).toBe(1);
    expect(penalty?.penalty).toBe(3);
  });

  it('a stalled retry dispatch is hedge-aborted at the remaining wall budget (P1-1)', async () => {
    // Real timers: the 3s pause plus the ~2s remaining budget are wall-clock.
    // On the pre-fix code the retry dispatch has no hedge timer (attempt 0
    // never arms one), so this test hangs and times out there.
    vi.useRealTimers();
    const hedgeAbort = new AbortController();
    const route = fakeRoute({ strategy: 'priority' });
    const onExhausted = vi.fn();
    const dispatch = vi.fn()
      .mockImplementationOnce(async () => { throw err429(); })
      .mockImplementationOnce(async () => {
        return await new Promise((_resolve, reject) => {
          hedgeAbort.signal.addEventListener('abort', () => reject(newHedgeAbortError()), { once: true });
        });
      });
    const p = runFallbackLoop(hooksSkeleton({
      route: () => route, dispatch, onExhausted,
      timeBudgetMs: 5000,
      maxRetries: 5,
      abortInFlight: () => hedgeAbort.abort(newHedgeAbortError()),
    }));
    await p;
    expect(dispatch).toHaveBeenCalledTimes(2);
    expect(onExhausted).toHaveBeenCalledTimes(1);
    expect(onExhausted.mock.calls[0][1].timedOut).toBe(true);
  }, 15000);
});

describe('priority whole-row skip on 429/401 (Phase 7)', () => {
  it('recordRetryableFailure rules out the whole model on a priority 429', () => {
    const route = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    recordRetryableFailure(route, err429(), state);
    expect(state.skipModels.has(route.modelDbId)).toBe(true);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });

  it('recordRetryableFailure keeps the sibling-key path on a non-priority 429', () => {
    const route = fakeRoute({ strategy: 'balanced' });
    const state = newFallbackState();
    recordRetryableFailure(route, err429(), state);
    expect(state.skipModels.has(route.modelDbId)).toBe(false);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });

  it('recordRetryableFailure does not rule out the row on a priority 5xx', () => {
    const route = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    recordRetryableFailure(route, Object.assign(new Error('API error 503: unavailable'), { status: 503 }), state);
    expect(state.skipModels.has(route.modelDbId)).toBe(false);
  });

  it('recordAuthFailure rules out the whole model on a priority 401', () => {
    const route = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    recordAuthFailure(route, state, Object.assign(new Error('API error 401: Unauthorized'), { status: 401 }));
    expect(state.skipModels.has(route.modelDbId)).toBe(true);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });

  it('recordAuthFailure keeps the sibling-key path on a non-priority 401', () => {
    const route = fakeRoute({ strategy: 'balanced' });
    const state = newFallbackState();
    recordAuthFailure(route, state, Object.assign(new Error('API error 401: Unauthorized'), { status: 401 }));
    expect(state.skipModels.has(route.modelDbId)).toBe(false);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });

  it('recordAuthFailure keeps the sibling-key path on a priority 403 invalid-key (P2-5)', () => {
    // A 403 that merely says the key is invalid is dead-key evidence, but
    // the written intent covers 401 only — a sibling key for the same model
    // may still be valid, so the whole row stays.
    const route = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    recordAuthFailure(route, state, Object.assign(new Error('403 {"type":"auth_error","message":"Invalid API key"}'), { status: 403 }));
    expect(state.skipModels.has(route.modelDbId)).toBe(false);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });

  it('recordAuthFailure keeps the sibling-key path on a status-less 403 "unauthorized" (P2-4 round 2)', () => {
    // No numeric status, but the message names a 403 — the 403 case, not a
    // 401, so it must not whole-row skip via the message fallback.
    const route = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    recordAuthFailure(route, state, new Error('403 Forbidden: unauthorized'));
    expect(state.skipModels.has(route.modelDbId)).toBe(false);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });

  it('recordAuthFailure still whole-row skips on a status-less 401 message', () => {
    const route = fakeRoute({ strategy: 'priority' });
    const state = newFallbackState();
    recordAuthFailure(route, state, new Error('401 Unauthorized'));
    expect(state.skipModels.has(route.modelDbId)).toBe(true);
  });

  it('recordAuthFailure does not treat provider codes 4030/14035 as HTTP 403 (P2-4 round 3)', () => {
    // STANDALONE_403 is word-bounded: a provider error code that merely
    // contains '403' (4030, 14035) must not flip the message into the 403
    // case, or a genuine 401 would lose its whole-row skip.
    for (const message of ['Provider code 4030: unauthorized', 'Error 14035: unauthorized']) {
      const route = fakeRoute({ strategy: 'priority' });
      const state = newFallbackState();
      recordAuthFailure(route, state, new Error(message));
      expect(state.skipModels.has(route.modelDbId)).toBe(true);
    }
  });
});

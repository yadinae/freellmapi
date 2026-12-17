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

  it('does not retry when the wall budget cannot fit the pause', async () => {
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
      timeBudgetMs: 1000,
    }));
    await p;
    expect(dispatch.mock.calls.map(c => (c[0] as RouteResult).modelDbId)).toEqual([
      routeA.modelDbId, routeB.modelDbId,
    ]);
  });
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
    recordAuthFailure(route, state);
    expect(state.skipModels.has(route.modelDbId)).toBe(true);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });

  it('recordAuthFailure keeps the sibling-key path on a non-priority 401', () => {
    const route = fakeRoute({ strategy: 'balanced' });
    const state = newFallbackState();
    recordAuthFailure(route, state);
    expect(state.skipModels.has(route.modelDbId)).toBe(false);
    expect(state.skipKeys.has(`fake:fake-model:${route.keyId}`)).toBe(true);
  });
});

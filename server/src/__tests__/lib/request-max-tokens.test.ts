import { describe, it, expect, beforeEach, vi } from 'vitest';
import type { NextFunction, Request, Response } from 'express';

// 2026-12-25: requests rows record the client's requested max_tokens and the
// upstream's reasoning_tokens so empty-completion shapes (reasoning eats the
// whole output budget, finish_reason=length, no content) are diagnosable
// from the analytics table. Observability only; NULL when unset/unreported.

vi.mock('../../services/request-retention.js', () => ({
  pruneRequestAnalytics: vi.fn(),
}));

import { initDb, getDb } from '../../db/index.js';
import { logRequest } from '../../lib/request-log.js';
import { clientContextMiddleware, setRequestMaxTokens } from '../../lib/client-context.js';
import { emptyCompletionError, reasoningTokensOf } from '../../lib/empty-turn.js';

interface RequestRow {
  max_tokens: number | null;
  reasoning_tokens: number | null;
}

function latestRequest(): RequestRow | undefined {
  return getDb().prepare(
    `SELECT max_tokens, reasoning_tokens FROM requests ORDER BY id DESC LIMIT 1`,
  ).get() as RequestRow | undefined;
}

// Run fn inside a request scope, the way the surfaces + logRequest see it.
function inRequestScope(fn: () => void): void {
  const req = { headers: {}, socket: { remoteAddress: '127.0.0.1' }, ip: '127.0.0.1' } as unknown as Request;
  clientContextMiddleware(req, {} as Response, fn as NextFunction);
}

describe('logRequest max_tokens / reasoning_tokens recording', () => {
  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
  });

  it('persists client max_tokens and upstream reasoning_tokens', () => {
    inRequestScope(() => {
      setRequestMaxTokens(1500);
      logRequest('nvidia', 'nemotron', 7, 'success', 465, 1500, 18000, null, null, null, null, 'http', null, 1420);
    });
    expect(latestRequest()).toEqual({ max_tokens: 1500, reasoning_tokens: 1420 });
  });

  it('writes NULL max_tokens when the client set none', () => {
    inRequestScope(() => {
      setRequestMaxTokens(undefined);
      logRequest('nvidia', 'nemotron', 7, 'success', 465, 900, 3000, null, null, null, null, 'http', null, 120);
    });
    expect(latestRequest()).toEqual({ max_tokens: null, reasoning_tokens: 120 });
  });

  it('treats non-positive max_tokens as no limit (NULL)', () => {
    inRequestScope(() => {
      setRequestMaxTokens(-1);
      logRequest('nvidia', 'nemotron', 7, 'error', 465, 0, 3000, 'boom', null, null, null, 'http');
    });
    expect(latestRequest()).toEqual({ max_tokens: null, reasoning_tokens: null });
  });

  it('writes NULL reasoning_tokens when upstream reported no breakdown', () => {
    inRequestScope(() => {
      setRequestMaxTokens(256);
      logRequest('groq', 'llama', 7, 'success', 10, 5, 120, null, null, null, null, 'http');
    });
    expect(latestRequest()).toEqual({ max_tokens: 256, reasoning_tokens: null });
  });

  it('empty-completion error row carries the attempt reasoning_tokens', () => {
    const err = emptyCompletionError('Nemotron', {
      reasoning: 'thinking…',
      finishReason: 'length',
      reasoningTokens: 1498,
    });
    expect(reasoningTokensOf(err)).toBe(1498);
    inRequestScope(() => {
      setRequestMaxTokens(1500);
      logRequest('nvidia', 'nemotron', 7, 'error', 465, 0, 18000, err.message, null, null, null, 'http', null, reasoningTokensOf(err));
    });
    expect(latestRequest()).toEqual({ max_tokens: 1500, reasoning_tokens: 1498 });
  });

  it('reasoningTokensOf is NULL for errors without a usage breakdown', () => {
    expect(reasoningTokensOf(new Error('boom'))).toBeNull();
    expect(reasoningTokensOf(emptyCompletionError('X', { reasoning: 't' }))).toBeNull();
    expect(reasoningTokensOf(null)).toBeNull();
  });

  it('non-numeric max_tokens from an untyped surface records NULL, never throws', () => {
    inRequestScope(() => {
      setRequestMaxTokens([1500] as unknown as number);
      logRequest('google', 'gemini', 7, 'success', 10, 5, 120, null, null, null, null, 'http');
    });
    expect(latestRequest()).toEqual({ max_tokens: null, reasoning_tokens: null });
  });

  it('outside a request scope both default to NULL', () => {
    logRequest('groq', 'llama', 7, 'success', 10, 5, 120, null);
    expect(latestRequest()).toEqual({ max_tokens: null, reasoning_tokens: null });
  });
});

import { describe, it, expect, beforeEach, afterEach } from 'vitest';

import { getDb, initDb } from '../../db/index.js';
import { resolvePin } from '../../lib/inbound-chat.js';
import { getStickyModel, setStickyModel } from '../../routes/proxy.js';
import { setRoutingStrategy } from '../../services/router.js';
import { addToActiveChain } from '../helpers/chain.js';
import type { ChatMessage } from '@freellmapi/shared/types.js';

// Phase 7 review P1-2: inbound-chat's resolvePin read the sticky-session
// preference unconditionally, so a priority-mode session's second turn went
// back to the previous model instead of the chain head — while the same
// request's retry/skip rules ran as manual. These tests pin the fix at the
// resolvePin level: sticky is ignored under priority, followed under
// balanced, and an explicit client pin still pins under priority.

const ORIGINAL_NODE_ENV = process.env.NODE_ENV;

function addModel(platform: string, modelId: string, priority: number): number {
  const db = getDb();
  db.prepare(`
    INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, size_label, monthly_token_budget, enabled, supports_vision, supports_tools, context_window)
    VALUES (?, ?, ?, 3, 1, 'Large', '~50M', 1, 0, 1, NULL)
  `).run(platform, modelId, modelId.toUpperCase());
  const id = (db.prepare('SELECT id FROM models WHERE platform = ? AND model_id = ?').get(platform, modelId) as { id: number }).id;
  db.prepare('INSERT INTO fallback_config (model_db_id, priority, enabled) VALUES (?, ?, 1)').run(id, priority);
  addToActiveChain(id, priority);
  return id;
}

const messages: ChatMessage[] = [
  { role: 'user', content: 'hi' },
  { role: 'assistant', content: 'hello' },
];

describe('inbound-chat resolvePin sticky suppression (Phase 7 P1-2)', () => {
  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    process.env.NODE_ENV = 'test';
    initDb(':memory:');
  });

  afterEach(() => {
    if (ORIGINAL_NODE_ENV === undefined) delete process.env.NODE_ENV; else process.env.NODE_ENV = ORIGINAL_NODE_ENV;
  });

  it('ignores the sticky preference under priority, follows it under balanced', () => {
    addModel('fake', 'head-model', 1);
    const stickyId = addModel('fake', 'sticky-model', 2);
    setStickyModel(messages, stickyId, 'sess-1');
    expect(getStickyModel(messages, 'sess-1')).toBe(stickyId);

    setRoutingStrategy('balanced');
    expect(resolvePin('auto', messages, 'sess-1').preferredModel).toBe(stickyId);

    setRoutingStrategy('priority');
    expect(resolvePin('auto', messages, 'sess-1').preferredModel).toBeUndefined();
  });

  it('keeps an explicit group pin under priority (via the strict chain)', () => {
    addModel('fake', 'head-model', 1);
    const pinnedId = addModel('fake', 'pinned-model', 2);
    setStickyModel(messages, pinnedId, 'sess-1');
    setRoutingStrategy('priority');
    const pin = resolvePin('pinned-model', messages, 'sess-1');
    // Unify is always on: a named model pins via the strict group chain, not
    // via preferredModel. The sticky member is suppressed, but the chain
    // itself still pins routing to the named model.
    expect(pin.strictChain?.some(r => r.model_db_id === pinnedId)).toBe(true);
    expect(pin.pinnedLabel).toBe('pinned-model');
  });
});

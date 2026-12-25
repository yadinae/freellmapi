// Migration: record client max_tokens + upstream reasoning_tokens on requests
// Created: 2026-12-25
//
// DOWN: reversible (DROP COLUMN)

import type { Db } from '../types.js';

function hasColumn(db: Db, table: string, column: string): boolean {
  const columns = db.prepare(`PRAGMA table_info(${table})`).all() as { name: string }[];
  return columns.some((candidate) => candidate.name === column);
}

// Observability only (2026-12-25 empty-completion investigation): reasoning
// models can spend the whole client output budget on hidden reasoning and
// return finish_reason=length with no content. Diagnosing that shape needs
// the client's requested max_tokens and the upstream's reasoning token count
// on the request row; neither was recorded. NULL = client set no max_tokens
// (or a non-positive "no limit"), upstream reported no reasoning breakdown,
// or the row predates this migration. No routing behaviour reads these.
export function up(db: Db): void {
  if (!hasColumn(db, 'requests', 'max_tokens')) {
    db.prepare('ALTER TABLE requests ADD COLUMN max_tokens INTEGER').run();
  }
  if (!hasColumn(db, 'requests', 'reasoning_tokens')) {
    db.prepare('ALTER TABLE requests ADD COLUMN reasoning_tokens INTEGER').run();
  }
}

export function down(db: Db): void {
  if (hasColumn(db, 'requests', 'reasoning_tokens')) {
    db.prepare('ALTER TABLE requests DROP COLUMN reasoning_tokens').run();
  }
  if (hasColumn(db, 'requests', 'max_tokens')) {
    db.prepare('ALTER TABLE requests DROP COLUMN max_tokens').run();
  }
}

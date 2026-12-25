import Database from 'better-sqlite3';
import { afterEach, describe, expect, it } from 'vitest';
import { up, down } from '../../../db/migrations/20261225_000001_request_max_tokens.js';

// 2026-12-25: the migration only adds max_tokens + reasoning_tokens to
// requests; a minimal stand-in table is enough to verify the roundtrip.
function makeDb(): Database.Database {
  const db = new Database(':memory:');
  db.exec(`
    CREATE TABLE requests (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      platform TEXT NOT NULL,
      model_id TEXT NOT NULL,
      key_id INTEGER,
      status TEXT NOT NULL
    );
    INSERT INTO requests (platform, model_id, status) VALUES ('nvidia', 'nemotron', 'success');
  `);
  return db;
}

function columns(db: Database.Database): string[] {
  return (db.prepare('PRAGMA table_info(requests)').all() as { name: string }[]).map((c) => c.name);
}

const dbs: Database.Database[] = [];
afterEach(() => {
  for (const db of dbs.splice(0)) db.close();
});

describe('request_max_tokens migration', () => {
  it('adds both columns, historical rows read NULL', () => {
    const db = makeDb();
    dbs.push(db);

    expect(columns(db)).not.toContain('max_tokens');
    up(db);
    expect(columns(db)).toContain('max_tokens');
    expect(columns(db)).toContain('reasoning_tokens');
    const row = db.prepare('SELECT max_tokens, reasoning_tokens FROM requests').get() as {
      max_tokens: number | null;
      reasoning_tokens: number | null;
    };
    expect(row).toEqual({ max_tokens: null, reasoning_tokens: null });
  });

  it('is idempotent — a second up() is a no-op', () => {
    const db = makeDb();
    dbs.push(db);

    up(db);
    up(db);
    expect(columns(db).filter((c) => c === 'max_tokens')).toHaveLength(1);
    expect(columns(db).filter((c) => c === 'reasoning_tokens')).toHaveLength(1);
  });

  it('down() drops both columns, and up() can add them back', () => {
    const db = makeDb();
    dbs.push(db);

    up(db);
    down(db);
    expect(columns(db)).not.toContain('max_tokens');
    expect(columns(db)).not.toContain('reasoning_tokens');

    up(db);
    expect(columns(db)).toContain('max_tokens');
    expect(columns(db)).toContain('reasoning_tokens');
  });
});

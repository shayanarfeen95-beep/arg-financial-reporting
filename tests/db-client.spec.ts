/**
 * The embedded database is brought up exactly once.
 *
 * A cold start is not one request. The browser asks for the page and the
 * router prefetches the sidebar's links at the same time, so `getDb` is called
 * several times before any of those calls has finished. If each of them opens
 * its own PGlite instance, only one is ever migrated and the last to finish
 * wins the singleton — leaving the app querying an empty database and failing
 * with `relation "users" does not exist`, which reads as a broken deployment
 * and is really a race.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { sql } from 'drizzle-orm';

const PREVIOUS = {
  inMemory: process.env.PGLITE_IN_MEMORY,
  databaseUrl: process.env.DATABASE_URL,
  demo: process.env.DEMO_MODE,
};

describe('getDb', () => {
  beforeEach(() => {
    vi.resetModules();
    process.env.PGLITE_IN_MEMORY = '1';
    delete process.env.DATABASE_URL;
    // Migrations only. Seeding is the same code path and would just make the
    // test slow — what is under test is how many databases get opened.
    delete process.env.DEMO_MODE;
  });

  afterEach(async () => {
    const { closeDb } = await import('@/lib/db/client');
    await closeDb().catch(() => {});
    if (PREVIOUS.inMemory === undefined) delete process.env.PGLITE_IN_MEMORY;
    else process.env.PGLITE_IN_MEMORY = PREVIOUS.inMemory;
    if (PREVIOUS.databaseUrl === undefined) delete process.env.DATABASE_URL;
    else process.env.DATABASE_URL = PREVIOUS.databaseUrl;
    if (PREVIOUS.demo === undefined) delete process.env.DEMO_MODE;
    else process.env.DEMO_MODE = PREVIOUS.demo;
  });

  it('opens and migrates one database for concurrent callers', async () => {
    const { getDb } = await import('@/lib/db/client');

    // Eight in-flight callers, none of them awaited before the others start.
    const instances = await Promise.all(Array.from({ length: 8 }, () => getDb()));

    expect(new Set(instances).size).toBe(1);

    // Every caller's handle must be usable, not just the one that happened to
    // run the migration.
    for (const db of instances) {
      const rows = await db.execute(sql`select count(*)::int as n from users`);
      expect(rows).toBeDefined();
    }
  });

  it('retries after a failed bootstrap instead of caching the failure', async () => {
    process.env.PGLITE_DATA_DIR = '/proc/definitely-not-writable';
    delete process.env.PGLITE_IN_MEMORY;

    const { getDb } = await import('@/lib/db/client');
    await expect(getDb()).rejects.toBeTruthy();

    process.env.PGLITE_IN_MEMORY = '1';
    delete process.env.PGLITE_DATA_DIR;
    // The module's memoised promise must have been cleared, or every later
    // request inherits the first failure for the life of the instance.
    await expect(getDb()).resolves.toBeDefined();
  });
});

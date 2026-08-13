/**
 * Database client.
 *
 * One schema, two drivers:
 *   - DATABASE_URL set  -> postgres-js against a real server (Neon in production)
 *   - DATABASE_URL unset -> PGlite, Postgres compiled to WASM, storing in ./.pgdata
 *
 * PGlite is real Postgres, so triggers, CHECK constraints, arrays and jsonb all
 * behave identically to production. That means the forecast-immutability trigger
 * and the ARG_TOTAL constraints are exercised by the local test suite, not just
 * asserted in a comment.
 */
import { drizzle as drizzlePglite, type PgliteDatabase } from 'drizzle-orm/pglite';
import { drizzle as drizzlePostgres, type PostgresJsDatabase } from 'drizzle-orm/postgres-js';
import * as schema from './schema';

export type Database = PgliteDatabase<typeof schema> | PostgresJsDatabase<typeof schema>;

/**
 * Next.js dev-mode hot reload re-evaluates modules; without a global singleton
 * every reload would open a second PGlite instance on the same data directory.
 */
const globalForDb = globalThis as unknown as {
  /**
   * Held as a promise, not a value. The database is only usable once it has
   * been created *and* brought up to schema, and callers race: a cold start
   * serves the page request and the router's prefetches at the same time. A
   * promise is what makes "somebody is already doing this, wait for them"
   * expressible — see `getDb`.
   */
  __argDb?: Promise<Database>;
  __argDbClose?: () => Promise<void>;
};

export const DATA_DIR = process.env.PGLITE_DATA_DIR ?? '.pgdata';

async function create(): Promise<Database> {
  const url = process.env.DATABASE_URL;

  if (url) {
    const { default: postgres } = await import('postgres');

    // Serverless changes the right pool shape. Each instance handles one
    // request at a time, so a pool of ten opens nine idle connections per
    // instance and exhausts Neon's connection limit under any real traffic.
    // `prepare: false` is required by pgbouncer in transaction mode, which is
    // what Neon's pooled endpoint runs.
    const serverless = Boolean(process.env.VERCEL);
    const client = postgres(url, {
      max: serverless ? 1 : 10,
      prepare: false,
      idle_timeout: serverless ? 20 : undefined,
      connect_timeout: 15,
    });

    globalForDb.__argDbClose = async () => {
      await client.end();
    };
    return drizzlePostgres(client, { schema });
  }

  const { PGlite } = await import('@electric-sql/pglite');
  // In-memory keeps the test suite hermetic; the dev server persists to disk.
  // Demo mode is always in-memory — a serverless filesystem is read-only, and
  // an instance that cannot write its data directory fails at import time with
  // an error that looks nothing like its cause.
  const dataDir =
    process.env.PGLITE_IN_MEMORY === '1' || isDemoMode() ? undefined : DATA_DIR;
  const client = await PGlite.create(dataDir);
  globalForDb.__argDbClose = async () => {
    await client.close();
  };
  return drizzlePglite(client, { schema });
}

/**
 * Demo mode.
 *
 * With `DEMO_MODE=1` and no `DATABASE_URL`, an instance brings up its own
 * in-memory Postgres, applies the real migrations and loads the seed on first
 * use. That makes the app explorable from a bare deployment with no database
 * provisioned — which is the only way a reviewer sees it before ARG's own
 * QuickBooks credentials exist.
 *
 * Two things are true of this mode and both matter:
 *
 *   - It is **ephemeral**. Each serverless instance holds its own copy, so a
 *     write in one request may not be visible to the next, and everything
 *     resets when the instance recycles. It is a demonstration, not a
 *     deployment.
 *   - It is **opt-in**. Setting `DATABASE_URL` takes precedence and this code
 *     never runs. A real deployment cannot accidentally end up seeded, and a
 *     seeded instance cannot be mistaken for one — the app labels it.
 *
 * The seed is the same deterministic dataset the test suite ties out against,
 * so the figures on a demo instance are the spec's published figures rather
 * than plausible-looking noise.
 */
export function isDemoMode(): boolean {
  return process.env.DEMO_MODE === '1' && !process.env.DATABASE_URL;
}

/**
 * Brings an embedded PGlite database up to schema, and seeds it in demo mode.
 *
 * Migration runs for *every* PGlite database, not only the demo one. Without
 * that, `pnpm install && pnpm dev` — which is what anyone actually types —
 * reaches a database with no tables, and the first-run screen fails on submit
 * with a 500. Requiring `db:migrate` first is a step that exists only because
 * the code did not do it, and the error it produces looks like a broken
 * application rather than a missing command.
 *
 * The migrator records what it has applied, so this is a no-op on every
 * subsequent start rather than repeated work.
 */
async function bootstrapEmbedded(db: Database, seed: boolean): Promise<void> {
  const { migrate } = await import('drizzle-orm/pglite/migrator');
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  await migrate(db as any, { migrationsFolder: 'lib/db/migrations' });

  if (!seed) return;
  const { seedDatabase } = await import('@/lib/seed/load');
  await seedDatabase(db, { quiet: true });
}

/** Creates the database and brings it up to schema. Runs exactly once. */
async function open(): Promise<Database> {
  const db = await create();
  try {
    if (!process.env.DATABASE_URL) {
      await bootstrapEmbedded(db, isDemoMode());
    } else {
      // A real database brings itself up to schema on first use. An operator
      // pointing at an empty Neon database should get a working app, not
      // "relation does not exist" on every route until they remember to run a
      // migration from their laptop.
      const { ensureSchema } = await import('./bootstrap');
      await ensureSchema(db);
    }
  } catch (error) {
    // Don't leave the half-open database behind for the retry to trip over.
    await globalForDb.__argDbClose?.().catch(() => {});
    globalForDb.__argDbClose = undefined;
    throw error;
  }
  return db;
}

export async function getDb(): Promise<Database> {
  // Everything — creating the instance as well as migrating and seeding it —
  // has to sit inside the memoised promise. Awaiting the creation first and
  // memoising only the bootstrap looks equivalent and is not: concurrent
  // callers each get past the `if` and each call `create()`, so a cold start
  // opens one PGlite instance per in-flight request. Only the first one is
  // ever migrated; the rest await *that* bootstrap, then overwrite the
  // singleton with their own empty database. The winner is whichever finished
  // last, and the app then fails with `relation "users" does not exist` —
  // which reads as a broken deployment and is actually this race. A cold start
  // reliably has several requests in flight, because the router prefetches the
  // sidebar's links alongside the page it is rendering.
  globalForDb.__argDb ??= open().catch((error) => {
    // A failed bootstrap must not be cached as done — the next request should
    // retry rather than serve an empty warehouse as if it were real.
    globalForDb.__argDb = undefined;
    throw error;
  });
  return globalForDb.__argDb;
}

/** Test/script teardown. Not used by the app. */
export async function closeDb(): Promise<void> {
  await globalForDb.__argDbClose?.();
  globalForDb.__argDb = undefined;
  globalForDb.__argDbClose = undefined;
}

export { schema };

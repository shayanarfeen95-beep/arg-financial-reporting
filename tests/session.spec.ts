/**
 * Session portability across instances.
 *
 * Demo mode is not one process. It is a serverless deployment, and every
 * instance brings up its own in-memory database from the same seed. A session
 * therefore has to survive being presented to an instance that did not mint it:
 * a different signing key, or a lookup that depends on a row only the minting
 * instance holds, logs the user out on their next navigation. That is what
 * these tests hold in place.
 *
 * The non-demo path is asserted alongside them, because the fix must not have
 * bought portability by dropping server-side revocation where it is real.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { eq } from 'drizzle-orm';
import type { Database } from '@/lib/db/client';
import { sessions, users } from '@/lib/db/schema';
import { createTestDb, type TestDb } from './helpers/db';

/** Stands in for the browser's cookie jar — one jar, many server instances. */
const jar = new Map<string, string>();

vi.mock('next/headers', () => ({
  cookies: async () => ({
    get: (name: string) => (jar.has(name) ? { name, value: jar.get(name)! } : undefined),
    set: (name: string, value: string) => void jar.set(name, value),
    delete: (name: string) => void jar.delete(name),
  }),
}));

/** The instance currently handling the request. Swapped mid-test. */
let current: Database;

vi.mock('@/lib/db/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/lib/db/client')>();
  return { ...actual, getDb: async () => current };
});

const CFO_EMAIL = 'cfo@westportfinancial.com';

/**
 * A fresh instance: its own database, seeded with the same accounts.
 *
 * Ids are `defaultRandom()`, so — exactly as in the real seed — the same person
 * carries a different `users.id` on every instance.
 */
async function startInstance(): Promise<TestDb> {
  const instance = await createTestDb();
  await instance.db.insert(users).values([
    {
      email: CFO_EMAIL,
      name: 'Westport Financial',
      role: 'CFO',
      canViewConsolidated: true,
      passwordHash: 'not-used-here',
    },
  ]);
  return instance;
}

async function userIdOn(db: Database): Promise<string> {
  const [row] = await db.select().from(users).where(eq(users.email, CFO_EMAIL)).limit(1);
  return row!.id;
}

describe('session portability', () => {
  let a: TestDb;
  let b: TestDb;

  beforeEach(async () => {
    jar.clear();
    vi.resetModules();
    a = await startInstance();
    b = await startInstance();
    current = a.db;
  });

  afterEach(async () => {
    await a.close();
    await b.close();
    delete process.env.DEMO_MODE;
    delete process.env.DATABASE_URL;
  });

  describe('demo mode', () => {
    beforeEach(() => {
      process.env.DEMO_MODE = '1';
      delete process.env.DATABASE_URL;
    });

    it('accepts a cookie on an instance that did not mint it', async () => {
      const { createSession, getSessionUser } = await import('@/lib/auth/session');

      current = a.db;
      await createSession(await userIdOn(a.db));
      expect(await getSessionUser()).not.toBeNull();

      // The next navigation is routed to a second instance. Before the fix this
      // is where the user was bounced to /login.
      current = b.db;
      const user = await getSessionUser();

      expect(user?.email).toBe(CFO_EMAIL);
      expect(user?.role).toBe('CFO');
      // Resolved against *this* instance's row, not the id the token carries.
      expect(user?.id).toBe(await userIdOn(b.db));
      expect(user?.id).not.toBe(await userIdOn(a.db));
    });

    it('accepts a cookie minted by an earlier process', async () => {
      const first = await import('@/lib/auth/session');
      await first.createSession(await userIdOn(a.db));

      // A fresh module registry is a fresh process: a per-process random signing
      // key would not survive this.
      vi.resetModules();
      const second = await import('@/lib/auth/session');

      expect((await second.getSessionUser())?.email).toBe(CFO_EMAIL);
    });

    it('still rejects a cookie signed with another key', async () => {
      const { createSession } = await import('@/lib/auth/session');
      await createSession(await userIdOn(a.db));

      // A different deployment derives a different key from its own id.
      process.env.VERCEL_DEPLOYMENT_ID = 'dpl_some_other_deployment';
      vi.resetModules();
      const other = await import('@/lib/auth/session');

      expect(await other.getSessionUser()).toBeNull();
      delete process.env.VERCEL_DEPLOYMENT_ID;
    });

    it('signs out', async () => {
      const { createSession, destroySession, getSessionUser } = await import('@/lib/auth/session');
      await createSession(await userIdOn(a.db));

      // Signing out from whichever instance takes the request still clears it.
      current = b.db;
      await destroySession();

      expect(await getSessionUser()).toBeNull();
    });
  });

  describe('a real deployment', () => {
    beforeEach(() => {
      delete process.env.DEMO_MODE;
      // One database, shared. `getDb` is mocked, so this only flips the app out
      // of demo mode.
      process.env.DATABASE_URL = 'postgres://not-connected';
    });

    it('keeps the session revocable server-side', async () => {
      const { createSession, getSessionUser } = await import('@/lib/auth/session');
      await createSession(await userIdOn(a.db));
      expect(await getSessionUser()).not.toBeNull();

      await a.db.delete(sessions);

      // Deleting the row must still end the session — the token being intact and
      // unexpired is not enough outside demo mode.
      expect(await getSessionUser()).toBeNull();
    });

    it('rejects a deactivated account', async () => {
      const { createSession, getSessionUser } = await import('@/lib/auth/session');
      await createSession(await userIdOn(a.db));

      await a.db.update(users).set({ isActive: false }).where(eq(users.email, CFO_EMAIL));

      expect(await getSessionUser()).toBeNull();
    });
  });
});

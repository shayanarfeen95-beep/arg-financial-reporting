/**
 * Session handling.
 *
 * A signed JWT in an httpOnly cookie, backed by a `sessions` row so a session
 * can be revoked server-side. Deliberately small and dependency-light: the
 * identity provider is pluggable (§14.3 open item 5 leaves the access model to
 * Westport), and adding Google Workspace SSO later means adding a second way to
 * mint the same session, not replacing this.
 */
import 'server-only';
import { cookies } from 'next/headers';
import { eq, sql } from 'drizzle-orm';
import { SignJWT, jwtVerify } from 'jose';
import { createHash } from 'node:crypto';
import { getDb, isDemoMode, type Database } from '@/lib/db/client';
import { sessions, users, userDivisionAccess } from '@/lib/db/schema';

const COOKIE_NAME = 'arg_session';
const SESSION_DAYS = 7;

export type Role = 'ADMIN' | 'CFO' | 'EXECUTIVE' | 'DIVISION_MANAGER' | 'VIEWER';

export interface SessionUser {
  id: string;
  email: string;
  name: string;
  role: Role;
  /** true = may see ARG Total and every division. */
  canViewConsolidated: boolean;
  /** Division codes this user is entitled to. Empty when consolidated. */
  divisionCodes: string[];
}

/**
 * Signing key for the session token.
 *
 * A fresh clone runs with `pnpm db:migrate && pnpm db:seed && pnpm dev` and no
 * configuration at all — the same reason the database defaults to embedded
 * PGlite. Outside development the absence of a real secret is fatal: a
 * predictable signing key would let anyone mint a session.
 */
const DEV_FALLBACK_SECRET = 'arg-development-only-secret-do-not-use-in-production';

/**
 * Signing key for a demo instance with no secret configured.
 *
 * This was a per-process random key, and that quietly broke the app: demo mode
 * runs serverless, so a deployment is several instances, each with its own
 * process and therefore its own key. The instance that handled the sign-in was
 * the only one that could verify the cookie it minted. The redirect straight
 * after login usually landed back on that same warm instance — so Executive
 * opened — and the next navigation went to a second instance, where
 * `jwtVerify` threw and the user was bounced to /login mid-session.
 *
 * The key therefore has to be identical across every instance of a deployment
 * and different between deployments, which is what a deployment identifier
 * already is. It is not a secret, and it does not need to be: demo mode is
 * in-memory seed data, and the seeded accounts and their shared password are
 * published in this repository — there is no access to forge that signing in
 * would not also grant. A real deployment never reaches this branch, because
 * demo mode requires DATABASE_URL to be unset and AUTH_SECRET takes precedence.
 */
function demoSecret(): Uint8Array {
  const deployment =
    process.env.VERCEL_DEPLOYMENT_ID ??
    process.env.VERCEL_GIT_COMMIT_SHA ??
    process.env.VERCEL_URL ??
    'local';
  return new Uint8Array(
    createHash('sha256').update(`arg-demo-session-key:${deployment}`).digest(),
  );
}

function secret(): Uint8Array {
  const value = process.env.AUTH_SECRET;
  if (!value) {
    if (isDemoMode()) return demoSecret();
    if (process.env.NODE_ENV === 'production') {
      throw new Error(
        'AUTH_SECRET is not set. Generate one with `openssl rand -base64 48` and set it in the environment before deploying.',
      );
    }
    return new TextEncoder().encode(DEV_FALLBACK_SECRET);
  }
  return new TextEncoder().encode(value);
}

interface SessionClaims {
  /** The `sessions` row backing this token, for server-side revocation. */
  sid?: string;
  uid?: string;
  /**
   * The signed-in address. Carried so a demo instance can identify the user
   * without the id — see `findUser`.
   */
  email?: string;
}

export async function createSession(userId: string): Promise<void> {
  const db = await getDb();
  const expiresAt = new Date(Date.now() + SESSION_DAYS * 24 * 60 * 60 * 1000);

  const [account] = await db
    .select({ email: users.email })
    .from(users)
    .where(eq(users.id, userId))
    .limit(1);
  if (!account) throw new Error('failed to create session: no such user');

  const [row] = await db.insert(sessions).values({ userId, expiresAt }).returning();
  if (!row) throw new Error('failed to create session');

  const token = await new SignJWT({ sid: row.id, uid: userId, email: account.email })
    .setProtectedHeader({ alg: 'HS256' })
    .setIssuedAt()
    .setExpirationTime(expiresAt)
    .sign(secret());

  const store = await cookies();
  store.set(COOKIE_NAME, token, {
    httpOnly: true,
    secure: process.env.NODE_ENV === 'production',
    sameSite: 'lax',
    path: '/',
    expires: expiresAt,
  });
}

export async function destroySession(): Promise<void> {
  const store = await cookies();
  const token = store.get(COOKIE_NAME)?.value;
  if (token) {
    try {
      const { payload } = await jwtVerify(token, secret());
      const { sid } = payload as unknown as SessionClaims;
      if (sid) {
        const db = await getDb();
        await db.delete(sessions).where(eq(sessions.id, sid));
      }
    } catch {
      // An unverifiable cookie is already useless; just clear it.
    }
  }
  store.delete(COOKIE_NAME);
}

/**
 * Resolves the account a token refers to.
 *
 * By id first, which is what the token carries and what a real deployment
 * always matches on. Email is the fallback, and it exists for demo mode: every
 * instance seeds its own in-memory database, and the seed's user ids are
 * generated per insert, so the id in a cookie names the right person only on
 * the instance that issued it. Email is the seed's stable identity — it is
 * uniquely indexed, and it is what the sign-in form matches on.
 */
async function findUser(db: Database, claims: SessionClaims) {
  if (claims.uid) {
    const [byId] = await db.select().from(users).where(eq(users.id, claims.uid)).limit(1);
    if (byId) return byId;
  }
  if (claims.email) {
    const [byEmail] = await db
      .select()
      .from(users)
      .where(sql`lower(${users.email}) = lower(${claims.email})`)
      .limit(1);
    if (byEmail) return byEmail;
  }
  return undefined;
}

/** Returns the signed-in user, or null. Never throws on a bad cookie. */
export async function getSessionUser(): Promise<SessionUser | null> {
  const store = await cookies();
  const token = store.get(COOKIE_NAME)?.value;
  if (!token) return null;

  let claims: SessionClaims;
  let expiresAt: number;
  try {
    const { payload } = await jwtVerify(token, secret());
    claims = payload as unknown as SessionClaims;
    // jwtVerify has already rejected an expired token; this is the same instant
    // the cookie was minted with, and it is what stands in for the `sessions`
    // row's expiry in demo mode.
    expiresAt = (payload.exp ?? 0) * 1000;
  } catch {
    return null;
  }

  const db = await getDb();

  // The `sessions` row is what makes a session revocable server-side, and a
  // real deployment must have one. A demo instance cannot: the row lives in the
  // in-memory database of whichever instance handled the sign-in, so requiring
  // it here would reject a perfectly good cookie on every other instance — the
  // rest of the bug this comment's sibling in `demoSecret` describes. The token
  // carries its own expiry, and a demo instance has nothing to revoke.
  if (!isDemoMode()) {
    if (!claims.sid) return null;
    const [session] = await db.select().from(sessions).where(eq(sessions.id, claims.sid)).limit(1);
    if (!session || session.expiresAt.getTime() < Date.now()) return null;
    // The row is the authority here, and only the row: dropping the email
    // keeps the identity strictly the one the session was issued against,
    // rather than whoever holds that address now.
    claims = { uid: session.userId };
  } else if (expiresAt < Date.now()) {
    return null;
  }

  const user = await findUser(db, claims);
  if (!user || !user.isActive) return null;

  const access = await db
    .select({ divisionCode: userDivisionAccess.divisionCode })
    .from(userDivisionAccess)
    .where(eq(userDivisionAccess.userId, user.id));

  return {
    id: user.id,
    email: user.email,
    name: user.name,
    role: user.role as Role,
    canViewConsolidated: user.canViewConsolidated,
    divisionCodes: access.map((a) => a.divisionCode),
  };
}

/** For routes that must have a user. Throws rather than rendering an empty page. */
export async function requireUser(): Promise<SessionUser> {
  const user = await getSessionUser();
  if (!user) throw new Error('UNAUTHENTICATED');
  return user;
}

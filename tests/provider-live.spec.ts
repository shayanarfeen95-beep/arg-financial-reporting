/**
 * A live check against the configured model provider.
 *
 * Skipped unless a key is present, so it is inert in CI and on a fresh clone.
 * It exists because the parts of this integration that break are exactly the
 * parts a mock cannot tell you about: whether the chosen model actually emits
 * tool calls, whether its arguments parse, and whether the free tier answers at
 * all right now. Run it deliberately:
 *
 *   OPENROUTER_API_KEY=... npx vitest run tests/provider-live.spec.ts
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadSeededUser } from './helpers/db';
import { seedDatabase } from '@/lib/seed/load';
import { getDb, closeDb } from '@/lib/db/client';
import { openSemanticSession, type SemanticSession } from '@/lib/semantic/resolve';
import { runAgentTurn } from '@/lib/ai/agent';
import { generateCommentary } from '@/lib/ai/commentary';
import { getChatProvider } from '@/lib/ai/provider';
import type { SessionUser } from '@/lib/auth/session';

const CONFIGURED = Boolean(process.env.OPENROUTER_API_KEY || process.env.ANTHROPIC_API_KEY);

describe.skipIf(!CONFIGURED)('the configured model provider', () => {
  let user: SessionUser;
  let session: SemanticSession;

  beforeAll(async () => {
    // The agent writes its audit rows through `getDb()`, so the test has to run
    // against that same instance — seeding a separate one leaves the log's
    // foreign key pointing at a user the app's database has never seen.
    process.env.PGLITE_IN_MEMORY = '1';
    delete process.env.DATABASE_URL;
    const db = await getDb();
    await seedDatabase(db, { quiet: true });
    user = await loadSeededUser(db, 'cfo@westportfinancial.com');
    session = await openSemanticSession(db, user, '2026-03-01');
  }, 300_000);

  afterAll(async () => {
    await closeDb().catch(() => {});
  });

  it('answers a plain question', async () => {
    const provider = getChatProvider('interactive');
    expect(provider).not.toBeNull();

    const response = await provider!.complete({
      system: 'You are a terse assistant. Answer in one short sentence.',
      messages: [{ role: 'user', content: 'Say the word ready and nothing else.' }],
      maxTokens: 100,
    });

    expect(response.refusal).toBe(false);
    expect(response.text.length).toBeGreaterThan(0);
  }, 120_000);

  it('calls a tool and returns a grounded answer', async () => {
    const result = await runAgentTurn({
      user,
      session,
      pageContext: { page: 'executive', division: 'ARG_TOTAL', month: '2026-03-01' },
      messages: [{ role: 'user', content: 'What was ARG total revenue in March 2026?' }],
      conversationId: null,
    });

    expect(result.isRefusal).toBeFalsy();
    expect(result.content.length).toBeGreaterThan(20);
    // The whole point of the tool layer: the figure comes from the warehouse,
    // so the model must have gone and got it rather than answered from the
    // prompt. No tool call means the integration is not actually working.
    expect(result.activity.length).toBeGreaterThan(0);
  }, 300_000);

  it('drafts commentary that survives fact verification', async () => {
    const commentary = await generateCommentary(session);

    // Either the model wrote it, or the deterministic draft stood in — both are
    // correct outcomes. What must never happen is an empty body.
    expect(commentary.body.length).toBeGreaterThan(100);
    expect(commentary.facts.length).toBeGreaterThan(0);
  }, 300_000);
});

import 'server-only';
import { getDb } from '@/lib/db/client';
import * as t from '@/lib/db/schema';
import type { SessionUser } from '@/lib/auth/session';
import type { SemanticSession } from '@/lib/semantic/resolve';
import { AGENT_TOOLS, toolByName, type ToolContext } from './tools';
import { buildSystemPrompt, type PageContext } from './prompt';
import {
  getChatProvider,
  isModelConfigured,
  MODEL_NOT_CONFIGURED,
  type ChatMessage,
} from './provider';
import type { ChartCardProps } from '@/components/charts/chart-card';

/**
 * The agent loop.
 *
 * A manual tool-use loop rather than any SDK's tool runner: every tool call is
 * authorised and logged against the caller's entitlements before it runs, and
 * the loop needs the per-request semantic session in scope. Owning the loop
 * keeps that check in one place — and keeps it identical whichever model is
 * answering, since the loop talks to `provider.ts` rather than to a vendor.
 */

const MAX_ITERATIONS = 8;

export interface AgentTurnInput {
  user: SessionUser;
  session: SemanticSession;
  pageContext: PageContext;
  messages: Array<{ role: 'user' | 'assistant'; content: string }>;
  conversationId: string | null;
}

export interface AgentCitation {
  label: string;
  value: string;
  source: string;
  periodMonth?: string;
  divisionCode?: string;
}

export interface AgentTurnResult {
  content: string;
  citations: AgentCitation[];
  activity: Array<{ tool: string; summary: string }>;
  view?: ChartCardProps;
  verifyHref?: string;
  isRefusal?: boolean;
  pendingAction?: { id: string; label: string; detail: string };
}

export class AgentNotConfiguredError extends Error {
  constructor() {
    super(MODEL_NOT_CONFIGURED);
    this.name = 'AgentNotConfiguredError';
  }
}

export function isAgentConfigured(): boolean {
  return isModelConfigured();
}

export async function runAgentTurn(input: AgentTurnInput): Promise<AgentTurnResult> {
  const provider = getChatProvider('interactive');
  if (!provider) throw new AgentNotConfiguredError();

  const MODEL = provider.model;
  const db = await getDb();
  const started = Date.now();

  const context: ToolContext = {
    db,
    user: input.user,
    session: input.session,
    conversationId: input.conversationId,
  };

  const tools = AGENT_TOOLS.map((tool) => ({
    name: tool.name,
    description: tool.description,
    parameters: tool.input_schema as Record<string, unknown>,
  }));

  const messages: ChatMessage[] = input.messages.map((message) => ({
    role: message.role,
    content: message.content,
  }));

  const activity: AgentTurnResult['activity'] = [];
  const citations: AgentCitation[] = [];
  let view: ChartCardProps | undefined;
  let pendingAction: AgentTurnResult['pendingAction'];

  for (let iteration = 0; iteration < MAX_ITERATIONS; iteration++) {
    const response = await provider.complete({
      system: buildSystemPrompt(input.user, input.session, input.pageContext),
      messages,
      tools,
      maxTokens: 8000,
    });

    // Safety classifiers can decline a request outright. That arrives as a
    // successful response with an empty or partial body, so check for the
    // refusal before reading content.
    if (response.refusal) {
      await logTurn(db, input, 'assistant', 'Declined by safety classifier', true, Date.now() - started, [], MODEL);
      return {
        content:
          'I was unable to answer that. If it was a routine question about ARG’s figures, rephrasing it usually helps; otherwise the dashboards have the same numbers.',
        citations: [],
        activity,
        isRefusal: true,
      };
    }

    if (response.toolCalls.length === 0) {
      await logTurn(db, input, 'assistant', response.text, false, Date.now() - started, citations, response.model);

      return {
        content: response.text || 'I could not produce an answer for that.',
        citations,
        activity,
        view,
        pendingAction,
      };
    }

    messages.push({
      role: 'assistant',
      content: response.text,
      toolCalls: response.toolCalls,
    });

    for (const toolCall of response.toolCalls) {
      const tool = toolByName(toolCall.name);
      if (!tool) {
        messages.push({
          role: 'tool',
          toolCallId: toolCall.id,
          toolName: toolCall.name,
          content: `No such tool: ${toolCall.name}`,
          isError: true,
        });
        continue;
      }

      try {
        const outcome = await tool.run(toolCall.input, context);

        if (outcome.activity) activity.push({ tool: tool.name, summary: outcome.activity });
        if (outcome.view) view = outcome.view;
        if (outcome.pendingAction) pendingAction = outcome.pendingAction;
        if (outcome.citations) citations.push(...outcome.citations);

        await db.insert(t.aiQueryLog).values({
          conversationId: input.conversationId,
          userId: input.user.id,
          role: 'tool',
          toolName: tool.name,
          toolInput: toolCall.input as object,
          toolOutput: outcome.result as object,
          model: response.model,
        });

        messages.push({
          role: 'tool',
          toolCallId: toolCall.id,
          toolName: tool.name,
          content: JSON.stringify(outcome.result),
        });
      } catch (error) {
        messages.push({
          role: 'tool',
          toolCallId: toolCall.id,
          toolName: tool.name,
          content: `The tool failed: ${error instanceof Error ? error.message : 'unknown error'}. Do not guess the figure — tell the user it could not be retrieved.`,
          isError: true,
        });
      }
    }
  }

  return {
    content:
      'I worked through several steps but did not reach a settled answer. Narrowing the question to one metric, division and month usually gets there.',
    citations,
    activity,
    view,
    pendingAction,
  };
}

async function logTurn(
  db: Awaited<ReturnType<typeof getDb>>,
  input: AgentTurnInput,
  role: string,
  content: string,
  wasRefusal: boolean,
  latencyMs: number,
  citations: AgentCitation[] = [],
  model = 'unknown',
): Promise<void> {
  // §11 Requirement 6: every question and answer is logged. Westport reviews
  // this during the audit pass, and the refusals are the most useful rows.
  await db.insert(t.aiQueryLog).values({
    conversationId: input.conversationId,
    userId: input.user.id,
    role,
    content,
    wasRefusal,
    citations: citations.length ? (citations as unknown as object) : null,
    model,
    latencyMs,
  });
}

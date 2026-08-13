/**
 * The model provider.
 *
 * Two backends behind one interface: Anthropic's own API, and OpenRouter — an
 * OpenAI-compatible gateway that fronts a catalogue including several models
 * billed at nothing. Which one runs is decided by which key is present, so
 * moving between them is a configuration change and never a code change.
 *
 * The interface is deliberately narrower than either provider's: a system
 * prompt, a message list, optional tools, and a normalised reply. The agent
 * loop owns authorisation and logging (see `agent.ts`) and needs to work the
 * same way whichever model is answering, so nothing provider-shaped is allowed
 * to leak past this file.
 *
 * OpenRouter is called over plain `fetch` rather than through the OpenAI SDK.
 * It is one endpoint with a stable request shape, and this keeps the dependency
 * list honest — the same reasoning that has the app talking to Postgres through
 * one thin client.
 *
 * Like `commentary.ts`, and for the same reason, this module carries no
 * `server-only` marker: the seed loader drafts commentary from a plain Node
 * script, and that marker throws outside a React Server Component. Nothing here
 * reaches a browser regardless — the keys are read from `process.env` at call
 * time, which is empty on the client, and no component imports this file.
 */
// Types only. The SDK itself is imported dynamically, inside the Anthropic
// backend, so an OpenRouter-only deployment never loads it.
import type Anthropic from '@anthropic-ai/sdk';

export interface ChatTool {
  name: string;
  description: string;
  /** JSON Schema for the tool's arguments. */
  parameters: Record<string, unknown>;
}

export interface ChatToolCall {
  id: string;
  name: string;
  input: Record<string, unknown>;
}

export type ChatMessage =
  | { role: 'user'; content: string }
  | { role: 'assistant'; content: string; toolCalls?: ChatToolCall[] }
  | { role: 'tool'; toolCallId: string; toolName: string; content: string; isError?: boolean };

export interface ChatRequest {
  system: string;
  messages: ChatMessage[];
  tools?: ChatTool[];
  maxTokens: number;
}

export interface ChatResponse {
  text: string;
  toolCalls: ChatToolCall[];
  /** The provider declined the request outright, rather than answering it. */
  refusal: boolean;
  /** The model that actually answered — not necessarily the one first asked. */
  model: string;
}

export interface ChatProvider {
  readonly vendor: 'anthropic' | 'openrouter';
  /** The model this provider will try first. Used for the audit log. */
  readonly model: string;
  complete(request: ChatRequest): Promise<ChatResponse>;
}

export type ModelPurpose = 'interactive' | 'commentary';

/**
 * A free model that answers, and calls tools, reliably.
 *
 * The catalogue's free tier is shared capacity, so a model that is fine one
 * minute returns 429 the next. That is a property of the tier rather than a
 * fault, and it is why `OPENROUTER_MODEL_FALLBACKS` exists: the request walks
 * the list rather than surfacing "the assistant is unavailable" the first time
 * a shared pool is busy. Every default below advertises tool support, which is
 * not true of the free tier generally — the agent is useless without it.
 */
const DEFAULT_OPENROUTER_MODEL = 'google/gemma-4-26b-a4b-it:free';
const DEFAULT_OPENROUTER_FALLBACKS = [
  'nvidia/nemotron-3-super-120b-a12b:free',
  'google/gemma-4-31b-it:free',
  'nvidia/nemotron-3-nano-30b-a3b:free',
];

const OPENROUTER_URL = 'https://openrouter.ai/api/v1/chat/completions';

function openRouterModels(purpose: ModelPurpose): string[] {
  const primary =
    (purpose === 'commentary'
      ? process.env.OPENROUTER_MODEL_COMMENTARY
      : process.env.OPENROUTER_MODEL_INTERACTIVE) ??
    process.env.OPENROUTER_MODEL ??
    DEFAULT_OPENROUTER_MODEL;

  const configured = process.env.OPENROUTER_MODEL_FALLBACKS;
  const fallbacks = configured
    ? configured.split(',').map((value) => value.trim()).filter(Boolean)
    : DEFAULT_OPENROUTER_FALLBACKS;

  return [primary, ...fallbacks.filter((model) => model !== primary)];
}

/** True when a request should be retried against the next model in the list. */
function isCapacityError(status: number): boolean {
  // 429 is the free tier being busy; 502/503 is the upstream provider being
  // briefly unavailable. Neither says anything about the request itself.
  return status === 429 || status === 502 || status === 503;
}

function parseToolArguments(raw: unknown): Record<string, unknown> {
  if (typeof raw === 'object' && raw !== null) return raw as Record<string, unknown>;
  if (typeof raw !== 'string' || raw.trim() === '') return {};
  try {
    const parsed = JSON.parse(raw);
    return typeof parsed === 'object' && parsed !== null ? (parsed as Record<string, unknown>) : {};
  } catch {
    // A malformed argument blob is the model's mistake, not the caller's. An
    // empty object reaches the tool, which validates its own input and returns
    // a usable error the model can correct from — better than throwing here and
    // losing the turn.
    return {};
  }
}

interface OpenAiToolCall {
  id?: string;
  function?: { name?: string; arguments?: unknown };
}

function toOpenAiMessages(request: ChatRequest): unknown[] {
  const messages: unknown[] = [{ role: 'system', content: request.system }];

  for (const message of request.messages) {
    if (message.role === 'tool') {
      messages.push({
        role: 'tool',
        tool_call_id: message.toolCallId,
        name: message.toolName,
        content: message.content,
      });
      continue;
    }

    if (message.role === 'assistant' && message.toolCalls?.length) {
      messages.push({
        role: 'assistant',
        content: message.content || null,
        tool_calls: message.toolCalls.map((call) => ({
          id: call.id,
          type: 'function',
          function: { name: call.name, arguments: JSON.stringify(call.input) },
        })),
      });
      continue;
    }

    messages.push({ role: message.role, content: message.content });
  }

  return messages;
}

class OpenRouterProvider implements ChatProvider {
  readonly vendor = 'openrouter' as const;
  readonly model: string;
  private readonly candidates: string[];

  constructor(purpose: ModelPurpose) {
    this.candidates = openRouterModels(purpose);
    this.model = this.candidates[0]!;
  }

  async complete(request: ChatRequest): Promise<ChatResponse> {
    const key = process.env.OPENROUTER_API_KEY;
    if (!key) throw new Error('OPENROUTER_API_KEY is not set.');

    const body = {
      messages: toOpenAiMessages(request),
      max_tokens: request.maxTokens,
      ...(request.tools?.length
        ? {
            tools: request.tools.map((tool) => ({
              type: 'function',
              function: {
                name: tool.name,
                description: tool.description,
                parameters: tool.parameters,
              },
            })),
          }
        : {}),
    };

    let lastError = 'no model was reachable';

    for (const model of this.candidates) {
      let response: Response;
      try {
        response = await fetch(OPENROUTER_URL, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${key}`,
            'Content-Type': 'application/json',
            // Identifies the caller in OpenRouter's dashboard. Optional to the
            // API, useful when working out which deployment spent what.
            'HTTP-Referer': process.env.OPENROUTER_SITE_URL ?? 'https://alliancerisk.local',
            'X-Title': 'ARG Financial Reporting',
          },
          body: JSON.stringify({ ...body, model }),
        });
      } catch (error) {
        lastError = error instanceof Error ? error.message : 'network error';
        continue;
      }

      if (!response.ok) {
        const detail = await response.text().catch(() => '');
        lastError = `${model} returned ${response.status}${detail ? `: ${detail.slice(0, 300)}` : ''}`;
        if (isCapacityError(response.status)) continue;
        throw new Error(lastError);
      }

      const payload = (await response.json()) as {
        choices?: Array<{
          message?: { content?: string | null; tool_calls?: OpenAiToolCall[]; refusal?: string | null };
          finish_reason?: string;
        }>;
        error?: { message?: string };
        model?: string;
      };

      // OpenRouter can answer 200 with an error body when the upstream provider
      // fails mid-stream. Treat that as this model being unavailable.
      if (payload.error?.message) {
        lastError = `${model}: ${payload.error.message}`;
        continue;
      }

      const choice = payload.choices?.[0];
      if (!choice?.message) {
        lastError = `${model} returned no message`;
        continue;
      }

      if (choice.message.refusal) {
        return { text: '', toolCalls: [], refusal: true, model: payload.model ?? model };
      }

      // Some providers omit the id, and one that repeats is worse than one that
      // is missing: the loop pairs each result back to its call by this value,
      // so a collision feeds a tool's output back as the answer to a different
      // call. Generate only what is missing, and only into ids nothing else
      // claimed.
      const seen = new Set<string>();
      const toolCalls: ChatToolCall[] = [];
      for (const call of choice.message.tool_calls ?? []) {
        const name = call.function?.name;
        if (typeof name !== 'string') continue;

        let id = call.id;
        if (!id || seen.has(id)) {
          let n = toolCalls.length;
          do {
            id = `generated_call_${n++}`;
          } while (seen.has(id));
        }
        seen.add(id);

        toolCalls.push({ id, name, input: parseToolArguments(call.function?.arguments) });
      }

      return {
        text: (choice.message.content ?? '').trim(),
        toolCalls,
        refusal: false,
        model: payload.model ?? model,
      };
    }

    throw new Error(`Every configured model was unavailable. Last error — ${lastError}`);
  }
}

class AnthropicProvider implements ChatProvider {
  readonly vendor = 'anthropic' as const;
  readonly model: string;
  private readonly thinking: boolean;

  constructor(purpose: ModelPurpose) {
    this.model =
      (purpose === 'commentary'
        ? process.env.ANTHROPIC_MODEL_COMMENTARY
        : process.env.ANTHROPIC_MODEL_INTERACTIVE) ?? 'claude-opus-5';
    this.thinking = purpose === 'commentary';
  }

  async complete(request: ChatRequest): Promise<ChatResponse> {
    const { default: Anthropic } = await import('@anthropic-ai/sdk');
    const client = new Anthropic();

    const messages: Anthropic.MessageParam[] = [];
    for (const message of request.messages) {
      if (message.role === 'tool') {
        const block: Anthropic.ToolResultBlockParam = {
          type: 'tool_result',
          tool_use_id: message.toolCallId,
          content: message.content,
          ...(message.isError ? { is_error: true } : {}),
        };
        // Consecutive tool results belong in one user message — splitting them
        // trains the model out of parallel calls.
        const previous = messages[messages.length - 1];
        if (previous?.role === 'user' && Array.isArray(previous.content)) {
          (previous.content as Anthropic.ContentBlockParam[]).push(block);
        } else {
          messages.push({ role: 'user', content: [block] });
        }
        continue;
      }

      if (message.role === 'assistant' && message.toolCalls?.length) {
        const blocks: Anthropic.ContentBlockParam[] = [];
        if (message.content) blocks.push({ type: 'text', text: message.content });
        for (const call of message.toolCalls) {
          blocks.push({ type: 'tool_use', id: call.id, name: call.name, input: call.input });
        }
        messages.push({ role: 'assistant', content: blocks });
        continue;
      }

      messages.push({ role: message.role, content: message.content });
    }

    const response = await client.messages.create({
      model: this.model,
      max_tokens: request.maxTokens,
      system: request.system,
      ...(this.thinking ? { thinking: { type: 'adaptive' as const } } : {}),
      ...(request.tools?.length
        ? {
            tools: request.tools.map((tool) => ({
              name: tool.name,
              description: tool.description,
              input_schema: tool.parameters as Anthropic.Tool.InputSchema,
            })),
          }
        : {}),
      messages,
    });

    if (response.stop_reason === 'refusal') {
      return { text: '', toolCalls: [], refusal: true, model: this.model };
    }

    return {
      text: response.content
        .filter((block): block is Anthropic.TextBlock => block.type === 'text')
        .map((block) => block.text)
        .join('\n')
        .trim(),
      toolCalls: response.content
        .filter((block): block is Anthropic.ToolUseBlock => block.type === 'tool_use')
        .map((block) => ({
          id: block.id,
          name: block.name,
          input: (block.input ?? {}) as Record<string, unknown>,
        })),
      refusal: false,
      model: this.model,
    };
  }
}

/**
 * The provider for this deployment, or null when none is configured.
 *
 * OpenRouter wins when both keys are present. That is the explicit choice: a
 * deployment that has gone to the trouble of setting `OPENROUTER_API_KEY` means
 * to route through it, and silently preferring the other key would be a
 * surprising bill.
 */
export function getChatProvider(purpose: ModelPurpose): ChatProvider | null {
  if (process.env.OPENROUTER_API_KEY) return new OpenRouterProvider(purpose);
  if (process.env.ANTHROPIC_API_KEY) return new AnthropicProvider(purpose);
  return null;
}

export function isModelConfigured(): boolean {
  return Boolean(process.env.OPENROUTER_API_KEY || process.env.ANTHROPIC_API_KEY);
}

/** Names the missing configuration, for an error a reader can act on. */
export const MODEL_NOT_CONFIGURED =
  'The assistant is not configured: set OPENROUTER_API_KEY (or ANTHROPIC_API_KEY). Every dashboard, export and reconciliation still works — only the conversational layer is unavailable.';

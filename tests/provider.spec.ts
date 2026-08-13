/**
 * The OpenRouter backend's edge behaviour, with the network stubbed.
 *
 * The live check in `provider-live.spec.ts` proves the happy path against the
 * real service. This file covers what the free tier does on a bad day — busy
 * pools, upstream hiccups, and models that emit tool arguments which do not
 * quite parse — because those are the paths that decide whether the assistant
 * degrades or simply stops working.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { getChatProvider, isModelConfigured } from '@/lib/ai/provider';

const ORIGINAL_FETCH = globalThis.fetch;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function assistantMessage(message: Record<string, unknown>, model = 'stub/model') {
  return { model, choices: [{ message, finish_reason: 'stop' }] };
}

describe('the OpenRouter backend', () => {
  beforeEach(() => {
    process.env.OPENROUTER_API_KEY = 'test-key';
    process.env.OPENROUTER_MODEL = 'primary/model:free';
    process.env.OPENROUTER_MODEL_FALLBACKS = 'second/model:free,third/model:free';
    delete process.env.ANTHROPIC_API_KEY;
  });

  afterEach(() => {
    globalThis.fetch = ORIGINAL_FETCH;
    delete process.env.OPENROUTER_API_KEY;
    delete process.env.OPENROUTER_MODEL;
    delete process.env.OPENROUTER_MODEL_FALLBACKS;
  });

  it('is chosen over Anthropic when both keys are present', () => {
    process.env.ANTHROPIC_API_KEY = 'sk-ant-test';
    expect(getChatProvider('interactive')?.vendor).toBe('openrouter');
    expect(isModelConfigured()).toBe(true);
    delete process.env.ANTHROPIC_API_KEY;
  });

  it('reports itself unconfigured when no key is set', () => {
    delete process.env.OPENROUTER_API_KEY;
    expect(getChatProvider('interactive')).toBeNull();
    expect(isModelConfigured()).toBe(false);
  });

  it('moves to the next model when the free tier is busy', async () => {
    const asked: string[] = [];
    globalThis.fetch = vi.fn(async (_url, init) => {
      const body = JSON.parse(String((init as RequestInit).body)) as { model: string };
      asked.push(body.model);
      // The shared pool is busy for the first two, fine for the third.
      if (asked.length < 3) return jsonResponse({ error: { message: 'rate limited' } }, 429);
      return jsonResponse(assistantMessage({ content: 'answered' }, body.model));
    }) as typeof fetch;

    const response = await getChatProvider('interactive')!.complete({
      system: 's',
      messages: [{ role: 'user', content: 'q' }],
      maxTokens: 10,
    });

    expect(asked).toEqual(['primary/model:free', 'second/model:free', 'third/model:free']);
    expect(response.text).toBe('answered');
    // The log has to name the model that actually answered, not the one asked
    // first — otherwise the audit trail attributes the answer to the wrong one.
    expect(response.model).toBe('third/model:free');
  });

  it('gives up with a readable error when every model is busy', async () => {
    globalThis.fetch = vi.fn(async () =>
      jsonResponse({ error: { message: 'rate limited' } }, 429),
    ) as typeof fetch;

    await expect(
      getChatProvider('interactive')!.complete({
        system: 's',
        messages: [{ role: 'user', content: 'q' }],
        maxTokens: 10,
      }),
    ).rejects.toThrow(/Every configured model was unavailable/);
  });

  it('does not retry a request the model rejected', async () => {
    const fetchStub = vi.fn(async () =>
      jsonResponse({ error: { message: 'context length exceeded' } }, 400),
    ) as unknown as typeof fetch;
    globalThis.fetch = fetchStub;

    // A 400 is about this request, so walking the list would just repeat the
    // same mistake three more times and hide the reason.
    await expect(
      getChatProvider('interactive')!.complete({
        system: 's',
        messages: [{ role: 'user', content: 'q' }],
        maxTokens: 10,
      }),
    ).rejects.toThrow(/400/);
    expect(fetchStub).toHaveBeenCalledTimes(1);
  });

  it('falls through a 200 that carries an error body', async () => {
    let call = 0;
    globalThis.fetch = vi.fn(async (_url, init) => {
      const body = JSON.parse(String((init as RequestInit).body)) as { model: string };
      call++;
      // OpenRouter answers 200 with an error payload when the upstream provider
      // dies mid-stream.
      if (call === 1) return jsonResponse({ error: { message: 'upstream died' } });
      return jsonResponse(assistantMessage({ content: 'recovered' }, body.model));
    }) as typeof fetch;

    const response = await getChatProvider('interactive')!.complete({
      system: 's',
      messages: [{ role: 'user', content: 'q' }],
      maxTokens: 10,
    });

    expect(response.text).toBe('recovered');
  });

  it('parses tool calls, including arguments that do not', async () => {
    globalThis.fetch = vi.fn(async () =>
      jsonResponse(
        assistantMessage({
          content: null,
          tool_calls: [
            {
              id: 'call_1',
              function: { name: 'get_kpi', arguments: '{"metric":"revenue"}' },
            },
            // A weaker model truncating its own JSON must not lose the turn —
            // the tool validates its input and returns a correctable error.
            { id: 'call_2', function: { name: 'get_kpi', arguments: '{"metric":' } },
            // And an omitted id still has to pair back to a result.
            { function: { name: 'list_divisions', arguments: '' } },
          ],
        }),
      ),
    ) as typeof fetch;

    const response = await getChatProvider('interactive')!.complete({
      system: 's',
      messages: [{ role: 'user', content: 'q' }],
      tools: [{ name: 'get_kpi', description: 'd', parameters: { type: 'object' } }],
      maxTokens: 10,
    });

    expect(response.toolCalls).toHaveLength(3);
    expect(response.toolCalls[0]).toMatchObject({ name: 'get_kpi', input: { metric: 'revenue' } });
    expect(response.toolCalls[1]!.input).toEqual({});
    expect(response.toolCalls[2]!.id).toBeTruthy();
    expect(new Set(response.toolCalls.map((c) => c.id)).size).toBe(3);
  });

  it('sends tool results in the shape the API expects', async () => {
    let sent: { messages: Array<Record<string, unknown>> } | undefined;
    globalThis.fetch = vi.fn(async (_url, init) => {
      sent = JSON.parse(String((init as RequestInit).body));
      return jsonResponse(assistantMessage({ content: 'done' }));
    }) as typeof fetch;

    await getChatProvider('interactive')!.complete({
      system: 'sys',
      messages: [
        { role: 'user', content: 'q' },
        {
          role: 'assistant',
          content: '',
          toolCalls: [{ id: 'call_1', name: 'get_kpi', input: { metric: 'revenue' } }],
        },
        { role: 'tool', toolCallId: 'call_1', toolName: 'get_kpi', content: '{"value":1}' },
      ],
      maxTokens: 10,
    });

    const messages = sent!.messages;
    expect(messages[0]).toMatchObject({ role: 'system', content: 'sys' });
    expect(messages[2]).toMatchObject({ role: 'assistant' });
    expect((messages[2] as { tool_calls: unknown[] }).tool_calls).toHaveLength(1);
    expect(messages[3]).toMatchObject({ role: 'tool', tool_call_id: 'call_1' });
  });

  it('surfaces a refusal rather than an empty answer', async () => {
    globalThis.fetch = vi.fn(async () =>
      jsonResponse(assistantMessage({ content: null, refusal: 'declined' })),
    ) as typeof fetch;

    const response = await getChatProvider('interactive')!.complete({
      system: 's',
      messages: [{ role: 'user', content: 'q' }],
      maxTokens: 10,
    });

    expect(response.refusal).toBe(true);
  });
});

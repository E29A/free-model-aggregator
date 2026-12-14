// Wire translation unit tests: every provider wire through the canonical
// form, in both directions, plus streaming events and malformed upstream
// payloads degrading instead of throwing.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  anthropicAnswerEvents,
  anthropicAnswerJson,
  anthropicFromCanon,
  anthropicStreamOut,
  canonFromAnthropic,
  canonFromAnthropicAnswer,
  canonFromGeminiAnswer,
  canonFromOpenAI,
  canonFromOpenAIAnswer,
  geminiAnswerEvents,
  geminiFromCanon,
  openAIAnswerEvents,
  openAIAnswerJson,
  openAIFromCanon,
  openAIStreamOut,
} from '../lib/wires.ts';

const richOpenAI = {
  model: 'whatever',
  messages: [
    { role: 'system', content: 'be terse' },
    {
      role: 'user',
      content: [
        { type: 'text', text: 'what is in this picture?' },
        { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } },
      ],
    },
    {
      role: 'assistant',
      content: null,
      tool_calls: [
        { id: 'call_1', type: 'function', function: { name: 'lookup', arguments: '{"q":"cat"}' } },
      ],
    },
    { role: 'tool', tool_call_id: 'call_1', content: 'a cat' },
  ],
  tools: [
    {
      type: 'function',
      function: {
        name: 'lookup',
        description: 'look something up',
        parameters: { type: 'object', properties: { q: { type: 'string' } } },
      },
    },
  ],
  tool_choice: 'required',
  max_tokens: 256,
  temperature: 0.2,
  top_p: 0.9,
  stop: ['END'],
  response_format: { type: 'json_object' },
};

test('openai request canonicalizes system, image, tools and json mode', () => {
  const canon = canonFromOpenAI(richOpenAI);
  assert.equal(canon.systemText, 'be terse');
  assert.equal(canon.jsonMode, true);
  assert.equal(canon.maxTokens, 256);
  assert.deepEqual(canon.stops, ['END']);
  assert.deepEqual(canon.toolChoice, { mode: 'any' });
  const image = canon.messages[0].blocks.find((b) => b.kind === 'image');
  assert.equal(image.mediaType, 'image/png');
  const toolUse = canon.messages[1].blocks.find((b) => b.kind === 'toolUse');
  assert.deepEqual(toolUse.input, { q: 'cat' });
  const toolResult = canon.messages[2].blocks[0];
  assert.equal(toolResult.kind, 'toolResult');
  assert.equal(toolResult.name, 'lookup'); // name recovered from the earlier call
});

test('canonical request renders faithfully on anthropic and gemini wires', () => {
  const canon = canonFromOpenAI(richOpenAI);

  const anthropic = anthropicFromCanon(canon, 'claude-x');
  assert.equal(anthropic.model, 'claude-x');
  assert.equal(anthropic.system, 'be terse');
  assert.equal(anthropic.max_tokens, 256);
  assert.deepEqual(anthropic.stop_sequences, ['END']);
  assert.deepEqual(anthropic.tool_choice, { type: 'any' });
  assert.equal(anthropic.tools[0].input_schema.type, 'object');
  const imageBlock = anthropic.messages[0].content.find((b) => b.type === 'image');
  assert.equal(imageBlock.source.media_type, 'image/png');

  const gemini = geminiFromCanon(canon);
  assert.equal(gemini.systemInstruction.parts[0].text, 'be terse');
  assert.equal(gemini.generationConfig.maxOutputTokens, 256);
  assert.equal(gemini.generationConfig.responseMimeType, 'application/json');
  assert.deepEqual(gemini.generationConfig.stopSequences, ['END']);
  assert.equal(gemini.toolConfig.functionCallingConfig.mode, 'ANY');
  assert.equal(gemini.tools[0].functionDeclarations[0].name, 'lookup');
  const modelTurn = gemini.contents.find((c) => c.role === 'model');
  assert.equal(modelTurn.parts[0].functionCall.name, 'lookup');
});

test('anthropic request round-trips back to the openai wire', () => {
  const canon = canonFromAnthropic({
    model: 'claude-x',
    system: 'be terse',
    max_tokens: 128,
    stop_sequences: ['END'],
    messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    tools: [{ name: 'lookup', description: 'd', input_schema: { type: 'object', properties: {} } }],
    tool_choice: { type: 'tool', name: 'lookup' },
  });
  const openai = openAIFromCanon(canon, 'gpt-x');
  assert.equal(openai.model, 'gpt-x');
  assert.deepEqual(openai.messages[0], { role: 'system', content: 'be terse' });
  assert.equal(openai.max_tokens, 128);
  assert.deepEqual(openai.stop, ['END']);
  assert.deepEqual(openai.tool_choice, { type: 'function', function: { name: 'lookup' } });
  assert.equal(openai.tools[0].function.name, 'lookup');
});

test('answers from all three wires canonicalize with usage and stop kinds', () => {
  const fromOpenAI = canonFromOpenAIAnswer({
    choices: [{ message: { content: 'hello' }, finish_reason: 'length' }],
    usage: { prompt_tokens: 10, completion_tokens: 5 },
  });
  assert.equal(fromOpenAI.text, 'hello');
  assert.equal(fromOpenAI.stop, 'length');
  assert.equal(fromOpenAI.inputTokens, 10);

  const fromAnthropic = canonFromAnthropicAnswer({
    content: [
      { type: 'text', text: 'hi ' },
      { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'cat' } },
    ],
    stop_reason: 'tool_use',
    usage: { input_tokens: 7, output_tokens: 3 },
  });
  assert.equal(fromAnthropic.text, 'hi ');
  assert.equal(fromAnthropic.stop, 'tools');
  assert.deepEqual(fromAnthropic.toolCalls[0], { id: 'toolu_1', name: 'lookup', input: { q: 'cat' } });

  const fromGemini = canonFromGeminiAnswer({
    candidates: [
      {
        content: { parts: [{ text: 'hey' }, { functionCall: { name: 'lookup', args: { q: 'dog' } } }] },
        finishReason: 'STOP',
      },
    ],
    usageMetadata: { promptTokenCount: 4, candidatesTokenCount: 2 },
  });
  assert.equal(fromGemini.text, 'hey');
  assert.equal(fromGemini.stop, 'end');
  assert.equal(fromGemini.toolCalls[0].name, 'lookup');
  assert.equal(fromGemini.outputTokens, 2);

  // And back out to both client wires.
  const asOpenAI = openAIAnswerJson(fromAnthropic, 'm');
  assert.equal(asOpenAI.choices[0].finish_reason, 'tool_calls');
  assert.equal(asOpenAI.usage.total_tokens, 10);
  const asAnthropic = anthropicAnswerJson(fromOpenAI, 'm');
  assert.equal(asAnthropic.type, 'message');
  assert.equal(asAnthropic.stop_reason, 'max_tokens');
  assert.equal(asAnthropic.content[0].text, 'hello');
});

test('malformed upstream answers degrade instead of throwing', () => {
  for (const parse of [canonFromOpenAIAnswer, canonFromAnthropicAnswer, canonFromGeminiAnswer]) {
    const answer = parse({ nonsense: [1, 2, 3] });
    assert.equal(answer.text, '');
    assert.equal(answer.stop, 'end');
    assert.deepEqual(answer.toolCalls, []);
  }
  assert.equal(canonFromOpenAI({ messages: 'not-an-array' }).messages.length, 0);
  assert.equal(canonFromAnthropic({}).systemText, '');
});

const streamOf = (text) =>
  new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(text));
      controller.close();
    },
  });

async function collect(events) {
  const out = [];
  for await (const event of events) out.push(event);
  return out;
}

test('streaming answers from all three wires become canonical events', async () => {
  const openai = await collect(
    openAIAnswerEvents(
      streamOf(
        'data: {"choices":[{"delta":{"content":"he"},"finish_reason":null}]}\n\n' +
          'data: {"choices":[{"delta":{"content":"llo"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n' +
          'data: [DONE]\n\n',
      ),
    ),
  );
  assert.deepEqual(
    openai.filter((e) => e.type === 'text').map((e) => e.text),
    ['he', 'llo'],
  );
  assert.equal(openai.at(-1).type, 'finish');
  assert.equal(openai.at(-1).inputTokens, 3);

  const anthropic = await collect(
    anthropicAnswerEvents(
      streamOf(
        'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n' +
          'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n' +
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n',
      ),
    ),
  );
  assert.equal(anthropic.find((e) => e.type === 'text').text, 'hi');
  assert.equal(anthropic.at(-1).type, 'finish');
  assert.equal(anthropic.at(-1).inputTokens, 5);
  assert.equal(anthropic.at(-1).outputTokens, 2);

  const gemini = await collect(
    geminiAnswerEvents(
      streamOf(
        'data: {"candidates":[{"content":{"parts":[{"text":"hey"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":1}}\n\n',
      ),
    ),
  );
  assert.equal(gemini.find((e) => e.type === 'text').text, 'hey');
  assert.equal(gemini.at(-1).stop, 'end');
});

test('canonical events render as client SSE on both wires', async () => {
  async function* events() {
    yield { type: 'text', text: 'hello' };
    yield { type: 'finish', stop: 'end', inputTokens: 3, outputTokens: 2 };
  }
  let openaiText = '';
  for await (const frame of openAIStreamOut(events(), 'm')) openaiText += frame;
  assert.ok(openaiText.includes('"content":"hello"'));
  assert.ok(openaiText.includes('"finish_reason":"stop"'));
  assert.ok(openaiText.includes('[DONE]'));

  let anthropicText = '';
  for await (const frame of anthropicStreamOut(events(), 'm')) anthropicText += frame;
  assert.ok(anthropicText.includes('event: message_start'));
  assert.ok(anthropicText.includes('"text":"hello"'));
  assert.ok(anthropicText.includes('event: message_stop'));
});

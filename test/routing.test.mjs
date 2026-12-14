// Routing behaviour end to end: rating order, capability gates (tools,
// vision, JSON mode), the Anthropic-wire JSON exclusion, and an explicitly
// requested model winning over rating.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

function mockOpenAI(modelId) {
  return createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [{ id: modelId, object: 'model' }] }));
      return;
    }
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(
        JSON.stringify({
          id: 'chatcmpl-mock',
          object: 'chat.completion',
          created: 1767225600,
          model: modelId,
          choices: [
            { index: 0, message: { role: 'assistant', content: `served by ${modelId}` }, finish_reason: 'stop' },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        }),
      );
    });
  });
}

function mockAnthropic(modelId) {
  return createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ data: [{ type: 'model', id: modelId, display_name: modelId }] }));
      return;
    }
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(
        JSON.stringify({
          id: 'msg_mock',
          type: 'message',
          role: 'assistant',
          model: modelId,
          content: [{ type: 'text', text: `served by ${modelId}` }],
          stop_reason: 'end_turn',
          usage: { input_tokens: 1, output_tokens: 1 },
        }),
      );
    });
  });
}

const listen = (server) =>
  new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));

let aggregator;
let base;
const servers = [];

before(async () => {
  // Best rated overall, but anthropic-wire and no tools/vision/json.
  const top = mockAnthropic('top-model');
  // Mid rated, fully capable.
  const mid = mockOpenAI('mid-model');
  // Lowest rated, plain.
  const low = mockOpenAI('low-model');
  servers.push(top, mid, low);
  const [portTop, portMid, portLow] = await Promise.all(servers.map(listen));
  const dir = mkdtempSync(join(tmpdir(), 'fma-routing-'));
  const configPath = join(dir, 'config.json');
  writeFileSync(
    configPath,
    JSON.stringify({
      port: 0,
      host: '127.0.0.1',
      providers: [
        {
          id: 'top',
          wire: 'anthropic',
          base_url: `http://127.0.0.1:${portTop}`,
          key_env: 'FMA_TEST_KEY',
          models: [{ id: 'top-model', rating: 950 }],
        },
        {
          id: 'mid',
          wire: 'openai',
          base_url: `http://127.0.0.1:${portMid}`,
          key_env: 'FMA_TEST_KEY',
          models: [{ id: 'mid-model', rating: 800, tools: true, vision: true, json: true }],
        },
        {
          id: 'low',
          wire: 'openai',
          base_url: `http://127.0.0.1:${portLow}`,
          key_env: 'FMA_TEST_KEY',
          models: [{ id: 'low-model', rating: 700 }],
        },
      ],
    }),
  );
  aggregator = spawn(process.execPath, ['main.ts', '--config', configPath], {
    cwd: root,
    env: { ...process.env, FMA_TEST_KEY: 'test-key' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  base = await new Promise((resolve, reject) => {
    let err = '';
    aggregator.stderr.on('data', (chunk) => {
      err += chunk;
      const match = err.match(/listening on http:\/\/127\.0\.0\.1:(\d+)/);
      if (match) resolve(`http://127.0.0.1:${match[1]}`);
    });
    aggregator.on('exit', (code) => reject(new Error(`aggregator exited ${code}: ${err}`)));
    const timer = setTimeout(() => reject(new Error(`aggregator did not start: ${err}`)), 10000);
    timer.unref();
  });
});

after(() => {
  aggregator?.kill();
  for (const server of servers) server.close();
});

async function chat(body) {
  const res = await fetch(`${base}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'anything', messages: [{ role: 'user', content: 'hi' }], ...body }),
  });
  assert.equal(res.status, 200);
  return (await res.json()).choices[0].message.content;
}

test('plain request routes to the best-rated model across wires', async () => {
  assert.equal(await chat({}), 'served by top-model');
});

test('json mode skips the anthropic wire and incapable models', async () => {
  assert.equal(await chat({ response_format: { type: 'json_object' } }), 'served by mid-model');
});

test('tools request skips models without tool support', async () => {
  const content = await chat({
    tools: [{ type: 'function', function: { name: 'lookup', parameters: { type: 'object', properties: {} } } }],
  });
  assert.equal(content, 'served by mid-model');
});

test('vision request skips models without vision support', async () => {
  const content = await chat({
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'what is this?' },
          { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } },
        ],
      },
    ],
  });
  assert.equal(content, 'served by mid-model');
});

test('an explicitly requested model wins over rating', async () => {
  assert.equal(await chat({ model: 'low-model' }), 'served by low-model');
});

// Standalone mode, end to end against mock providers: config loading, model
// seeding when a catalog probe fails, rating order, 429 failover, client API
// key auth, and Anthropic-wire clients served by an OpenAI-wire provider.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

function mockProvider(modelId, chatStatus) {
  const seen = { chats: 0, auth: [] };
  const server = createServer((req, res) => {
    seen.auth.push(req.headers.authorization ?? '');
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [{ id: modelId, object: 'model' }] }));
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      seen.chats += 1;
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        if (chatStatus !== 200) {
          res.writeHead(chatStatus, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ error: { message: 'rate limited' } }));
          return;
        }
        const parsed = JSON.parse(body);
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({
            id: 'chatcmpl-mock',
            object: 'chat.completion',
            created: 1767225600,
            model: parsed.model,
            choices: [
              { index: 0, message: { role: 'assistant', content: `served by ${modelId}` }, finish_reason: 'stop' },
            ],
            usage: { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 },
          }),
        );
      });
      return;
    }
    res.writeHead(404).end();
  });
  return { server, seen };
}

const listen = (server) =>
  new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));

let aggregator;
let base;
let providerA;
let providerB;

before(async () => {
  providerA = mockProvider('model-a', 429); // best rated, but rate-limited
  providerB = mockProvider('model-b', 200);
  const portA = await listen(providerA.server);
  const portB = await listen(providerB.server);
  const dir = mkdtempSync(join(tmpdir(), 'fma-test-'));
  const configPath = join(dir, 'config.json');
  writeFileSync(
    configPath,
    JSON.stringify({
      port: 0,
      host: '127.0.0.1',
      api_key_env: 'FMA_TEST_CLIENT_KEY',
      providers: [
        {
          id: 'a',
          wire: 'openai',
          base_url: `http://127.0.0.1:${portA}`,
          key_env: 'FMA_TEST_KEY_A',
          models: [{ id: 'model-a', rating: 900, tools: true, json: true }],
        },
        {
          id: 'b',
          wire: 'openai',
          base_url: `http://127.0.0.1:${portB}`,
          key_env: 'FMA_TEST_KEY_B',
          models: [{ id: 'model-b', rating: 800, tools: true, json: true }],
        },
        {
          // Unreachable catalog probe: its configured model must still be seeded.
          id: 'c',
          wire: 'openai',
          base_url: 'http://127.0.0.1:1',
          key_env: 'FMA_TEST_KEY_C',
          models: [{ id: 'model-c', rating: 100 }],
        },
        {
          // Missing key: skipped with a warning, never served.
          id: 'd',
          wire: 'openai',
          base_url: `http://127.0.0.1:${portB}`,
          key_env: 'FMA_TEST_KEY_MISSING',
          models: [{ id: 'model-d', rating: 999 }],
        },
      ],
    }),
  );
  aggregator = spawn(process.execPath, ['main.ts', '--config', configPath], {
    cwd: root,
    env: {
      ...process.env,
      FMA_TEST_CLIENT_KEY: 'client-secret',
      FMA_TEST_KEY_A: 'key-a',
      FMA_TEST_KEY_B: 'key-b',
      FMA_TEST_KEY_C: 'key-c',
    },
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
  providerA?.server.close();
  providerB?.server.close();
});

const authed = { authorization: 'Bearer client-secret', 'content-type': 'application/json' };

test('healthz reports providers and seeded models', async () => {
  const res = await fetch(`${base}/healthz`);
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.ok, true);
  assert.equal(body.providers, 3); // d skipped: its key env is unset
  assert.equal(body.models, 3); // a, b, and c seeded despite the failed probe
});

test('client API key is required', async () => {
  const res = await fetch(`${base}/v1/models`);
  assert.equal(res.status, 401);
});

test('models list includes the probe-failed configured model, not the keyless one', async () => {
  const res = await fetch(`${base}/v1/models`, { headers: authed });
  assert.equal(res.status, 200);
  const ids = (await res.json()).data.map((m) => m.id);
  assert.deepEqual(ids.sort(), ['model-a', 'model-b', 'model-c']);
});

test('chat fails over from the rate-limited best provider to the next', async () => {
  const res = await fetch(`${base}/v1/chat/completions`, {
    method: 'POST',
    headers: authed,
    body: JSON.stringify({ model: 'anything', messages: [{ role: 'user', content: 'hi' }] }),
  });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.choices[0].message.content, 'served by model-b');
  assert.equal(providerA.seen.chats, 1);
  assert.ok(providerA.seen.auth.includes('Bearer key-a'));
  assert.ok(providerB.seen.auth.includes('Bearer key-b'));
});

test('anthropic-wire client is served by the openai-wire provider', async () => {
  const res = await fetch(`${base}/v1/messages`, {
    method: 'POST',
    headers: { 'x-api-key': 'client-secret', 'content-type': 'application/json' },
    body: JSON.stringify({
      model: 'model-b',
      max_tokens: 64,
      messages: [{ role: 'user', content: 'hi' }],
    }),
  });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.type, 'message');
  assert.equal(body.content[0].text, 'served by model-b');
});

test('status reports rate-limited, healthy and idle providers, behind auth', async () => {
  const unauthed = await fetch(`${base}/status`);
  assert.equal(unauthed.status, 401);

  const res = await fetch(`${base}/status`, { headers: authed });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.ok, true);
  const byId = Object.fromEntries(body.providers.map((p) => [p.id, p]));

  // A refused with 429 during the failover test: rate-limited and cooling down.
  assert.equal(byId.a.state, 'rate_limited');
  assert.equal(byId.a.calls, 1);
  assert.equal(byId.a.successes, 0);
  assert.equal(byId.a.failures, 1);
  assert.equal(byId.a.last_status, 429);
  assert.ok(byId.a.cooldown_remaining_ms > 0);
  assert.ok(byId.a.last_failure_at !== null);
  assert.ok(!JSON.stringify(body).includes('key-a'), 'provider keys never appear in status');

  // B served both chat tests.
  assert.equal(byId.b.state, 'healthy');
  assert.ok(byId.b.successes >= 2);
  assert.equal(byId.b.last_status, 200);
  assert.ok(byId.b.last_success_at !== null);
  assert.deepEqual(byId.b.models, ['model-b']);

  // C was seeded but never called; D was skipped at startup and is absent.
  assert.equal(byId.c.state, 'idle');
  assert.equal(byId.c.calls, 0);
  assert.equal(byId.d, undefined);
});

# Adding a provider wire

A "wire" is one provider API dialect: how a chat request is shaped, how the
answer comes back, how streaming frames look, how the model catalog is listed,
and how the API key is presented. The aggregator speaks three provider wires
today — `openai`, `anthropic`, and `gemini` — and two client wires (`openai`
and `anthropic`).

## First: do you actually need a new wire?

Most free-tier providers expose an OpenAI-compatible endpoint. Those need **no
code at all**: add a provider entry to your standalone config with
`"wire": "openai"` and the provider's `base_url` (see `config.example.json`).
Groq, Cerebras, OpenRouter, SambaNova, and many others work this way.

Add a new wire only when the provider's request, response, streaming, or
catalog shapes genuinely differ from the three existing ones — the way
Gemini's `generateContent` API differs from Chat Completions.

## How translation works

Every conversion goes through one canonical form in `lib/wires.ts`, so each
wire is written once in each direction and the pairings cannot drift apart:

```text
client body ──canonFrom< client >──▶ CanonRequest ──< provider >FromCanon──▶ provider payload
client answer ◀─< client >AnswerJson─ CanonAnswer ◀─canonFrom< provider >Answer─ provider body
client SSE ◀──< client >StreamOut── AnswerEvent ◀──< provider >AnswerEvents── provider SSE
```

The canonical types are `CanonRequest` (system text, messages with text /
image / tool-use / tool-result blocks, tools, tool choice, max tokens,
temperature, top-p, stop sequences, JSON mode, stream flag), `CanonAnswer`
(text, tool calls, stop kind, token usage), and `AnswerEvent` (`text`,
`tool_start`, `tool_args`, `finish`). Read those interfaces first; a new wire
is mostly a matter of mapping its shapes onto them faithfully.

Two ground rules for everything in `lib/wires.ts`:

- **Pure and deterministic.** No clock, no randomness, no I/O. The same input
  produces the same bytes. Response ids and timestamps are fixed strings.
- **Never throw on malformed upstream data.** Providers send partial and
  surprising payloads. Unknown fields are ignored, missing fields degrade to
  empty text / zero usage / an `end` stop, and the request fails over instead
  of crashing the server.

## Step 1: the wire functions (`lib/wires.ts`)

Using a fictional `acme` wire as the example, add four functions next to their
Gemini counterparts:

```ts
/** CanonRequest as an Acme chat payload. */
export function acmeFromCanon(req: CanonRequest, model: string): Json { /* ... */ }

/** Acme's finish reason as a canonical stop kind. */
export function stopFromAcme(reason: unknown): StopKind { /* ... */ }

/** One non-streaming Acme answer body as a CanonAnswer. */
export function canonFromAcmeAnswer(body: Json): CanonAnswer { /* ... */ }

/** Acme's SSE stream as canonical answer events. */
export async function* acmeAnswerEvents(
  stream: ReadableStream<Uint8Array>,
): AsyncGenerator<AnswerEvent> {
  for await (const frame of sseFrames(stream)) {
    // parse frame.data, yield text / tool_start / tool_args as they arrive
  }
  yield { type: 'finish', stop, inputTokens, outputTokens };
}
```

Notes from the existing wires:

- **Model placement varies.** OpenAI and Anthropic put the model in the JSON
  body, so their `FromCanon` takes a `model` argument. Gemini puts it in the
  URL, so `geminiFromCanon(req)` does not. Match your provider.
- **Preserve everything the client sent**: system prompt, message text,
  images, tool definitions and results, tool choice, `maxTokens`,
  temperature, top-p, stop sequences, and JSON mode. A field the provider
  cannot express is a routing constraint (step 2), not something to silently
  drop — see how JSON mode excludes the Anthropic wire in `eligible()`.
- **Images** arrive as base64-plus-media-type blocks or as URLs. Convert to
  whatever the provider wants (data URI, inline data, URL reference); if the
  provider cannot take one form, that is a capability flag in config, and
  `vision` routing keeps such requests away.
- **Tool calls** need stable ids. If the provider does not supply one,
  synthesize a deterministic id from the call index, the way the existing
  wires do — never a random one.
- **Streaming** must yield exactly one `finish` event, last, carrying the
  stop kind and whatever usage the provider reported (often only in the
  final frame). Tool arguments may arrive as fragments (`tool_args`) or as
  one whole JSON object; emit fragments as they come. Watch for the
  provider's stream terminator (`data: [DONE]`, a named final event, or just
  EOF) and do not parse it as JSON.
- **Stop reasons** map onto `end | length | tools | filter`. Anything
  unrecognized is `end`.

## Step 2: wiring it into the server (`main.ts`)

Search for `'gemini'` and follow it through; every place that names a wire
needs your new one:

1. **`type Wire`** — add `'acme'` to the union.
2. **Validation** — `readBrief()` (trial mode) and
   `readStandaloneConfig()` (standalone) both whitelist wire names; add
   yours to both, and to the standalone error message. Set the default auth
   scheme for the wire there too.
3. **Auth** — if the provider wants a header that is not `Authorization:
   Bearer`, `x-api-key`, or `x-goog-api-key`, add it to `type AuthScheme`
   and to `authHeaders()`. Keys always come from the environment variable
   named by `key_env`; never accept a key from the config file.
4. **Catalog probe** — `probeProvider()` builds the models URL per wire and
   picks the list field out of the response (`data` for OpenAI/Anthropic,
   `models` for Gemini); `listedModel()` maps one catalog entry to an id,
   display name, context length, and capability flags. Add your wire's URL,
   any version header (compare `anthropic-version`), list field, and field
   mapping. Remember configured models serve even if the probe fails, so the
   probe is best-effort enrichment, not a gate.
5. **Upstream call** — `upstreamCall()` returns the URL, headers, and
   payload for one attempt. Add your branch: build the payload with
   `acmeFromCanon(canonFromOpenAI(body), model.id)` or
   `canonFromAnthropic(body)` depending on the client, and use the
   provider's streaming URL/verb when `body.stream === true`.
6. **Answer conversion** — in `attempt()`, the non-streaming branch converts
   the provider body with `canonFrom<Wire>Answer()` and the streaming branch
   picks `<wire>AnswerEvents()`. Add `acme` to both. (The same-wire
   passthrough only applies when provider wire equals client wire, which a
   new provider-only wire never does, so it always translates.)
7. **Eligibility exclusions** — if your wire cannot express something a
   client can ask for (the standing example: OpenAI-wire JSON mode cannot
   ride the Anthropic wire), exclude it in `eligible()` so those requests
   route elsewhere instead of degrading silently.
8. **Trial limits** — `PROVIDER_LIMITS` only matters for known trial
   providers; a standalone-only wire needs no entry (unknown providers get a
   cautious default).

## Step 3: config and docs

- Add the wire name to the config reference in `README.md`.
- If the provider is a well-known free tier, consider an entry in
  `config.example.json` with a placeholder model id — real model ids go
  stale, placeholders with instructions do not.

## Step 4: tests

Extend the mock-provider suite in `test/standalone.test.mjs` (or add a
sibling test file) with a mock of the new wire. Cover at least:

- catalog probe parsing (and a configured model serving when the probe
  fails),
- a non-streaming answer translated to **both** client wires,
- a streamed answer, including the finish event and usage,
- a tool call round-trip,
- a refusal (429) failing over to another provider and showing up in
  `GET /status`,
- a malformed upstream body degrading instead of crashing.

Fixtures must be sanitized shapes, never captured traffic with real keys.

## Step 5: verify

```sh
npm test                 # the whole suite, not just your new tests
node main.ts --list      # trial catalog unchanged: {"providers":[]} with no brief
```

Then smoke-test against the real provider with your own key in the
environment (`key_env`), check `GET /status` shows the provider healthy, and
confirm a request in each client wire. Do not paste keys into issues, pull
requests, or chat — environment variables only.

## Checklist

- [ ] `acmeFromCanon`, `stopFromAcme`, `canonFromAcmeAnswer`,
      `acmeAnswerEvents` in `lib/wires.ts`, pure and total on bad input
- [ ] `Wire` union, both validators, auth default (and `AuthScheme` /
      `authHeaders` if a new header is needed)
- [ ] `probeProvider` URL/headers/list field and `listedModel` mapping
- [ ] `upstreamCall` branch, including the streaming form
- [ ] `attempt()` answer and streaming branches
- [ ] `eligible()` exclusions for anything the wire cannot express
- [ ] README config reference (and `config.example.json` if applicable)
- [ ] Mock-provider tests for probe, both client wires, streaming, tools,
      failover, and malformed upstream
- [ ] `npm test` green, trial `--list` unchanged, real-provider smoke test
      with an env-held key

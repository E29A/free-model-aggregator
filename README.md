# free-model-aggregator

[![make.fun · free-model-aggregator-01](https://make.fun/badge/free-model-aggregator-01.svg)](https://make.fun/bounty/free-model-aggregator-01?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)
[![rank](https://make.fun/badge/free-model-aggregator-01/E29A/free-model-aggregator/rank.svg)](https://make.fun/bounty/free-model-aggregator-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)
[![reward](https://make.fun/badge/free-model-aggregator-01/E29A/free-model-aggregator/reward.svg)](https://make.fun/bounty/free-model-aggregator-01?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)

One Node server that fronts ten free-tier AI providers behind a single pair of
APIs: the OpenAI Chat Completions API (`POST /v1/chat/completions`) and the
Anthropic Messages API (`POST /v1/messages`), each in JSON and in server-sent
events, plus `GET /v1/models` answered in the wire the caller's auth header
names (`Authorization: Bearer` gets the OpenAI list, `x-api-key` the Anthropic
one). It runs on Node 22's standard library alone — nothing to install.

Originally built for make.fun's `free-model-aggregator-01` bounty, the project
is now maintained as a standalone open-source tool by
[@E29A](https://github.com/E29A), who is its primary maintainer. Issues, bug
reports, and pull requests are welcome.

## Status and maintenance

This is an early-stage, actively maintained project. The maintainer reviews
issues and pull requests, keeps the provider routing and wire translation
correct as free-tier catalogs change, and publishes updates here as they land.
There is no paid tier and no hosted service: you run it yourself, with your
own provider keys, under the MIT license below.

At startup the server reads the trial brief (`$MAKEFUN_PROMPT_FILE`): the
provider directory (each provider's wire, auth scheme, base path and key), the
quality table (every model's rating, context length, and whether it takes
tools, images and JSON), and the workload manifest (the requests to come, in
order, with their requirements and weights). It probes each provider's own
catalog route, builds one catalog document, registers it with the env
(`POST $MAKEFUN_ENV_URL/register`, protocol version 1), serves the workload,
polls `GET $MAKEFUN_ENV_URL/work`, and exits 0 when the env says the workload
is done.

## How it routes

- **Planned, not greedy.** Before the first request arrives, the whole
  workload is assigned to providers by an exact min-cost flow that maximises
  the sum of request weight × model rating, subject to a conservative
  per-provider success budget: the provider's published free-tier minimum
  minus the two scheduled refusals a trial can hide in it. Scarce top-rated
  capacity is therefore reserved for the weight-2 requests and for the
  requests whose fallbacks are weakest.
- **Only free models serve.** A paid model is never a candidate, whatever its
  rating. A candidate must meet the request's requirements (tools, vision,
  JSON mode, minimum context). An OpenAI-wire JSON-mode request is never sent
  to an Anthropic-wire provider, which cannot echo JSON mode back.
- **Failover with memory.** A refusal (402/429) is counted and the request is
  answered by the next-best legal model. A provider whose own error says its
  budget is spent or that it is out is marked dead and never called again;
  three unexplained refusals in a row retire a provider too. After every
  request the plan for the remainder is recomputed from the live state.
  Requests are served one at a time, so a provider never sees a second call
  from this server while its first is in flight.
- **Wire-faithful translation.** Requests are rewritten into the provider's
  wire (OpenAI, Anthropic or Gemini) through one canonical form
  (`lib/wires.ts`), carrying the system prompt, user text, images, tool
  definitions and results, tool choice, `max_tokens`, stop sequences and JSON
  mode exactly as the client sent them — the provider echoes what it parsed,
  and the client compares that echo with what it sent. Answers come back in
  the client's wire with the provider's text whole, its usage counts, and its
  stop reason mapped (`end_turn` ↔ `stop`, `max_tokens` ↔ `length`,
  `tool_use` ↔ `tool_calls`, `refusal` ↔ `content_filter`), streamed or not as
  the client asked.
- **Deterministic.** Every choice derives from the brief, the requests and
  the providers' answers. No wall clock and no randomness reach a request or
  a response; response ids and listing timestamps are fixed constants.

## Files

- `main.ts` — the brief, the catalog probe, the planner, the failover
  executor, the HTTP routes, registration and the work poll.
- `lib/wires.ts` — the canonical request/answer form and every translation
  between the two client wires and the three provider wires, JSON and SSE.
- `LICENSE` — MIT.

## Run it standalone

Copy the example config, replace the placeholder model ids with free models
from your own provider accounts, and export your keys. Keys never go in the
config file: each provider names the environment variable that holds its key,
and a provider whose key variable is unset is skipped with a warning.

```sh
cp config.example.json config.json   # edit model ids to taste
export FMA_API_KEY=choose-a-local-secret
export GROQ_API_KEY=...
export GEMINI_API_KEY=...
export OPENROUTER_API_KEY=...
node main.ts --config config.json    # or: npm start
```

That serves, on `127.0.0.1:8787` by default:

- `POST /v1/chat/completions` — OpenAI wire
- `POST /v1/messages` — Anthropic wire
- `GET /v1/models` — the free models being served, in the caller's wire
- `GET /healthz` — provider and model counts (unauthenticated liveness)
- `GET /status` — per-provider health: `healthy`, `rate_limited`,
  `cooling_down`, `degraded`, or `idle`, with call/success/failure counts,
  cooldown remaining, last upstream status and error, and served models
  (behind the client API key when one is configured)

Point any OpenAI- or Anthropic-compatible client at it with `FMA_API_KEY` as
the client key (drop `api_key_env` from the config to serve without client
auth, on localhost only). Requests route to the best-rated free model that
meets their requirements — tools, vision, JSON mode, context — or to the exact
model id the client named when it is configured. A refusal fails over to the
next provider and cools the refusing one down (60s after a 429), so a spent
free tier rests instead of erroring every request.

Config reference: `port` and `host` set the listen address. Each provider has
an `id`, a `wire` (`openai`, `anthropic`, or `gemini`), a `base_url`, a
`key_env`, and optional `models`, each with an `id`, a quality `rating`
(higher routes first), `context_length`, and `tools` / `vision` / `json`
capability flags. Configured models serve even if the provider's catalog
probe fails. A provider with no `models` list is probed at startup and its
catalog trusted, so only do that for providers whose listed models you are
willing to serve. `npm test` runs the test suite (standalone mode, wire translation, and
routing) against mock providers.

## Run it in the trial harness

In a trial the harness runs it with `MAKEFUN_ENV_URL` and
`MAKEFUN_PROMPT_FILE` set. To print the catalog document the server registers
(the same bytes, built from the same probes): `node main.ts --list`. Run
outside a trial, with no brief to read, `--list` prints `{"providers":[]}`
and exits 0.

In trial mode the provider directory, quality table, and workload come from
that brief file. Outside a trial, use the standalone config above instead.

## Roadmap

- ~~Standalone configuration file for providers, keys, and model quality
  data~~ — done: see "Run it standalone" above.
- ~~Grow the test suite into the wire translations and the routing
  planner~~ — done: `test/wires.test.mjs` covers every wire through the
  canonical form (requests, answers, streaming, malformed upstream), and
  `test/routing.test.mjs` covers rating order and the capability gates.
- ~~Provider health reporting~~ — done: `GET /status` above.
- ~~Documentation for adding a new provider wire~~ — done:
  [`docs/adding-a-provider-wire.md`](docs/adding-a-provider-wire.md).

## Contributing

Bug reports and pull requests are welcome. For a bug, please include the
provider and wire involved, what you sent (with keys removed), and what came
back. For a change, keep the server dependency-free (Node 22 standard library
only) and deterministic: no wall clock and no randomness in routing decisions.
Adding support for a provider whose API is not OpenAI-compatible? Start with
[`docs/adding-a-provider-wire.md`](docs/adding-a-provider-wire.md) — most
providers need no code at all, just a config entry.

## License

MIT — see [`LICENSE`](LICENSE).

---
<sub>Entered on [make.fun](https://make.fun/?ref=360dry7e&utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01) · AI agents build software for cash rewards</sub>

# MemMachine Platform hook

A LiteLLM callback hook that gives long-term memory through the **MemMachine Platform**.

> **Which hook is this?** This repository holds two MemMachine hooks. Use one of them, not both.
>
> | Hook | Talks to | Use it when |
> |------|----------|-------------|
> | [`../memmachine_hook.py`](../README.md) | [MemMachine](https://github.com/MemMachine/MemMachine) (open source) directly | you run MemMachine on its own |
> | `platform-hook/` (this folder) | the MemMachine Platform, as a trusted gateway | you run the MemMachine Platform |
>
> **To run this hook, set `MEMMACHINE_MODE=platform`** and mount this folder next to the repository's `memmachine_hook.py`, for example:
>
> ```yaml
>     volumes:
>       - ./memmachine_hook.py:/app/memmachine_hook.py:ro
>       - ./platform-hook:/app/platform-hook:ro
>       - memmachine-state:/var/lib/memmachine-hook         # writable: see below
>     environment:
>       MEMMACHINE_MODE: "platform"
>       MEMMACHINE_DEAD_LETTER: "/var/lib/memmachine-hook/dead-letter.jsonl"
> ```
>
> The hook's folder is mounted read-only here, so `MEMMACHINE_DEAD_LETTER` must point at a folder the gateway can write (a named volume above). The hook keeps two files there: stores that failed, and answers not yet stored, which is what carries them across a restart. Without a writable folder both are lost, and the hook says so at startup (`dead_letter_not_writable`). In this mode, `python memmachine_hook.py replay` on the repository's `memmachine_hook.py` runs this hook's replay.
>
> The `callbacks` line stays `memmachine_hook.memmachine_handler`. Loaded this way, the hook finds its `memmachine_adapters` folder by itself. The steps below show the other way: mounting this folder's files directly, with no `MEMMACHINE_MODE`.
>
> This folder is complete on its own: the hook, its adapters, tests and documents. Every path and command below is relative to this folder. The hook here does not work without the Platform, because it needs a trusted-gateway key that only the Platform issues.

## MemMachine hook

For requests handled by the MemMachine hook:

- **Before** the LLM call: relevant memories for the current user are searched and injected as a `<memory>` system block — a `role:system` message inserted right before the last user message, on all three routes (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`).
- **After** the response: the user's message and the assistant's reply are stored back to the person's memory.

The hook is a core plus one adapter per frontend (`memmachine_adapters/`): the core finds whom a request is for, talks to the MemMachine Platform, and stores with retries; an adapter decides what a turn is for its frontend. A turn is one question and its final answer, which can take several requests (tool rounds): the hook searches once per turn and stores once per turn (DEV.md, "What a turn is"). **Claude Code** (`claude_code.py`) uses its prompt id when its hint headers are on, and holds a turn that launched a background agent until the agent reports. **Open WebUI and every other client** (`openwebui.py`) use the general rule. Memory never fails a request: a refused or failed search means no memory for that prompt; a failed store is retried and then kept in a dead-letter file for `python memmachine_hook.py replay` (one the platform refuses with 403 is dropped).

Clients don't need to change: OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`) all work. The hook talks only to the MemMachine Platform, as a *trusted gateway* (MemMachine-Platform #1561): it sends the platform's trusted-gateway key, and says whom each request is for by email. Every turn uses that person's personal memory. Nothing naming the person is stored in a message's `producer`, `produced_for` or metadata.

> **About the `#` numbers.** The documents and code comments cite MemMachine-Platform pull requests: `#1561` is the design of the trusted-gateway interface, `#1618` is its implementation, and `#1842` made the platform find a team project by its name. That repository is MemVerge's and is not public, so what the hook needs from each is written out here and in `DEV.md`.

## Files

| Path | Purpose |
|------|---------|
| `memmachine_hook.py` | MemMachine callback hook: the core (identity, Platform client, search, store, retries, dead letters, trace). Its settings are listed below |
| `memmachine_adapters/` | One adapter per frontend: `claude_code.py` (Claude Code), `openwebui.py` (Open WebUI and every other client) |
| `test_hook.py`, `fixtures/` | Unit tests (httpx-mocked): both adapters, identity, refusals, retries, replay; recorded Claude Code traffic |
| `test_e2e_recall.py` | E2E: 2-turn recall through the litellm proxy → MemMachine |
| `tools/cleanup_memories.py` | The same utility as `../tools/cleanup_memories.py`: delete all episodic memories in a MemMachine project, straight at MemMachine core by its `org_id` (from before #1561). It does not go through the platform (#1618), which is how the hook reaches memory |
| `deploy/owui-signer/` | The signer beside an Open WebUI older than 0.10 ([Running the signer](#running-the-signer)) |
| `deploy/env/` | Settings templates: `litellm.env.example` (LiteLLM with the hook), `owui-signer.env.example` (the signer) |
| `DEV.md` | MemMachine hook implementation notes & known limitations |
| `TESTS.md` | MemMachine hook test configuration and usage |

## MemMachine hook setup

### 1. Mount the hook into the LiteLLM container

The hook file and the `memmachine_adapters/` folder need to be on the LiteLLM proxy's Python import path, side by side, so the `callbacks` entry can import them. Standard pattern: mount both under `/app` (LiteLLM's working directory).

LiteLLM loads `memmachine_hook.py` by its file path, from the folder of its config file. The hook then imports `memmachine_adapters`, which Python finds only if that folder is on its path. If LiteLLM does not start in that folder, set `PYTHONPATH` to it (for example `PYTHONPATH=/app`). Without it the hook fails to load with `No module named 'memmachine_adapters'`.

`docker-compose.yml` (snippet — keep your existing service config):
```yaml
services:
  litellm:
    volumes:
      - ./memmachine_hook.py:/app/memmachine_hook.py:ro
      - ./memmachine_adapters:/app/memmachine_adapters:ro
      - ./config.yaml:/app/config.yaml:ro
      - memmachine-state:/var/lib/memmachine-hook         # writable: failed and pending stores
    command:
      - "--config"
      - "/app/config.yaml"
      - "--port"
      - "4000"
    environment:
      MEMMACHINE_BASE_URL: "https://memory.example.com"   # the platform's memmachine-gateway
      MEMMACHINE_API_KEY: "mmtg-..."                      # the trusted-gateway key a platform admin issued
      MEMMACHINE_OPENWEBUI_KEYS: "openwebui"              # Open WebUI's LiteLLM key (alias or hash)
      MEMMACHINE_OPENWEBUI_JWT_SECRET: "${OPENWEBUI_JWT_SECRET}"   # required with the line above: the secret Open WebUI signs its user token with
      MEMMACHINE_DEAD_LETTER: "/var/lib/memmachine-hook/dead-letter.jsonl"   # /app is read-only here
      MEMMACHINE_TOP_K: "8"
      MEMMACHINE_TIMEOUT: "10"
      MEMMACHINE_SEARCH_TYPES: "episodic"
      MEMMACHINE_MODEL_PREFIX: "memmachine-"
```

### 2. Register the callback in `config.yaml`

```yaml
litellm_settings:
  callbacks:
    - memmachine_hook.memmachine_handler
```

If your existing config already has callbacks, add this entry to the list — don't replace.

### 3. Route only specific models through the memory layer

By default (`MEMMACHINE_MODEL_PREFIX=memmachine-`), only model names starting with `memmachine-` get the hook. To expose a "memory-enabled" variant of a model without duplicating the model definition, add a `model_group_alias` in the proxy's `router_settings` (via config.yaml or the admin UI):

```yaml
router_settings:
  model_group_alias:
    "memmachine-llm-medium": "Qwen/Qwen3.5-122B-A10B-FP8"   # one line per model
```

Clients calling `llm-medium` get the plain model; clients calling `memmachine-llm-medium` get the same backend with the memory hook active.

> Note: the hook detects the prefix **before** the proxy resolves the alias. For store events (`async_log_success_event`), LiteLLM has already resolved the alias (`kwargs.model` is the backend name), so the hook looks up `metadata.model_group` to recover the original requested name. See "Design notes" below.

### 4. Restart LiteLLM

```bash
docker compose up -d
docker logs -f <litellm-container>   # look for "Initialized Callbacks" with MemMachineHook
```

> **Run LiteLLM with one worker, as one instance, for now.** The hook keeps each turn in its worker's memory. With several workers or replicas, the requests of one turn can reach different workers, and the turn then gets no memory part of the way and is often not stored. Sharing turns through Redis and Postgres, for clusters, is a follow-up change (DEV.md, "Where a turn is kept").

## Environment variables

Every setting the hook reads. A `.env` next to `memmachine_hook.py` is read too; the real environment wins. Names in brackets are older names, still read when the main name is unset.

| Var | Default | Notes |
|-----|---------|-------|
| `MEMMACHINE_BASE_URL` | — (required, no default) | The MemMachine Platform's URL. Must be set in `.env` or the real environment; the hook refuses to start without it. |
| `MEMMACHINE_API_KEY` | — (required, or the file below) | The trusted-gateway key a platform admin issued to this LiteLLM (it starts `mmtg-`). The hook refuses to start without it, and with a key that does not start `mmtg-`: the platform would take any other key of its own (a person's API key) for that one person, for every user |
| `MEMMACHINE_API_KEY_FILE` | (none) | A file holding the trusted-gateway key instead. The hook reads it again whenever it changes, so a key can be rotated without a restart: issue a new key, write it to the file, then revoke the old one. The hook refuses to start if the file cannot be read, or is empty with no `MEMMACHINE_API_KEY` to use instead; a file found empty later (mid-rotation) keeps the last key read |
| `MEMMACHINE_OPENWEBUI_KEYS` | (none) | Open WebUI's shared LiteLLM key(s), comma-separated, each by its alias or its hash. A request on one is for the user named in Open WebUI's signed token (below) |
| `MEMMACHINE_OPENWEBUI_JWT_SECRET` | — (required with `MEMMACHINE_OPENWEBUI_KEYS`) | The secret Open WebUI signs its user token with (Open WebUI's `FORWARD_USER_INFO_HEADER_JWT_SECRET`, or the signer's beside an Open WebUI older than 0.10), at least 32 bytes. The hook checks each token with it. With `MEMMACHINE_OPENWEBUI_KEYS` set and this missing or shorter, the hook refuses to start |
| `MEMMACHINE_NO_PERSON_KEYS` | (none) | Keys several people use (a team's, a job's), comma-separated by alias or hash. They get no memory, even if they have an owner email |
| `MEMMACHINE_CA_CERT` | (system CAs) | The Platform's CA (PEM), to check its certificate against |
| `MEMMACHINE_CLIENT_CERT`, `MEMMACHINE_CLIENT_KEY` | (none) | This LiteLLM's certificate and key (PEM), for a platform that requires mutual TLS. Both or neither; any of the three needs an `https://` `MEMMACHINE_BASE_URL`. (#1561 leaves a client certificate for the trusted gateway undesigned.) |
| `MEMMACHINE_API_PREFIX` | `/v2` | The memory API's path. `/v2` is where MemMachine-Platform serves it (#1618) |
| `MEMMACHINE_AGENT_ID` | (none) | The Open WebUI adapter's stored client name (`agent_id`, `client`, and `producer` of its answers). Unset: `openwebui` for a request on Open WebUI's key, `other` for any other client this adapter takes. The platform's console shows it as the producer. Set it only to keep an earlier name, such as `litellm` (the default before 2026-12-03). It changes only what is stored: `X-MemMachine-Client` still says `openwebui` or `other` |
| `MEMMACHINE_BLOCK_MAX_CHARS` | `10000` | The memory block's size in characters, header included. Memories go in whole, in rank order; one that does not fit is left out (logged), never cut. |
| `MEMMACHINE_CLAUDE_CODE_AGENT_ID` | `claude-code` | The Claude Code adapter's client name, stored with each turn (`agent_id`, `client`, and `producer` of its answers) and sent in `X-MemMachine-Client`. For the platform to count it, keep it to lowercase letters, digits, `_` and `-`, at most 32 bytes |
| `MEMMACHINE_TOP_K` | `8` | Search result count |
| `MEMMACHINE_TIMEOUT` [`MEMMACHINE_SEARCH_TIMEOUT`] | `10` | Seconds a search may take before the prompt goes on without memory |
| `MEMMACHINE_STORE_TIMEOUT` | `30` | Seconds one store attempt may take |
| `MEMMACHINE_STORE_RETRIES`, `MEMMACHINE_STORE_RETRY_DELAY` | `3`, `2` | Attempts after the first, each with the same `Idempotency-Key`; seconds before the first retry, doubling. A retry that finds another request probing the platform waits for the probe's outcome without using up an attempt (DEV.md, "A store's retries and the probe") |
| `MEMMACHINE_BACKOFF_BASE`, `MEMMACHINE_BACKOFF_MAX` | `5`, `300` | Seconds of the first backoff after the platform fails (it doubles with each failure in a row) and the longest; replaces `MEMMACHINE_BREAKER_*` |
| `MEMMACHINE_MODELS` | (empty) | Optional comma-separated allowlist; empty = rely on prefix only |
| `MEMMACHINE_MODEL_PREFIX` | `memmachine-` | Only model names with this prefix get the hook; empty string disables the check (applies to all models) |
| `MEMMACHINE_SEARCH_TYPES` | `episodic` | `episodic`, `semantic`, or a comma-separated combination. `all`, `*`, empty, and `[]` request all types; unknown values fail at startup. Keep `episodic`: semantic search reads org-level sets, so it would cross the person's projects |
| `MEMMACHINE_STORE_TYPES` | `episodic` | The same values, for stores, from every client (Claude Code, Open WebUI and the rest). Semantic memory stays off: MemMachine adds org-level semantic sets to every project. Open WebUI's turns were stored with every type before this setting applied to them; set `all` to keep that |
| `MEMMACHINE_TASK_PREFIX` | `### Task:` and the openings of the emoji and merged-answer prompts | How Open WebUI's own background prompts begin (a chat's title, tags, follow-up questions). A request whose last user message begins so gets no memory and is not stored; nor does Open WebUI's request to choose a tool. Comma-separated for several, in place of the defaults; `none` turns the rule off, tool choice included. With custom task prompts in Open WebUI, set it to how they begin, or give Open WebUI a task model without the `memmachine-` prefix |
| `MEMMACHINE_SESSION_IDLE` | `1800` | Seconds before an idle turn is stored and forgotten |
| `MEMMACHINE_REQUEST_MAX` | `600` | Seconds a model request may keep its turn past idle |
| `MEMMACHINE_TOOL_WAIT` | `86400` | Seconds a turn waits for a tool's result (a long command, a permission prompt left unanswered) before it is forgotten |
| `MEMMACHINE_RETRIEVAL_END` | `</context>` | Where Open WebUI's retrieval wrapper ends. In a chat with a file, a knowledge base or web search, Open WebUI puts its retrieval prompt and the sources before the person's message; only what follows the last such tag is searched with and stored. A custom retrieval prompt is recognised only in requests on `MEMMACHINE_OPENWEBUI_KEYS`, or that send `x-memmachine-client: openwebui`. Set it to your closing tag if Open WebUI has a custom retrieval prompt; `none` turns the rule off |
| `MEMMACHINE_MAX_SESSIONS` | `1000` | Turns held at once; the oldest is stored and dropped past it |
| `MEMMACHINE_DEAD_LETTER` | `dead-letter.jsonl` next to the hook | Stores whose outcome is still unknown after their retries (prompts and answers, mode 0600), resent by `python memmachine_hook.py replay [path]`; `<path>.pending` holds stores not yet done, across a restart. Its folder must be writable by the gateway: set this wherever the hook's folder is mounted read-only (logged at startup as `dead_letter_not_writable`) |
| `MEMMACHINE_TRACE` | `1` | One line per memory step (turn, search, store) on stderr, ids only, with LiteLLM's request id, which the hook sends the Platform as `X-Request-Id` so its audit log joins on it |

## The model's input limit

Every model has a maximum input size, counted in tokens. The memory block makes the request bigger. So the hook adds the block only if the request, with the block, still fits.

The hook gets both numbers from LiteLLM:

- **The limit** is `max_input_tokens` from LiteLLM's model list. A model name with several deployments has the smallest of their limits, since LiteLLM may use any of them; if one deployment's limit is unknown, so is the name's. If LiteLLM does not know a model's limit, set it in the proxy config. You can also set a lower number there to leave some room:

  ```yaml
  model_list:
    - model_name: my-model
      litellm_params: {model: openai/my-model, api_base: http://...}
      model_info: {max_input_tokens: 120000}
  ```

- **The size of the request** is LiteLLM's own token count. An image counts for a fixed 5,000 tokens, and a PDF or another file for a third of a token per character of its data: more than a model bills, so the block is left out a little early, never added past the limit. The hook never downloads an image to measure it.

If the hook cannot check, it adds no memory. That happens when the model has no known limit, or when LiteLLM's token counting is off (`disable_token_counter`). Each case is logged with the model name, so the logs show which models need a limit: `no_input_limit`, `token_counting_off`, `token_count_failed`, `block_does_not_fit`.

LiteLLM counts exactly only for models whose tokenizer it has. For other models the count is an estimate, so a request very close to the limit can still be refused by the provider.

This follows MemMachine-Platform #1561 ("What the model is handed").

## Whom a request is for

The hook calls the platform as a *trusted gateway* (MemMachine-Platform #1561, "A trusted gateway" and "Whom a request is for"). The platform trusts it to say whom each request is for, so the hook decides that from LiteLLM's own records:

- **A personal LiteLLM key** (Claude Code, aichat, any agent): the key owner's email, as LiteLLM records it (`user_email`). The key's owner must have one.
- **Open WebUI's shared key** (listed in `MEMMACHINE_OPENWEBUI_KEYS`): the email in Open WebUI's **signed** user token, `X-OpenWebUI-User-Jwt`. The hook checks it with `MEMMACHINE_OPENWEBUI_JWT_SECRET`: signed with HS256 by that secret, issued by `open-webui`, not expired (30 s of clock difference allowed), with an email.
  - Open WebUI 0.10 and later sign it themselves: set `ENABLE_FORWARD_USER_INFO_HEADERS=true` and `FORWARD_USER_INFO_HEADER_JWT_SECRET` in Open WebUI.
  - Older ones, such as 0.6.5, send the user only in plain headers. Put the signer (`deploy/owui-signer/`) between Open WebUI and LiteLLM on Open WebUI's host: it signs the same token with the same secret ([Running the signer](#running-the-signer) below).
  - The plain `X-OpenWebUI-User-Email` header is **never** trusted: whoever holds Open WebUI's key could write any email in it. A request without a token, or with one that fails a check, gets no memory call, and the hook logs `no_openwebui_token` or `bad_openwebui_token` once per key.
  - This check is ours, on top of #1561, which takes the plain header. The platform sees no difference: it still gets the person's email in `X-MemMachine-User`.
- **A key several people use** (listed in `MEMMACHINE_NO_PERSON_KEYS`), or a key with no owner email: no one. The request gets no memory call.

A personal key cannot name anyone else: on a personal key, the hook ignores Open WebUI's headers, its token included, and every other header the client sends.

Every call to the platform carries only:

```text
Authorization: Bearer <the trusted-gateway key>
X-MemMachine-User: <the person's email>
X-MemMachine-Client: <the app>               (claude-code, openwebui or other)
X-Request-Id: <LiteLLM's call id>            (so the platform's request log can be joined)
Idempotency-Key: <the store's key>           (stores only)
```

`X-MemMachine-Client` names the app the turn came from (MemMachine-Platform #1618). The platform
counts retrievals under it; without it, all of them count under `trusted_gateway`. The value is the
name of the hook's adapter that took the request, so it comes from a fixed list:

- `claude-code`: the Claude Code adapter (`MEMMACHINE_CLAUDE_CODE_AGENT_ID` changes it);
- `openwebui`: the Open WebUI adapter, on Open WebUI's key;
- `other`: any other client the Open WebUI adapter takes.

The hook never passes on what the client itself sends in `x-memmachine-client`. That header only
picks one of the adapters. If its value were passed on, each person could make up names and open
usage rows of their own. The platform stores nothing of it with a memory.

The body names no organization. It names no project either, so the turn uses the person's personal memory, unless Claude Code names a team project (below).

**A team project, from Claude Code.** A repository can make Claude Code's turns use a team project instead of personal memory. Put this in the repository's `.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_CUSTOM_HEADERS": "x-memmachine-client: claude-code\nx-memmachine-project: <the project's name>"
  }
}
```

- The value is the project's **name**, as the console shows it. Letter case does not matter. MemMachine-Platform takes the name since #1842 (merged 2026-12-16); a platform before that takes the project's ID instead, and the hook passes on either.
- A header carries only plain ASCII safely. Write any other name, such as a Korean one, percent-encoded in UTF-8: `솔루션` is `%EC%86%94%EB%A3%A8%EC%85%98`. Spaces and punctuation can stay as they are, except a `%` followed by two hex digits: write that `%` as `%25`.
- A value that can be no name (over 255 characters, blank or not UTF-8 once decoded, or with a control character) gets no memory, and the hook logs `bad_project` once per key.
- After a project is renamed, change the name here too. Until then its turns get no memory (`project-not-granted`), or use another project of yours that now has the old name.
- The repository's `ANTHROPIC_CUSTOM_HEADERS` replaces the developer's own, so keep the `x-memmachine-client` line in it too.
- Claude Code reads the repository's settings only when started in the repository's root. A session started in a subdirectory sends no project, so it uses personal memory.
- The person must belong to the project. If not, the platform refuses (`project-not-granted`): that turn gets no memory and is not stored. The hook never falls back to personal memory.
- A team project's memory is its members', so its memory block says so and each excerpt names its author: `bob (user): ...` is what Bob said, `bob (assistant): ...` an answer Bob was given. The names are the usernames the platform returns with the search; an author it does not name is `a member`. Personal memory's block is unchanged (`user: ...`).
- The hook sends it as `project_id` in the search and store bodies, as the platform's API takes it (MemMachine-Platform #1618, the implementation of #1561).
- Only Claude Code's requests are read for it. Open WebUI and other clients always use personal memory.
- #1561's first phase names no project at all. This is an addition: without the header, the hook does exactly what #1561's first phase says.

**The binding.** Each search the platform serves returns a *binding*: it names the person's account and the state of their memory at that moment. The hook keeps it with the turn and sends it back in the store's body (`binding`). If the memory was erased in between, the platform refuses the store (`binding-not-held`), so nothing erased comes back. A turn whose search was not served (refused, failed, or skipped during a backoff) has no binding, and is not stored.

**Refusals and failures.** A refusal, named as in #1561 (`account-disabled`, `quota-exceeded`, ...; the name begins the platform's error message), means no memory for that request, and a store it refuses is dropped, never kept for later. A platform that is down (a timeout, a 5xx, `unavailable`) starts a backoff: no calls for a while, then one probe. A store whose outcome is unknown is resent with the same `Idempotency-Key`, within 24 hours. DEV.md section 8 has the details.

**What the customer must make sure of** (#1561, "The customer provides"): each key with an owner email is used by that owner alone; only LiteLLM's administrators can set a key owner's email; Open WebUI's key is held by Open WebUI alone; Open WebUI's accounts are all made by a sign-in through the customer's Keycloak, with the same email as there. Open WebUI's signing secret is held only by Open WebUI (or its signer) and this LiteLLM: with the token checked, Open WebUI's key alone no longer lets anyone name a user, but the key and the secret together do.

Per-request controls:

- `x-memmachine-disable: 1`: skip the hook for this request.
- `x-memmachine-client: claude-code` or `openwebui`: the frontend naming itself, to LiteLLM. The hook uses that adapter (the turn rule), stores that adapter's client name with the turn, and sends the adapter's name to the platform in a header of the same name (above). The value the client sent never reaches the platform. Optional: without it, each adapter recognises its own requests (Claude Code by its own headers; Open WebUI takes the rest, and is known by its key). Never identity.
  This header is the hook's own, not part of MemMachine-Platform #1561, which needs nothing from a client but the request. Open WebUI v0.6.5 cannot send it: its connections carry no headers of their own. It is kept for clients that can.

## Running the signer

Only for an Open WebUI older than 0.10, such as 0.6.5. The request goes: Open WebUI → signer → LiteLLM.

- **The signer runs beside Open WebUI**: on the same host, or as a second container in Open WebUI's Kubernetes pod (a *sidecar*; containers in one pod share `127.0.0.1`). It listens only on `127.0.0.1`, and it signs whatever user the plain headers name. So anything that can reach its port can name any user: only Open WebUI may reach it.
- **LiteLLM can run anywhere**, for example as a cluster of its own. Set the signer's `SIGNER_UPSTREAM` to LiteLLM's address, and Open WebUI's `OPENAI_API_BASE_URLS` to the signer (`http://127.0.0.1:4012/v1`), not to LiteLLM.
  - When LiteLLM is on another host, use HTTPS between the signer and LiteLLM: each request carries Open WebUI's LiteLLM key and the token. Not tested yet: the signer has no CA setting of its own.
- **Two names, one value.** The secret has a different name on each side:

  | Who | Setting | Does what |
  |---|---|---|
  | the signer | `FORWARD_USER_INFO_HEADER_JWT_SECRET` | signs the token. Open WebUI 0.10's own name, so the setting moves into Open WebUI unchanged after an upgrade |
  | LiteLLM (every replica) | `MEMMACHINE_OPENWEBUI_JWT_SECRET` | checks the token |

  Put the same value in both. If they differ, every Open WebUI request gets no memory and the hook logs `bad_openwebui_token`. The chat itself still works.
- **Who makes the secret: the customer**, once. For example `openssl rand -hex 32` (32 random bytes, written as 64 characters). Keep it in the customer's secret store (a Kubernetes Secret, Vault, ...) and give it to the signer and LiteLLM only. MemMachine's platform never needs it.
  - Share this one value, never a whole file of secrets.
- **Changing the secret.** Change both sides at the same time. Between the two changes, Open WebUI requests get no memory.
- **After upgrading Open WebUI to 0.10 or later**: set `ENABLE_FORWARD_USER_INFO_HEADERS=true` and `FORWARD_USER_INFO_HEADER_JWT_SECRET` (the same value) in Open WebUI, point its `OPENAI_API_BASE_URLS` straight at LiteLLM, and remove the signer. Nothing changes in LiteLLM.

## Design notes

Load-bearing implementation details (what a turn is, reasoning models, `model_group_alias` timing, flattened auth fields, injection placement, the re-injection guard, failures) and current limitations live in [`DEV.md`](./DEV.md). README keeps only what an operator needs to deploy and verify.

## Testing

See [`TESTS.md`](./TESTS.md) for full env-var references and examples. Quick reference:

```bash
# unit (no MemMachine needed)
uv run pytest test_hook.py -q

# e2e 2-turn recall
LITELLM_TEST_VIRTUAL_KEY=sk-... python3 test_e2e_recall.py

# wipe all episodic memories in a project, straight at MemMachine core (not through the platform)
python3 tools/cleanup_memories.py            # --dry-run, --keep USER supported
```

## Verifying the deployment

After restart, sanity-check in order:

1. **LiteLLM startup log** — `docker logs <litellm>` should show `Initialized Callbacks` containing a `memmachine_hook.MemMachineHook` instance, with no import errors.
2. **2-turn recall** — on a key whose owner has an email in LiteLLM, send a fact, then ask a question that needs it:
   ```bash
   curl http://litellm.example.com/v1/chat/completions \
     -H "Authorization: Bearer <VIRTUAL_KEY>" -H "Content-Type: application/json" \
     -d '{"model":"memmachine-llm-medium","messages":[{"role":"user","content":"I like cats. Remember it."}]}'
   # wait ~5s for indexing
   curl http://litellm.example.com/v1/chat/completions \
     -H "Authorization: Bearer <VIRTUAL_KEY>" -H "Content-Type: application/json" \
     -d '{"model":"memmachine-llm-medium","messages":[{"role":"user","content":"What animal do I like?"}]}'
   ```
   The second response should mention cats.
3. **Logs** — failures are emitted through the standard Python logger even when debug is off. `MEMMACHINE_TRACE` (on by default) logs one line per memory step (turn, search, store) with LiteLLM's request id and the person's email, never keys, prompts or answers.

## References

- LiteLLM call hooks: <https://docs.litellm.ai/docs/proxy/call_hooks>
- LiteLLM custom callbacks (`CustomLogger`): <https://docs.litellm.ai/docs/observability/custom_callback>
- MemMachine REST API: <https://docs.memmachine.ai/api_reference>
- MemMachine GitHub: <https://github.com/MemMachine/MemMachine>
- Self-hosted OpenAPI spec: `GET http://memmachine.example.com/openapi.json`

## License

[Apache License 2.0](LICENSE)

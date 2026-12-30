# Tests for the MemMachine hook

This guide covers the current MemMachine integration in `litellm-ltm-hook`.

Test files, in increasing scope:

| File | Scope | Requires |
|------|-------|----------|
| `test_hook.py` | unit: the hook's core and both adapters (Claude Code, Open WebUI): whom a request is for (Open WebUI's signed user token included: forged, expired, `alg: none`, a plain header alone; the hook refusing to start without the secret), Claude Code's team project, the turn rule, the binding, refusals, the backoff (a store's retry waits for a probe that is out, set up directly so the result does not depend on which request runs first), retries, dead letters, replay, the client name Open WebUI's turns are stored under, the app named to the platform (`X-MemMachine-Client`: the adapter's name, never the client's own value, kept through replay), the turn store (a stale write refused, a change redone after another request wrote first, only one request ending a turn, a reply after its turn was swept stored nowhere). The fake platform speaks #1561's trusted-gateway interface | `httpx`, `pytest`; no network |
| `test_e2e_recall.py` | end-to-end 2-turn recall through the litellm proxy | a running LiteLLM with the hook, and a personal key whose owner has an email |
| `tools/cleanup_memories.py` | utility: delete all episodic memories in a project, straight at MemMachine core by its `org_id` (from before #1561). It does not go through the platform (#1618), which is how the hook reaches memory | MemMachine core reachable directly |

---

## `test_hook.py` — unit (pytest)

The platform (and MemMachine) is an `httpx.MockTransport` that speaks
MemMachine-Platform #1561's interface for a trusted gateway; nothing is called
over the network. One test replays real Claude Code traffic from `fixtures/`. A
few tests start a fresh Python to check how the hook loads (as LiteLLM loads it,
and its refusal to start with unusable TLS settings).

```bash
uv run pytest test_hook.py -q
```

The e2e script below covers the live recall path.

---

## `test_e2e_recall.py` — end-to-end 2-turn recall

Turn 1: tells the model a fact (stored via `async_log_success_event`).
Turn 2: asks a question that should be answerable from that fact. The hook's
`async_pre_call_hook` searches MemMachine, injects a `<memory>` block, and the
model should recall the fact.

### Env vars

| Var | Required | Default | Notes |
|-----|----------|---------|-------|
| `LITELLM_BASE_URL` | **yes** | — | litellm proxy URL (e.g. `http://litellm.example.com`) |
| `LITELLM_TEST_VIRTUAL_KEY` | **yes** | — | virtual key for the request |
| `MEMMACHINE_TEST_MODEL` | no | `memmachine-llm-medium` | model to call |
| `MEMMACHINE_TEST_FACT` | no | `my favorite color is purple` | fact to plant in turn 1 |
| `MEMMACHINE_TEST_RECALL_QUERY` | no | `what is my favorite color?` | question in turn 2 |
| `MEMMACHINE_TEST_RECALL_KEYWORD` | no | `purple` | substring expected in turn 2 answer |

### Run

```bash
LITELLM_TEST_VIRTUAL_KEY=sk-... python3 test_e2e_recall.py

# custom fact / query / keyword
LITELLM_TEST_VIRTUAL_KEY=sk-... \
MEMMACHINE_TEST_FACT="I live in Seoul" \
MEMMACHINE_TEST_RECALL_QUERY="where do I live?" \
MEMMACHINE_TEST_RECALL_KEYWORD="Seoul" \
python3 test_e2e_recall.py
```

Exits `0` on success (keyword found in answer), `1` on failure, `2` on missing env vars.

> Note: turn 2 runs 5s after turn 1 to let MemMachine index the new episode.
> If the test fails intermittently, the index may have been slow — just retry.

---

## `tools/cleanup_memories.py` — delete all episodic memories

Lists episodes via `POST /api/v2/memories/list` (paginated, no vector search) and
deletes each by uid. Useful to reset state before/after e2e runs or to wipe a user's org.

The target org_id is determined by (in priority order): `--org`, `--user`, then
the `MEMMACHINE_ORG_ID` env var. With `--user`, the org_id is slugified from the
user identifier the same way the hook does it (e.g. `alice@example.com` ->
`alice_example_com`).

### Env vars

| Var | Required | Default | Notes |
|-----|----------|---------|-------|
| `MEMMACHINE_BASE_URL` | **yes** | — | MemMachine URL (e.g. `http://memmachine.example.com`) |
| `MEMMACHINE_ORG_ID` | no | — | org to clean (raw org_id; overrides `--user`) |
| `MEMMACHINE_PROJECT_ID` | no | `default` | project to clean |

### Options

- `--org ORG_ID` — target this raw org_id directly (overrides env var)
- `--user USER_ID` — derive org_id from this user identifier (slugified), overrides env var
- `--dry-run` — list what would be deleted; delete nothing
- `--keep USER` — comma-separated users to preserve, each by email or by `producer_id` (the email, slugified) (memories stored before the hook stopped naming the person; newer ones carry `user`)

### Run

```bash
# clean a specific user's org (org_id derived from their email)
python3 tools/cleanup_memories.py --user alice@example.com

# clean a raw org_id directly
python3 tools/cleanup_memories.py --org alice_example_com

# preview what would be deleted
python3 tools/cleanup_memories.py --user alice@example.com --dry-run

# delete all but preserve alice's and bob's memories
python3 tools/cleanup_memories.py --user alice@example.com --keep alice@example.com,bob@example.com
```

---

## Typical workflow

```bash
# 1. reset state (optional, before running e2e) — clean the test user's org
python3 tools/cleanup_memories.py --user alice@example.com

# 2. run e2e recall test
LITELLM_TEST_VIRTUAL_KEY=sk-... python3 test_e2e_recall.py

# 3. reset state again (optional)
python3 tools/cleanup_memories.py --user alice@example.com
```

## Notes on the reasoning model

`memmachine-llm-medium` routes to a reasoning model (Qwen3.5-122B). If
`max_tokens` is too small, it runs out while thinking and returns no answer
(`content=null`); the hook then stores nothing for that turn (DEV.md section 1).
The e2e tests use `max_tokens=3000` so the model has room to answer. If you
change the model, adjust `max_tokens`.

# DEV — implementation notes for `memmachine_hook.py`

These notes record what we learned while running the hook in real deployments. README points here and does not repeat them.

The hook has two parts:

- **The core**, `memmachine_hook.py`: who the person is, search, store, failures.
- **One adapter per frontend**, in `memmachine_adapters/`: which requests make one turn. `claude_code.py` is for Claude Code; `openwebui.py` is for Open WebUI and every other client.

Sections 1, 4, 5 and 7 are about the Open WebUI adapter. Claude Code's adapter is described in its own file.

One detail about loading: LiteLLM loads `memmachine_hook.py` by its file path, but does not register it under the name `memmachine_hook`. The adapters `import memmachine_hook`, so Python would load the file a second time, and there would be two cores. To prevent this, the core registers itself under that name before it loads the adapters (`default_adapters()`).

## What a "turn" is

A *turn* is the hook's word, not LiteLLM's. It means: the person asks once, and the model answers once, in the end. MemMachine-Platform #1561 uses the word the same way.

LiteLLM only sees requests. Each request has its own `litellm_call_id`, and LiteLLM does not know which requests belong together. But one turn can take several requests. For example, in Claude Code, "what is in a.txt?" is:

1. Request 1: the question. The model answers "I will read the file" and calls a tool.
2. Request 2: the question plus the file's content. The model answers "a.txt says ...".

The hook works per turn, not per request:

- It searches memory once, on the turn's first request, and gives every request of the turn the same memory block.
- It stores the question and the final answer once, when the turn is over. It does not store "I will read the file".

### How the hook tells which requests make one turn

The general rule works for every client. It looks at the request's last message (system messages do not count):

- **The person's own text** starts a turn. The hook searches memory once, here.
- **A tool result** continues the turn. The hook puts the same memory block back, without searching again.
- **Only a notice** from the client (for example Claude Code's `<system-reminder>`) also continues the turn. Claude Code sends a background agent's report this way.
- **The first reply that calls no tool** ends the turn. The hook stores the question and that reply.
- **The memory block never parts a tool call from its result.** It goes before the person's message. When the person types while a tool call is pending, Claude Code sends the refused call's result and the new text in one message: the block then goes before that call, because a provider refuses a request whose tool result does not follow its call.

To know which open turn a request continues, the hook keys each turn by: the person, the LiteLLM key, Claude Code's session id (if sent), and a fingerprint (digest) of the conversation up to the person's last message. Every request of the same turn repeats that part of the conversation, so it has the same key. A new question changes it. The Open WebUI adapter's turns are keyed by the model too: Open WebUI can put one question to several models at once, and each model's answer is a turn of its own, searched and stored. Claude Code can change model within a turn, so its turns are not keyed by it.

**What counts as a notice.** Claude Code wraps its own text in many tags, so in a Claude Code request every complete XML-like block that starts a line is a notice, and is left out of the person's text. In any other client's request the person's text is kept as typed or pasted, XML and HTML included: only a `<system-reminder>` block is a notice there (`GENERIC_NOTICE_TAGS`). The stripping is one pass over the text, in linear time: it runs on the event loop, on text of any size.

**Open WebUI's retrieval wrapper.** In a chat with a file, a knowledge base or web search, Open WebUI (unless `RETRIEVAL_SYSTEM_CONTEXT=true`) puts its retrieval prompt and the retrieved sources, in `<context>...</context>`, before the person's text in the same user message. Those are not the person's words: in Open WebUI's requests (on its own key, or naming itself in `x-memmachine-client`), the person's text is what follows the last `</context>` (`without_retrieval()`, `MEMMACHINE_RETRIEVAL_END`). In any other client's request, only a text that begins as one of Open WebUI's default retrieval prompts (`RETRIEVAL_PROMPTS`) is cut so: a person may type `Summarise this: <context>...</context>` themselves, and all of it is theirs. The message sent to the model is not changed.

**A prompt typed while a tool call is pending.** When the person refuses a tool call and types a new instruction, Claude Code sends the refused call's `tool_result`, its own line `[Request interrupted by user for tool use]` and the person's text in one user message. A message of tool results that also holds the person's own text is the person's: it starts a turn, and that text is part of the turn's key, so two instructions typed at the same pending call are two turns. No recorded fixture holds an interrupt yet; the shape is from Claude Code's behaviour as described in review.

**A turn that waits for a tool.** A turn whose last reply called a tool is not swept at `MEMMACHINE_SESSION_IDLE`: the result may take long (a build, a permission prompt nobody answered). It is forgotten after `MEMMACHINE_TOOL_WAIT` (a day), or when `MEMMACHINE_MAX_SESSIONS` is reached.

**Responses tool calls.** On `/v1/responses`, every output item the client must answer continues the turn (`RESPONSES_CLIENT_CALLS`: `function_call`, `custom_tool_call`, `local_shell_call`, `shell_call`, `apply_patch_call`, `computer_call`, `mcp_approval_request`), and every `..._call_output` input item is a tool result. Items the provider runs itself (`web_search_call` and the like) are not calls.

**Call ids.** A reply is joined to its turn by LiteLLM's call id, which a client can set. If requests of two turns come under one id, neither is stored, also when the first one's last attempt failed (LiteLLM may be retrying it). The id is free again when its request succeeds, or fails for good (`async_post_call_failure_hook`).

**A stopped answer.** When the person presses Stop, LiteLLM reports the cut-off stream as a success, to bill it, with `client_disconnected` in the request's metadata. That text is not stored. The turn stays open: the same question sent again continues it, and otherwise it is dropped once idle.

**Open WebUI's own prompts.** After an answer, Open WebUI asks the chat's model for a title, tags and follow-up questions. Each is one user message that begins `### Task:` (the emoji and merged-answer prompts begin in their own way). Before an answer, in a chat with tools that does not use the model's native tool calls, it also asks the model which tool to call: one user message that quotes the chat (`History:`), under a system prompt that lists the tools (`is_tool_selection()`). Such a request is not what the person asked: it gets no memory and is not stored (`outcome=client_task` in the trace; `MEMMACHINE_TASK_PREFIX`).

A few cases follow from this:

- If the client sends the same opening again (a retry), it continues the open turn. No second search.
- If a tool result or a notice arrives and no turn is open (it ended, or the hook restarted), the request gets no memory and nothing is stored.
- A regenerated reply, after the turn has ended, is a new turn.
- A Responses request with `previous_response_id` carries no conversation, so it gets no memory.

**Claude Code with hint headers.** When the developer sets `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`, Claude Code sends more, and the hook uses it:

- A turn is all requests with the same `x-claude-code-prompt-id`, in the same session and the same project: a request that names another project (`x-memmachine-project`) is another turn, with its own search.
- Only requests with `x-claude-code-request-class: main` get memory. Subagents, titles and compaction get none.

Without hint headers, Claude Code gets the general rule. Its own background prompts (the auto-mode classifier, the session title, compaction) are recognised by their wording in Claude Code 2.1.285 and get no memory (`is_background()`). The cost: another version may word them differently, and they are then searched and stored as the person's; and a subagent's own conversation looks like the person's, so it is searched and stored as a turn of its own.

**Background agents in Claude Code.** For an agent that runs in the background, the Agent tool answers at once ("Async agent launched", with the agent's id). So the next reply calls no tool, although the work is not done. Later, the agent's report arrives as a notice: a `<task-notification>` naming the tool call that launched it (`<tool-use-id>`), or, in Claude Code 2.1.285, an `<agent-message from="the agent's id">` after the line "Another Claude session sent a message:". That line is Claude Code's, not the person's, so the hand-back is a notice and is never stored as something the person said. So:

- An agent that runs in the foreground returns its report as the Agent call's own result. Nothing is waited for: the turn ends at its answer, as any other.
- A turn that launched a background agent is held, not stored, until every agent it launched has reported.
- The report, and the requests after it, join that turn, also when the person asked something else in between. The turn is stored with the answer after the last report.
- Only the result of an Agent (or Task) call can acknowledge a launch. Bash answers "Command running in background" for its own background commands; no turn waits for those.
- If an agent never reports, the turn is stored with its last reply once it has been idle for `MEMMACHINE_SESSION_IDLE` seconds.

This follows MemMachine-Platform #1561 ("A turn").

### Where a turn is kept

A turn is plain data (`Turn`) in a *turn store* (`hook.store`). Today that is `LocalTurnStore`: the turns in this worker's memory. A store in Redis behind the same methods, so that every LiteLLM worker and replica sees the same turns, is a follow-up change.

The store finds a turn by any of its keys (the turn rule's key, Claude Code's prompt-id keys) or by its id. It always hands out a copy. Each turn has a version number:

- To change a turn, the hook reads a copy, changes it, and writes it back (`MemMachineHook._change`).
- The store writes it only if the version is still the one that was read. Then the version goes up by one.
- If another request wrote the turn in between, the write is refused. The hook reads the turn again and redoes the change, up to 20 times (then it logs `state` `conflict`).
- Ending a turn is such a write too (`delete`). So only one request can end a turn, and only that request stores it.
- Opening a turn writes it only if no turn is under its key yet. If one is (a retry of the same opening), the request joins that turn: one search per turn.

What a search finds is written into the turn when the search ends: the block, whether it was served, and its binding. The worker that runs the search hands the block to its own requests directly, as it waits for the search.

A reply whose turn is gone does nothing. For example, a request still waiting when its turn was swept: it counts as ended at the sweep, so its late reply is not stored (#1561, "Where LiteLLM runs several workers").

What stays in each worker: `hook.calls` (LiteLLM's call id → the turn's id; a request's pre-call and its success callback run in the same process), the running search tasks, the stores being sent, and the "log once" sets.

## 1. Reasoning models can return no answer

Some backend models, such as Qwen3.5-122B and Kimi-K3, are reasoning models. They think first, then answer. Both count against `max_tokens`.

If `max_tokens` is too small, the model runs out while it is still thinking. The response then has:

- `choices[0].message.content`: `null`. There is no answer.
- `choices[0].message.reasoning_content`: the thinking so far.

The hook stores only the answer, never the thinking. So a turn like this is not stored at all. This follows MemMachine-Platform #1561, which stores the prompt and the reply as written.

Before 2026-11-24, the Open WebUI adapter stored the thinking as if it were the answer. It no longer does.

**What to do:** give reasoning models a large enough `max_tokens`, so they finish thinking and write the answer. Otherwise the turn is not remembered.

## 2. The model name changes during the call

The proxy config can give a model an alias (`model_group_alias`). For example, `memmachine-llm-medium` can point to `Qwen/Qwen3.5-122B-A10B-FP8`.

LiteLLM replaces the alias with the real name after the pre-call hook and before the store hook. So the two hooks see different names in `model`:

| Hook | `model` | Example |
|------|---------|---------|
| `async_pre_call_hook` | the name the client asked for | `memmachine-llm-medium` |
| `async_log_success_event` | the real backend model | `Qwen/Qwen3.5-122B-A10B-FP8` |

Only names that start with `memmachine-` get memory. So the hook checks the name before the call (`_in_scope()`), while it still has that prefix. A turn that starts there is stored, whatever name the store hook sees. If the hook needs the original name after the call, it reads `metadata.model_group` (`request_model()`).

## 3. After the model call, LiteLLM gives less about the key

LiteLLM tells the hook which virtual key a request used. But it does so in two different ways, before and after the model call.

**Before the call** (`async_pre_call_hook`), the hook gets the whole key object, `user_api_key_dict` (a `UserAPIKeyAuth`). The hook can read `user_api_key_dict.user_email`, the key owner's email, and so on.

**After the call** (`async_log_success_event`, where the hook stores), there is no such object. Instead, LiteLLM copies some of its fields, one by one, into `kwargs["litellm_params"]["metadata"]`, each with the prefix `user_api_key_`:

```
user_api_key_user_id = "alice"
user_api_key_hash    = "88f3..."
...
```

So the hook decides who the person is only once, before the call, and keeps that with the turn. After the call, it finds the turn by LiteLLM's call id, and stores under the person it already found. Only when the call id is unknown (Claude Code with hint headers) does it find the turn by its key instead: the key's hash, the person (worked out again from what LiteLLM kept), the session and the prompt id. A turn found so is used only if it is that person's.

Two things about the call id:

- **A failed attempt keeps it.** LiteLLM reports each failed attempt of a call, then retries or falls back to another model under the same call id. So a failure does not forget the call: the success after it still finds the turn and is stored, whatever the model that answered is called.
- **A client can set it** (`x-litellm-call-id`). Every request holds its call id from its pre-call to its end, a request without memory too (a model without the prefix, `x-memmachine-disable`). If a second request comes under an id another still holds, a reply cannot be told from the other's, so neither is stored, and the id is not used again (`shared_call_id` in the log, once). One person's answer is never stored as another's.

This way, the store always goes to the same person the search was for. Section 9 says how the person is chosen.

## 4. Where the memory block goes

The block is a `role: system` message, placed **right before the last user message**. Not at the front of the conversation.

Why: model servers such as vLLM cache the start of a prompt (the prefix) when it is the same as last time. The block changes every turn. At the front, it would change the whole prompt, and nothing could be cached. Right before the last user message, the earlier conversation stays the same and can still be cached.

The three APIs keep the conversation in different places:

- Chat Completions (`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`): `data["messages"]`.
- Responses (`/v1/responses`): `data["input"]`, a string or a list of `{role, content}`.

The hook writes the block back to the same place it read the conversation from.

The client's own system prompt is not changed: Anthropic's `system` field and Responses' `instructions` field stay as they are. The block is a separate message in the conversation.

Before the pre-call hook runs, LiteLLM converts Anthropic requests to the Chat Completions shape, but not Responses requests (section 7). The adapter turns a Responses `input` into a list of messages itself (`responses_messages()`). After that, the same code reads the conversation (`last_message()`, `_content_text()` in the core) on all three APIs.

## 5. The block is never sent back, so each new turn searches again

The block exists only in the request the hook sends to the model. The client gets only the answer. LiteLLM does not save the changed request. So the next request from the client has no block in its history, and the hook searches and adds a block again for the new turn.

**The guard.** If a request already has the hook's own memory block in its history (recognised by its first words, not by `<memory>` alone, which any system prompt may mention), the hook does not search and does not add another one. The turn is not stored either: without a served search it has no binding. This is rare: it happens only when a client sends back a request the hook has already changed, for example a client that caches requests and sends one again.

## 6. Anthropic requests keep some fields elsewhere

Claude Code uses the Anthropic API (`/v1/messages`). On this API, LiteLLM puts two things in other fields than on the OpenAI API, after the model call:

| What | OpenAI API | Anthropic API |
|---|---|---|
| The model name the client asked for | `metadata.model_group` | `litellm_metadata.model_group`, or the request body's `model` |
| The key's fields (`user_api_key_hash`, ...; section 3) | `metadata` | `litellm_metadata` |

All of these are under `kwargs["litellm_params"]`. The hook reads both places: `request_meta()` merges `litellm_metadata` and `metadata`, and `request_model()` falls back to the request body.

## 7. LiteLLM converts Responses requests only part of the way

LiteLLM converts other APIs to the Chat Completions shape, so a hook can read `messages` and `choices` the same way everywhere. It does this fully for the Anthropic API, but not for the Responses API (`/v1/responses`). We checked what each hook receives:

| API | Pre-call hook gets | Store hook gets |
|-----|--------------------|-----------------|
| Chat Completions | `messages` | `messages` |
| Anthropic Messages | `messages` (converted) | `messages` |
| Responses | **`input`** (not converted) | `messages` (converted) |

So the adapter needs two extra pieces for the Responses API:

- **The request.** Before the call, it turns `input` into messages itself (`responses_messages()`).
- **The answer.** A Responses answer is an `output` list, not `choices[0].message.content`. The list has `reasoning` items (the model's thinking) and `message` items (the answer). `read_reply()` in the core keeps only the text of the `message` items.

If LiteLLM converted Responses requests and answers fully, both pieces could go. This could be reported to LiteLLM.

## 8. Failure policy

Memory never breaks a chat. If a search fails, or the hook has a bug, the request goes to the model unchanged. The person just gets no memory for that turn.

The rules below follow MemMachine-Platform #1561 ("A client's contract" and "Recommendations for a client").

### How the hook reads the platform's answer

When the platform says no, it should say why, with a name. #1561 calls these *named refusals*. Examples: `project-not-granted`, `account-disabled`, `quota-exceeded`.

The name begins the error's message. This is how MemMachine-Platform #1618, the implementation of #1561, answers:

- a JSON error: `{"code": 409, "message": "binding-not-held: ..."}`;
- or the same text as a plain-text body;
- on a store, the message may first say `Add not sent to MemMachine: `, then the name.

`refusal_of()` reads the word before the first `:`. If it is not one of #1561's names, the hook goes by the status code: 401 means `credential-refused`, and 403 is a refusal with no name. Anything else has no name.

So `project-busy` (503) does not start the backoff, and `binding-not-held` (409) and `quota-exceeded` (429) are dropped, not retried.

### What the hook does with each answer

| The platform answers | Search | Store | Starts a backoff? |
|---|---|---|---|
| A refusal by name: `account-disabled`, `project-not-granted`, `role-not-allowed`, `binding-not-held`, `quota-exceeded` | No memory. Logged once per key, project and refusal. | Dropped. Not kept for later. | No |
| `credential-refused` (or a 401 with no name): the trusted-gateway key is wrong or revoked | No memory. Logged once per key. | Not retried. Kept in the dead-letter file, for a replay with the right key. | No |
| `project-busy` (the project is being deleted) | No memory | Sent again at once | No |
| 409 that says "resend in N seconds" | — | Sent again after N seconds | No |
| 404 with no name | No memory. The project is just empty. | Kept in the dead-letter file | No |
| Another 4xx with no name (400, 422, ...) | No memory | Kept in the dead-letter file. Not retried: the same request would fail again. | No |
| 408 or 429 | No memory | Retried, then kept in the dead-letter file | No |
| `unavailable`, a 5xx with no name, a timeout, or a connection error | No memory | Retried, then kept in the dead-letter file | **Yes** |

Why a refused store is dropped and not kept: say Alice is not allowed in project `payroll` today, and an admin adds her tomorrow. If the hook kept today's store and sent it later, what she said while she was not allowed would end up in the project. #1561 forbids that.

### The backoff

A *backoff* is a pause. When the platform seems to be down, the hook stops calling it for a while, instead of making every chat wait for a timeout.

- The first failure starts a pause of `MEMMACHINE_BACKOFF_BASE` seconds (default 5).
- Each further failure in a row doubles the pause, up to `MEMMACHINE_BACKOFF_MAX` seconds (default 300).
- One outage counts once. When the platform stalls, every call in flight fails, and each of those failures is the same news: the first starts the pause, and the rest change nothing. Only the probe's failure lengthens it.
- During the pause, searches are skipped. The chat goes on without memory. The trace shows `outcome=backoff`.
- When the pause ends, the hook lets exactly one request through to test the platform. This is the *probe*. If it works, the pause is over. If it fails, a longer pause starts.
- A refusal by name never starts a pause. It means the platform is up and said no to one person.
- A store that comes during a pause waits for it to end. If the store is never sent at all, it is dropped (`dropped_not_sent`).

Each LiteLLM worker process has its own pause for now. Sharing it between workers is a follow-up change.

#### A store's retries and the probe

A store has `MEMMACHINE_STORE_RETRIES` retries (default 3) after its first try. Before each retry it waits the longer of two times:

- its own retry gap: `MEMMACHINE_STORE_RETRY_DELAY` seconds (default 2), doubled at each retry (2, 4, 8);
- what is left of the pause.

Once the pause has ended, "what is left" is 0, even while another request is out as the probe. So the store also has to look at the probe:

- **A retry that finds another request probing waits for the probe's outcome.** That wait does not use up a retry.
  - The probe worked: the pause is over, and the store is sent at once.
  - The probe failed: a longer pause has started. This retry counts as one in the pause (`category=backoff` in the log), and the next retry waits the new pause out.
  - The probe was cancelled (no outcome): the pause has ended with no probe out, so this store becomes the probe.
- **A retry that finds the pause still running** counts as used, as before. #1561 accepts this cost: a store that falls within a pause is not sent ("Recommendations for a client", Backoff).
- The wait for a probe is capped at `PROBE_WAIT_MAX`, twice the longer of the search and store timeouts. It is only a safety net, since a probe reports by its own timeout. Past the cap, the retry counts as one in the pause.
- **Searches never wait for a probe.** A search shares the person's request deadline, so it goes without memory instead.

Why: before this change, a retry that found a probe out counted as used without waiting for it. A store could spend all its retries while a slow probe, for example another turn's store, was still out, and be dead-lettered although the platform had recovered. The unit tests showed it on LiteLLM 1.108.21, where the next request's search took the probe before the store's retry did (2026-12-03, in an end-to-end run). The tests now set up the probe directly (`TestBackoff`, `probe_out`), so they no longer depend on which request runs first.

### Sending a store again: the Idempotency-Key

Sometimes a store reaches the platform and is saved, but the answer is lost, for example on a timeout. The hook cannot tell whether it was saved. If it simply sends it again, the turn could be saved twice.

The fix is an `Idempotency-Key`: a random ID the hook puts in the header of each store.

- The hook makes the key when it first sends the store, and notes the time.
- Every retry sends the same key and the same body.
- The platform saves a key and its body only once, so a retry never makes a second copy.
- The platform remembers a key for 24 hours. So the hook only sends a store again within 24 hours of the first send. After that, `replay` drops it.

### The dead-letter and pending files

- **The dead-letter file** (`MEMMACHINE_DEAD_LETTER`) holds stores that still failed after all retries, with their keys. It contains prompts and answers, so it is created with mode 0600. Run `python memmachine_hook.py replay` to send them again. Replay drops a store the platform refuses by name, one first sent more than 24 hours ago, and one written before the hook spoke #1561's interface (it has no `binding` field, and named the person another way). It does not drop on `credential-refused`: a wrong or revoked trusted-gateway key gets that for every store, so those stay in the file for a replay with the right key. Replay writes each store's key to the file before it sends anything, so a replay that is interrupted and run again cannot store a turn twice. Run again, it replays what the interrupted one left, then what was dead-lettered since.
- **The pending file** (`<dead-letter>.pending`) holds stores that are not done yet: waiting for the turn to end, or being retried. LiteLLM does not run shutdown hooks when it stops, so this file is what saves them. At startup, the hook moves them into the dead-letter file. If the dead-letter file cannot be written (then, or when a store gives up), the stores stay in the pending file and are offered to the dead-letter file again at each sweep.
- Both files need a folder the gateway can write. The default is the hook's own folder, which the README's mounts make read-only: set `MEMMACHINE_DEAD_LETTER` there. The hook logs `dead_letter_not_writable` at startup otherwise.

### What is logged

Failures go to the `memmachine_hook.errors` logger. Each memory step (turn, search, store) also goes to the `memmachine_hook.trace` logger while `MEMMACHINE_TRACE` is on (the default). A log line has only ids: the operation, the category, the status, the person, the project and the request id. It never has prompts, answers, response bodies, keys or authorization headers.

## 9. Whom a request is for

The hook calls the platform as a *trusted gateway* (MemMachine-Platform #1561, "A trusted gateway"). It sends the platform's trusted-gateway key, and names the person by email in `X-MemMachine-User`. It also names the app in `X-MemMachine-Client` (#1618): the turn's client name, which is the name of the adapter that took the request (`Turn.client`, kept as `Pair.client` for stores, retries and replays). The platform counts retrievals under it, never treats it as identity, and drops a name that is not lowercase letters, digits, `_` and `-` within 32 bytes (counted under `trusted_gateway` then). `_http_headers()` builds every call's headers from the hook's own values, so the client's own `x-memmachine-client` only ever picks an adapter. A dead-letter record from before has a client name too; one without any is replayed without the header. The platform trusts the hook's word for who the person is, so the hook decides it only from LiteLLM's own records, in `request_identity()`, before the model call (section 3):

- On Open WebUI's shared key (`MEMMACHINE_OPENWEBUI_KEYS`): the email in Open WebUI's signed token, `X-OpenWebUI-User-Jwt`, checked by `openwebui_user()` with `MEMMACHINE_OPENWEBUI_JWT_SECRET`: HS256 only (so never `alg: none`), issuer `open-webui`, `exp` required and not past (30 s leeway), an email required. No token: `no_openwebui_token`. A token that fails a check: `bad_openwebui_token`. Either way no memory call, logged once per key with what to fix. The plain `X-OpenWebUI-User-Email` header is never read. Open WebUI 0.10+ signs the token itself; before 0.10 the signer (`deploy/owui-signer/signer.py`) does, with the same claims. The hook refuses to start when `MEMMACHINE_OPENWEBUI_KEYS` is set without a secret of at least 32 bytes. This check is ours, on top of #1561 (which takes the plain header); the platform gets the same `X-MemMachine-User` either way.
- On a key listed in `MEMMACHINE_NO_PERSON_KEYS`: no one.
- On any other key: the key owner's email (`user_api_key_dict.user_email`).
- No email: no one. The request gets no memory call. The hook never falls back to a shared identity.

A key is matched by its alias or its hash. On a personal key, the hook ignores every header the client sends, Open WebUI's token and `X-OpenWebUI-User-Email` included, so a developer cannot name a colleague.

**Which memory.** The request names no organization. By default it names no project either, so the turn uses the person's personal memory (#1561, "Which project a request uses": none in the first phase).

Claude Code can name a team project, our addition to #1561's first phase:

- The header is `x-memmachine-project: <the project's name>`, set in a repository's `.claude/settings.json` (README, "A team project, from Claude Code").
- Only the Claude Code adapter reads it: `hook.project()`, which calls `requested_project()`.
- The value is the project's name, percent-decoded (UTF-8) by `requested_project()`, and sent as `project_id`. #1842 made the platform find a project by its name and refuse its ID; before it, only the ID worked. The hook does not check which it is: the platform decides. It refuses only what can be no name (`bad_project`, logged once per key): over 255 characters, blank or not UTF-8 once decoded, or holding a control character, which could also forge a log line.
- A rename between a turn's search and its store is safe: the binding names the project itself, so a store whose name now means another project is refused (`binding-not-held`) and dropped. A record kept from before #1842 names the project by its ID, so its replay is refused and dropped.
- The project is fixed when the turn starts. It is kept in the turn (`Turn.project`), in what it stores (`Pair.project`), and in the dead-letter and pending files, so a resend goes to the same project. It is also part of the turn's key: the same conversation in another project is another turn.
- The hook sends it as `project_id` in the body (`_project_fields()`), as #1618's API takes it.
- The platform checks that the person belongs to the project. If not (`project-not-granted`), the turn gets no memory and is not stored. The hook does not fall back to personal memory: #1561 never mixes personal memory with a team's.

**The binding** (#1561, "The binding"). A served search returns a binding, which the hook keeps with the turn and sends back with its store. If the person's memory was erased since the search, the platform refuses the store (`binding-not-held`). Both ways it is a `binding` field in the JSON body, as #1618's API has it: the search's answer carries it, and the store's body sends it back (`binding_of()`, `Pair.payload()`). A store that sent it anywhere else would be stored with no check.

A turn is stored only if its search was served. A turn whose search was refused, failed or was skipped in a backoff has no binding, and is not stored (`not_stored_search_not_served` in the log). The same goes for an answer the platform gave without a binding (logged once as `no_binding`), and for a 404: the block, if any, is still given, but nothing is stored, since a store without a binding is one the platform cannot check against an erasure. The platform answers a person with no memory yet with 200, an empty result and a binding. Replay drops a record with an empty binding.

What a turn keeps (its memory block) stays with the LiteLLM key it came on: a request on another key does not continue the turn.

The key itself: `MEMMACHINE_API_KEY`, or `MEMMACHINE_API_KEY_FILE`, which the hook reads again whenever the file changes. So an admin can rotate the key without a restart: issue a new one, write it to the file, revoke the old one.

## Known limitations

- **Claude Code's wrapper tags.** Claude Code adds tags such as `<system-reminder>` to the person's message. Its adapter removes them from the text it searches with and stores. The prompt sent to the model is not changed.
- **Semantic memory is off by default** (`MEMMACHINE_SEARCH_TYPES=episodic`). Its code is covered only by tests with a fake platform. If it is turned on, a search may find facts from the person's other projects.
- **A search finds everything in the person's personal memory**: what they said and what the assistant answered, from every client.
- **Team projects only from Claude Code, by a repository's header.** Open WebUI and other clients always use personal memory. How a request chooses a team project is still open in #1561 (the key, a model alias, or a header), so this may change.
- **Stores happen after the answer.** If the model call fails, nothing is stored.
- **A failed store never reaches the person.** The answer has already been sent. The hook retries the store and then keeps it in the dead-letter file (section 8). There is no alert yet.
- **One LiteLLM worker for now.** The turns are in each worker's memory (`LocalTurnStore`), and so are the backoff and the pending file. With several workers or replicas, the requests of one turn can reach different workers: then the turn gets no memory part of the way and is often not stored. Sharing all of it through Redis and Postgres is a follow-up change.
- **Streaming works.** The hook stores after the stream ends. Adding the block before the call is the same as without streaming.

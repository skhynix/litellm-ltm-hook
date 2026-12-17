"""Open WebUI, and any client no other adapter claims.

Turns follow the core's generic turn rule (memmachine_hook, "the turn rule";
DEV.md, "What a turn is"): a request that ends with the person's text starts a
turn, one that ends with a tool result continues it, and the first reply that
calls no tool ends it. So a prompt with tool rounds is searched once and stored
once.

  - APIs: /v1/chat/completions, /v1/messages, /v1/responses. A Responses request
    keeps the conversation in `input` (a string or a list of items), which this
    adapter reads as messages. One that names an earlier response
    (`previous_response_id`) carries no conversation to key a turn by, so it
    gets no memory call.
  - The block goes right before the person's message (DEV.md section 4).
  - No search when the conversation already holds a <memory> block (a client
    sent back a request the hook had changed); the turn is still stored.
  - Stored as two messages, every memory type, named by the client name below
    (`agent_id`, `client`, the answer's `producer`), or by MEMMACHINE_AGENT_ID
    where the deployment sets one (memmachine_hook.Pair, style "openwebui").
  - Session (stored with the turn): `x-memmachine-session`, else LiteLLM's
    metadata session_id, else none.
  - Always the person's personal memory: `x-memmachine-project` is not read here
    (on Open WebUI's key, a connection header is the same for everyone).

This adapter is last in memmachine_hook.default_adapters() and claims every
request of its call types the adapters before it did not; a request naming it
(`x-memmachine-client: openwebui`, an Open WebUI connection header) is always
its own. The client name it stores with a turn is `openwebui` for a request on
Open WebUI's key (MEMMACHINE_OPENWEBUI_KEYS) or that names it, `other` for the rest.
"""

import memmachine_hook as core

CALL_TYPES = ("completion", "acompletion", "anthropic_messages", "aanthropic_messages",
              "aresponses", "responses")
MARKER = "<memory>"   # how the core's block (memmachine_hook.build_block) begins


def responses_messages(inp) -> list:
    """/v1/responses `input` as a messages list: a bare string is one user message."""
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}] if inp.strip() else []
    if isinstance(inp, list):
        return [m for m in inp if isinstance(m, dict)]
    return []


def has_memory_block(messages) -> bool:
    return any(isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str)
               and MARKER in m["content"] for m in messages)


class OpenWebUIAdapter(core.Adapter):
    name = "openwebui"
    call_types = CALL_TYPES
    frontend = "openwebui"

    def claims(self, call_type, headers) -> bool:
        return call_type in self.call_types

    async def pre_call(self, hook, user_api_key_dict, data, headers) -> None:
        if not core._in_scope(data.get("model")):
            return
        call_id = data.get("litellm_call_id")
        if not call_id or data.get("previous_response_id"):
            return
        # /v1/responses carries the conversation as `input`; LiteLLM keeps it there.
        responses = "messages" not in data and "input" in data
        messages = responses_messages(data.get("input")) if responses else data.get("messages")
        if not isinstance(messages, list):
            return
        ident = hook.identity(user_api_key_dict, headers, call_id)
        if ident is None:
            return
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        session_id = core._header(headers, "x-memmachine-session") or metadata.get("session_id") or "default"
        # The client name stored with the turn: Open WebUI on its own key, or when
        # the request says so.
        named = core._header(headers, core.H_FRONTEND).lower() == self.frontend
        before = len(messages)
        await hook.turn_request(ident, data, messages, call_id,
                                client="openwebui" if ident.shared or named else "other",
                                session_id=str(session_id), style="openwebui",
                                search=not has_memory_block(messages))
        if responses and len(messages) != before:
            data["input"] = messages

    async def on_success(self, hook, kwargs, response_obj, headers) -> None:
        call_id = kwargs.get("litellm_call_id")
        turn_id = hook.calls.pop(call_id, None)
        if turn_id is not None:
            await hook.reply(turn_id, response_obj, call_id)

    async def on_failure(self, hook, kwargs, headers) -> None:
        turn_id = hook.calls.pop(kwargs.get("litellm_call_id"), None)
        if turn_id is not None:
            await hook.request_failed(turn_id)

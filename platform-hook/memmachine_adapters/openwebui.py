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
  - No search when the conversation already holds the hook's own memory block (a
    client sent back a request the hook had changed), and so nothing stored: a turn
    without a served search has no binding. Another system prompt that only mentions
    <memory> is not that block.
  - Stored as two messages, the memory types of MEMMACHINE_STORE_TYPES, named by
    the client name below (`agent_id`, `client`, the answer's `producer`), or by
    MEMMACHINE_AGENT_ID where the deployment sets one (memmachine_hook.Pair, style
    "openwebui").
  - The person's text is kept as typed or pasted, XML and HTML included. Only a
    <system-reminder> block is taken for a client's notice
    (memmachine_hook.GENERIC_NOTICE_TAGS).
  - Open WebUI's retrieval wrapper is not the person's text: in a chat with a file,
    a knowledge base or web search it puts its retrieval prompt and the sources,
    in <context>...</context>, before the person's message. The search query and
    the stored prompt are what follows the last </context>
    (memmachine_hook.without_retrieval; MEMMACHINE_RETRIEVAL_END names another
    closing tag for a custom retrieval prompt, `none` turns the rule off). In a
    request not known to be Open WebUI's (client name `other`), only text that begins
    as Open WebUI's default retrieval prompt is cut so.
  - One question put to several models at once (Open WebUI can) is a turn per
    model: each is searched, and each answer is stored.
  - Open WebUI's own background requests get no memory: after an answer it asks the
    chat's model for a title, tags, follow-up questions and more, each as one user
    message that starts with `### Task:` (an emoji and a merge of several answers
    start in their own way). Before an answer, in a chat with tools that does not use
    the model's native tool calls, it asks which tool to call (is_tool_selection).
    Such a request is neither searched nor stored. MEMMACHINE_TASK_PREFIX changes
    the prefixes (comma-separated; `none` turns the rule off, tool selection
    included). A deployment whose Open WebUI has custom task prompts sets it to how
    they begin, or gives Open WebUI a task model without the `memmachine-` prefix.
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

import os
import re

import memmachine_hook as core

# How Open WebUI's own background prompts begin (its default templates): most of
# them, then the emoji's and the merge of several models' answers.
DEFAULT_TASK_PREFIX = ("### Task:,Your task is to reflect the speaker's likely facial expression,"
                       "You have been provided with a set of responses from various models")
_TASK_PREFIX = os.environ.get("MEMMACHINE_TASK_PREFIX", DEFAULT_TASK_PREFIX).strip()
TASK_PREFIXES = () if _TASK_PREFIX.lower() == "none" else tuple(
    p.strip() for p in _TASK_PREFIX.split(",") if p.strip())

CALL_TYPES = ("completion", "acompletion", "anthropic_messages", "aanthropic_messages",
              "aresponses", "responses")
# How the core's block (memmachine_hook.build_block) begins, whoever's memory it is:
# <memory>, and the first words of the line after it.
MARKER = os.path.commonprefix([core.MEMORY_HEADER, core.TEAM_MEMORY_HEADER])
# Open WebUI's tool selection: how its default system prompt's line begins, and its
# user message, which quotes the chat (`Query: History:` in 0.6).
_TOOLS_PROMPT = re.compile(r"(?m)^Available Tools:")
_TOOLS_HISTORY = re.compile(r'(?:Query: )?History:\n[A-Z]+: """')


def responses_messages(inp) -> list:
    """/v1/responses `input` as a messages list: a bare string is one user message."""
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}] if inp.strip() else []
    if isinstance(inp, list):
        return [m for m in inp if isinstance(m, dict)]
    return []


def is_tool_selection(messages) -> bool:
    """Whether the request is Open WebUI asking which tool to call: one user message,
    which quotes the chat's last messages, or, under the system prompt that lists the
    tools, is only the question (a chat's first one)."""
    chat = [m for m in messages if not core._is_system(m)]
    if len(chat) != 1 or not isinstance(chat[0], dict) or chat[0].get("role") != "user":
        return False
    text = core._content_text(chat[0].get("content"))
    return bool(_TOOLS_HISTORY.match(text)) or (text.startswith("Query: ") and any(
        _TOOLS_PROMPT.search(core._content_text(m.get("content"))) for m in messages if core._is_system(m)))


def is_task(messages, openwebui: bool = False) -> bool:
    """Whether the request is one of the client's own background prompts (a title,
    tags, follow-up questions, the choice of a tool), not what the person asked: its
    last user message begins with one of TASK_PREFIXES, or it is_tool_selection.
    `openwebui`: the request is known to be Open WebUI's (core.without_retrieval)."""
    if not TASK_PREFIXES:
        return False
    if is_tool_selection(messages):
        return True
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            # Without Open WebUI's retrieval wrapper: an older retrieval prompt of its
            # own begins the same way, before a question the person did ask.
            text = core.without_retrieval(core._content_text(message.get("content")), openwebui)
            return text.lstrip().startswith(TASK_PREFIXES)
    return False


def has_memory_block(messages) -> bool:
    """Whether the conversation holds a block this hook added."""
    return any(isinstance(m, dict) and m.get("role") == "system" and MARKER in core._content_text(m.get("content"))
               for m in messages)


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
        # The client name stored with the turn: Open WebUI on its own key, or when
        # the request says so.
        named = core._header(headers, core.H_FRONTEND).lower() == self.frontend
        client = core.OPENWEBUI_CLIENT if ident.shared or named else "other"
        if is_task(messages, client == core.OPENWEBUI_CLIENT):
            core._trace("turn", request=call_id, user=ident.person, outcome="client_task")
            return
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        session_id = core._header(headers, "x-memmachine-session") or metadata.get("session_id") or "default"
        before = len(messages)
        await hook.turn_request(ident, data, messages, call_id,
                                client=client,
                                session_id=str(session_id), style="openwebui",
                                search=not has_memory_block(messages))
        if responses and len(messages) != before:
            data["input"] = messages

    async def on_success(self, hook, kwargs, response_obj, headers) -> None:
        call_id = kwargs.get("litellm_call_id")
        turn_id, running = hook.finished_call(call_id)
        if turn_id is not None:
            await hook.reply(turn_id, response_obj, call_id, running=running)

    async def on_failure(self, hook, kwargs, headers) -> None:
        # The call keeps its place (hook.finished_call): a retry or a fallback that
        # then succeeds comes under the same call id, and is stored.
        turn_id, _ = hook.finished_call(kwargs.get("litellm_call_id"), failed=True)
        if turn_id is not None:
            await hook.request_failed(turn_id)

"""Claude Code: which requests make one turn.

With Claude Code's hint headers on (the developer sets
CLAUDE_CODE_GATEWAY_HINT_HEADERS=1):
  - A turn is one `x-claude-code-prompt-id` in one session of one key.
  - Only `x-claude-code-request-class: main` requests get memory. Subagents,
    titles, the auto-mode classifier and compaction get none.
  - A main request with no prompt id follows the core's generic turn rule.

Without the hint headers, every request follows the generic turn rule
(memmachine_hook, "the turn rule"), but Claude Code's own background prompts get no
memory: the auto-mode classifier, the session title and compaction, each recognised
by how Claude Code 2.1.285 words it (is_background). The cost: another version's
wording may not be recognised, and a subagent's own conversation looks like the
person's, so its task is searched and stored as a turn of its own.

A background agent. Claude Code's Agent tool returns at once ("Async agent
launched", with the agent's id), so the reply after it calls no tool. The agent's
report comes later, as a notice with a prompt id of its own: a <task-notification>
naming the Agent call's tool-use id, or (2.1.285) an <agent-message> naming the
agent. Then comes the answer the person waits for. So a turn that launched an
agent is held, not stored, until every agent it launched has reported; the report
and the requests after it under its prompt id join that turn. If an agent never
reports, the turn is stored with its last reply once it is idle. An agent that
runs in the foreground returns its report as the Agent call's result: nothing is
waited for, and the turn ends at its answer as any other.

A team project. A repository's .claude/settings.json can name one in
ANTHROPIC_CUSTOM_HEADERS: `x-memmachine-project: <the project's name>`
(percent-encoded where a header cannot carry it). The turn searches and stores there instead of the
person's personal memory. A value that can be no name gets no memory call
(logged once per key, `bad_project`); a project the person does not belong to is
refused by the platform (project-not-granted): no memory for the turn, nothing
stored, never personal memory instead. Only this adapter reads the header.

  MEMMACHINE_CLAUDE_CODE_AGENT_ID  default claude-code: this adapter's client name
                                   (the stored agent_id, and X-MemMachine-Client)
"""

import os

import memmachine_hook as core

AGENT_ID = os.environ.get("MEMMACHINE_CLAUDE_CODE_AGENT_ID", "claude-code").strip() or "claude-code"

# Claude Code hint headers (CLAUDE_CODE_GATEWAY_HINT_HEADERS=1).
H_CLASS = "x-claude-code-request-class"
H_SESSION = "x-claude-code-session-id"
H_PROMPT = "x-claude-code-prompt-id"


def is_background(messages) -> bool:
    """Whether a request without hint headers is one of Claude Code's own prompts, by
    its shape in 2.1.285 (fixtures/): the auto-mode classifier (one message: the
    <transcript> to judge, and to answer with <block>), the session's title (one
    message: the <session>, then what to write) or compaction (the conversation, then
    a last text block with the instruction)."""
    chat = [m for m in messages if not core._is_system(m)] if isinstance(messages, list) else []
    if not chat or not isinstance(chat[-1], dict) or chat[-1].get("role") != "user":
        return False
    content = chat[-1].get("content")
    blocks = [core._content_text([b]) for b in content] if isinstance(content, list) else [core._content_text(content)]
    if any(block.startswith("CRITICAL: Respond with TEXT ONLY.") for block in blocks):
        return True
    text = "\n".join(blocks).lstrip()
    if len(chat) != 1 or not text.startswith(("<transcript>", "<session>")):
        return False
    _, transcript, asked = text.rpartition("</transcript>")
    if transcript:
        return "<block>" in asked
    _, session, asked = text.rpartition("</session>")
    return bool(session) and asked.lstrip().startswith("Write the title")


class ClaudeCodeAdapter(core.Adapter):
    call_types = core.ANTHROPIC_CALL_TYPES
    frontend = "claude-code"

    @property
    def name(self) -> str:
        return AGENT_ID

    def claims(self, call_type, headers) -> bool:
        if call_type not in self.call_types:
            return False
        return any(core._header(headers, h) for h in (H_CLASS, H_SESSION, H_PROMPT)) \
            or core._header(headers, "user-agent").startswith("claude-cli/")

    @staticmethod
    def _key(ident, headers, project):
        """The turn's key under the hint headers: one prompt id in one session of one
        person on one key, in one project. The person too: on a key several people use
        (Open WebUI's, where the signed token names the person), the session and prompt
        ids are the client's to choose, and must never lead one person to another's
        turn. The project too ("" for personal memory): a request that names another
        project is another turn, with its own search, which the platform may refuse.
        It never gets the first one's block, nor is it stored in the first one's project."""
        return ("cc", ident.key_id, ident.person, project,
                core._header(headers, H_SESSION), core._header(headers, H_PROMPT))

    async def pre_call(self, hook, user_api_key_dict, data, headers) -> None:
        request_class = core._header(headers, H_CLASS)
        if request_class and request_class != "main":
            return
        if not core._in_scope(data.get("model")):
            return
        call_id = data.get("litellm_call_id")
        ident = hook.identity(user_api_key_dict, headers, call_id)
        if ident is None:
            return
        project = hook.project(user_api_key_dict, headers, call_id)
        if project is None:
            return
        messages = data.get("messages")
        if not request_class and is_background(messages):
            core._trace("turn", request=call_id, user=ident.person, outcome="client_task")
            return
        session = core._header(headers, H_SESSION)
        if not request_class or not core._header(headers, H_PROMPT):
            await hook.turn_request(ident, data, messages, call_id, client=self.name,
                                    session_key=session, session_id=session or "default", project=project)
            return

        key = self._key(ident, headers, project)
        turn = await hook.store.get(key)
        kind, last = core.last_message(messages)
        if turn is not None and turn.user != ident.person:
            # Never another person's turn, whatever the key says.
            core._trace("turn", request=call_id, user=ident.person, outcome="not_their_turn")
            return
        if turn is None:
            if kind == core.NOTICE:
                # A new prompt id that is only a notice: a background agent's report
                # joins the turn that launched it. Anything else (a background Bash
                # task, a late report) gets no memory.
                turn = await hook.mark_reported(ident.person, core.reported_launches(messages[last]))
                if turn is None:
                    core._trace("turn", request=call_id, user=ident.person, outcome="no_open_turn")
                    return
                await hook.store.alias(turn.id, key)
            elif kind == core.PERSON:
                turn = hook.new_turn(ident, self.name, session or "default", core._header(headers, H_PROMPT),
                                     core._person_text(messages[last]), hook.clock(), index=last,
                                     project=project)
                turn = await hook.open_turn(turn, key, call_id)
                if turn is None:
                    return
            else:
                core._trace("turn", request=call_id, user=ident.person, outcome="no_open_turn")
                return
        elif kind is not None:
            await hook.continued(turn, kind, messages, last)
        await hook.attach(turn, call_id)
        await hook.inject(turn, messages, hook.block_index(turn, messages), data, request_id=call_id)

    async def _turn_id(self, hook, kwargs, headers, failed=False):
        """(the id of the turn a finished request belongs to, or None; whether the
        request still counts as running in it: hook.finished_call)."""
        request_class = core._header(headers, H_CLASS)
        if request_class and request_class != "main":
            return None, False
        call_id = kwargs.get("litellm_call_id")
        known = bool(call_id) and call_id in hook.calls
        turn_id, running = hook.finished_call(call_id, failed)
        if known or not (request_class and core._header(headers, H_PROMPT)):
            # The request's pre-call found its turn, and checked the model then: the
            # reply may come from a fallback model of any name.
            return turn_id, running
        # No pre-call of this request is known here: find the turn by its key, for
        # the model the client asked for.
        params = kwargs.get("litellm_params") or {}
        body = (params.get("proxy_server_request") or {}).get("body")
        asked = body.get("model") if isinstance(body, dict) else None
        if not (core._in_scope(asked) or core._in_scope(core.request_model(kwargs))):
            return None, False
        ident = hook.finished_identity(kwargs, headers)
        try:
            project = core.requested_project(headers)
        except core.NoMemory:
            return None, False
        turn = await hook.store.get(self._key(ident, headers, project)) if ident is not None else None
        if turn is None or turn.user != ident.person:
            return None, False
        return turn.id, True

    async def on_success(self, hook, kwargs, response_obj, headers) -> None:
        turn_id, running = await self._turn_id(hook, kwargs, headers)
        if turn_id is not None:
            await hook.reply(turn_id, response_obj, kwargs.get("litellm_call_id"), running=running)

    async def on_failure(self, hook, kwargs, headers) -> None:
        turn_id, _ = await self._turn_id(hook, kwargs, headers, failed=True)
        if turn_id is not None:
            await hook.request_failed(turn_id)

"""Claude Code: which requests make one turn.

With Claude Code's hint headers on (the developer sets
CLAUDE_CODE_GATEWAY_HINT_HEADERS=1):
  - A turn is one `x-claude-code-prompt-id` in one session of one key.
  - Only `x-claude-code-request-class: main` requests get memory. Subagents,
    titles, the auto-mode classifier and compaction get none.
  - A main request with no prompt id follows the core's generic turn rule.

Without the hint headers, every request follows the generic turn rule
(memmachine_hook, "the turn rule"). The cost: a subagent's own conversation
looks like the person's, so its task is searched and stored as a turn of its own.

A background agent. Claude Code's Agent tool returns at once ("launched"), so the
reply after it calls no tool. The agent's report comes later, as a notice
(a <task-notification> naming the Agent call's tool-use id), with a prompt id of
its own, and then the answer the person waits for. So a turn that launched an
agent is held, not stored, until every agent it launched has reported; the report
and the requests after it under its prompt id join that turn. If an agent never
reports, the turn is stored with its last reply once it is idle.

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
    def _key(token, headers):
        """The turn's key under the hint headers: one prompt id in one key's session."""
        return ("cc", token, core._header(headers, H_SESSION), core._header(headers, H_PROMPT))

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
        session = core._header(headers, H_SESSION)
        if not request_class or not core._header(headers, H_PROMPT):
            await hook.turn_request(ident, data, messages, call_id, client=self.name,
                                    session_key=session, session_id=session or "default", project=project)
            return

        key = self._key(getattr(user_api_key_dict, "token", None), headers)
        turn = await hook.store.get(key)
        kind, last = core.last_message(messages)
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
        elif kind == core.NOTICE:
            await hook.mark_reported(ident.person, core.reported_launches(messages[last]))
        await hook.attach(turn, call_id)
        await hook.inject(turn, messages, hook.block_index(turn, messages), data, request_id=call_id)

    async def _turn_id(self, hook, kwargs, headers):
        """The id of the turn a finished request belongs to, or None."""
        request_class = core._header(headers, H_CLASS)
        if request_class and request_class != "main":
            return None
        if not core._in_scope(core.request_model(kwargs)):
            return None
        turn_id = hook.calls.pop(kwargs.get("litellm_call_id"), None)
        if turn_id is None and request_class and core._header(headers, H_PROMPT):
            turn = await hook.store.get(self._key(core.request_meta(kwargs).get("user_api_key_hash"), headers))
            turn_id = turn.id if turn is not None else None
        return turn_id

    async def on_success(self, hook, kwargs, response_obj, headers) -> None:
        turn_id = await self._turn_id(hook, kwargs, headers)
        if turn_id is not None:
            await hook.reply(turn_id, response_obj, kwargs.get("litellm_call_id"))

    async def on_failure(self, hook, kwargs, headers) -> None:
        turn_id = await self._turn_id(hook, kwargs, headers)
        if turn_id is not None:
            await hook.request_failed(turn_id)

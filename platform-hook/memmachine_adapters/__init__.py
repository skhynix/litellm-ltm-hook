"""Frontend adapters for memmachine_hook: how one frontend's traffic becomes turns.

The core (memmachine_hook) owns everything shared: whom a request is for, the
platform client, the turn rule, search, the memory block, storing, retries, dead
letters and tracing. An adapter decides which requests are its own, and which of
them make one turn for its frontend. It subclasses memmachine_hook.Adapter:

  name                        the client name stored with a turn, and sent to the
                              platform as X-MemMachine-Client
  frontend                    the `x-memmachine-client` value that names this adapter
  claims(call_type, headers)  True if the request is this frontend's (used when the
                              request names no adapter)
  pre_call(hook, key, data, headers)        before the model call. Most adapters
                              call hook.identity() and then hook.turn_request(), the
                              general turn rule. One with a rule of its own (Claude
                              Code's prompt id) uses hook.store.get() to find a turn
                              by its own key, hook.new_turn(), hook.open_turn(),
                              hook.store.alias(), hook.attach() and hook.inject()
  on_success(hook, kwargs, response, headers)  after it: hook.reply(turn id, response)
                              for the request's turn (hook.calls: LiteLLM's call id ->
                              the turn's id)
  on_failure(hook, kwargs, headers)          hook.request_failed(turn id)

pre_call, on_success and on_failure are coroutines. A turn is plain data in the
turn store (hook.store): an adapter reads copies and changes a turn only through
the hook's methods, which write it back only if no other request wrote it since
(DEV.md, "Where a turn is kept").

A request naming an adapter (`x-memmachine-client`, on one of its call types)
goes to it; otherwise the first adapter in memmachine_hook.default_adapters()
whose claims() is True handles it; none = no memory. To add a frontend: a module
here and an entry there.
"""

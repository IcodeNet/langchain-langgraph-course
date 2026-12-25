# Middleware

## Concept

The agent of lesson 5 does what its model decides. That is its strength and its risk. A customer pastes an email address and a phone number into the chat, and both go to the model. A confused model asks for the same tool forty times. A model that can place orders places one that nobody wanted. You cannot fix these by asking the model nicely in the system prompt, because a prompt is a request and the model may ignore it. You need checks that run in your code, around the model, whatever the model says. Such checks are called **guardrails**.

LangChain 1.x gives you one place for them: **middleware**. Middleware is code that you attach to an agent, and it runs at fixed points of the agent's loop. Each point is a **hook**: before the model is called, after it has answered, around a tool call, and so on. At a hook, your code can look at what is going through, change it, answer in place of the model or the tool, or stop the run. The model never knows that the middleware is there.

Why it matters: from now on an agent is not only a model and its tools. It is a model, its tools and the rules around them, and the rules are ordinary Python that you can test without a model. This lesson builds the rules for the shop assistant: masking personal data, limiting the calls, capping the size of an order, keeping an audit log and, most important, pausing for a person to approve an order before it is placed.

```text
question ─► [ before_agent ] ─► [ before_model ] ─► ( wrap_model_call ( model ) ) ─► [ after_model ]
                                      ▲                                                   │
                                      │                       no tool asked ──────────────┤
                                      │                                                   ▼ tools asked
                                 tool results ◄─ ( wrap_tool_call ( tool ) ) ◄────────────┘
                                                                        done ─► [ after_agent ] ─► the answer
```

## Theory

**Middleware is a list of objects.** You pass it to `create_agent` as `middleware=[...]`. The classes and decorators live in `langchain.agents.middleware`, and the guides are the [LangChain middleware overview](https://docs.langchain.com/oss/python/langchain/middleware/overview) and the [list of built-in middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in). Everything below is checked against the installed packages (langchain 1.7.1, langgraph 1.3.5).

```python
from langchain.agents import create_agent

agent = create_agent(model, tools, system_prompt="...", middleware=[first, second])
```

**There are six hooks.** They come in two kinds:

| Hook | When it runs | What it is for |
|---|---|---|
| `before_agent(state, runtime)` | Once, when the run starts | Check or change the incoming messages |
| `before_model(state, runtime)` | Before every model call | Count calls, trim the messages, stop the run |
| `after_model(state, runtime)` | After every model reply, before any tool runs | Check the reply, ask a person |
| `after_agent(state, runtime)` | Once, when the run is over | Log, clean up |
| `wrap_model_call(request, handler)` | Around every model call | Change the request (model, tools, prompt), retry, fall back |
| `wrap_tool_call(request, handler)` | Around every tool call | Change the arguments, block the call, retry, log |

The first four are **node hooks**. LangGraph adds each of them to the agent's graph as a node of its own, named after the middleware and the hook. They receive the `state` (the dictionary of lesson 5, with its `messages` list) and a `runtime` (information about the run). They return `None` to change nothing, or a dictionary of state updates. For an agent with a middleware class `Audit` that defines all four, `list(agent.get_graph().nodes)` is `['__start__', 'model', 'tools', 'Audit.before_agent', 'Audit.before_model', 'Audit.after_model', 'Audit.after_agent', '__end__']`.

The last two are **wrap hooks**. They are not nodes; they surround a call. They receive a `request` that describes the call and a `handler`, a function that makes the call. Your code decides what happens:

- call `handler(request)` and return its result, so that nothing changes;
- change the request first, with `request.override(...)`, which returns a changed copy (the original stays as it was);
- call the handler again, to retry;
- do not call it, and return an answer of your own. That is how a middleware blocks a tool.

For `wrap_tool_call` the request is a `ToolCallRequest` with `tool_call` (a dictionary with `name`, `args` and `id`), `tool`, `state` and `runtime`, and the answer is a `ToolMessage`. For `wrap_model_call` the request is a `ModelRequest` with `model`, `messages`, `system_message`, `tools` and more, and the answer is a `ModelResponse` (or an `AIMessage`).

**Two ways to write middleware.** A class that extends `AgentMiddleware` overrides the hooks it needs; the other hooks do nothing. Use it when the middleware keeps state of its own, as the audit log of this lesson does. A decorator turns a single function into a middleware: `@before_model`, `@after_model`, `@before_agent`, `@after_agent`, `@wrap_model_call` and `@wrap_tool_call`, and also `@dynamic_prompt`, which sets the system prompt for each model call.

```python
from langchain.agents.middleware import AgentMiddleware, wrap_tool_call

class CountMessages(AgentMiddleware):                      # a class
    def before_model(self, state, runtime):
        print("messages so far:", len(state["messages"]))   # returns None: no change

@wrap_tool_call                                            # a function
def log_tool(request, handler):
    print("calling", request.tool_call["name"])
    return handler(request)                                # nothing changes
```

A hook can also end the run. A `before_model` hook that is declared with `can_jump_to=["end"]` (as in `@before_model(can_jump_to=["end"])`) returns `{"jump_to": "end", "messages": [...]}`, and the agent finishes with those messages. The built-in limits below work like this. Every hook has an async twin whose name starts with `a` (`abefore_model`, `awrap_tool_call`), for `ainvoke` and `astream`; this course uses the synchronous ones.

**The order of the list matters.** With two middleware, `A` then `B` (checked by running them with a fake model that asks for one tool):

```text
before_agent:  A, B                 wrap_model_call and wrap_tool_call:  A wraps B wraps the call
before_model:  A, B                 after_model:  B, A      (reverse order)
after_agent:   B, A                 (reverse order)
```

The first middleware is the **outermost** layer: its `before` hooks run first, its `after` hooks run last, and its wrap hooks surround everything inside. Put the middleware that must see everything first, such as one that masks personal data. A middleware that comes later sees only what the earlier ones let through.

**Built-in middleware.** LangChain ships many. This lesson uses five. Each is a class that you create with settings, and the settings below are the ones that the lesson uses.

| Class | What it does | Settings |
|---|---|---|
| `PIIMiddleware` | Finds personal data in the messages and hides it | `pii_type`, `strategy`, `detector` |
| `ModelCallLimitMiddleware` | Stops a run after too many model calls | `run_limit`, `thread_limit`, `exit_behavior` |
| `ToolCallLimitMiddleware` | Blocks tool calls after too many | `run_limit`, `thread_limit`, `tool_name`, `exit_behavior` |
| `SummarizationMiddleware` | Replaces the old part of a long conversation with a summary | `model`, `trigger`, `keep` |
| `HumanInTheLoopMiddleware` | Pauses the run until a person decides about a tool call | `interrupt_on` |

There are others, for example `ModelRetryMiddleware`, `ToolRetryMiddleware`, `ModelFallbackMiddleware` and `TodoListMiddleware`; see the built-in list.

**Masking personal data.** PII means personally identifiable information: data that points to a real person, such as an email address. `PIIMiddleware("email", strategy="redact")` finds email addresses in the messages before the model is called and replaces them. The built-in types are `email`, `credit_card`, `ip`, `mac_address` and `url`. For anything else you pass your own **regular expression** (a pattern that describes a kind of text) as `detector=`, with a name of your choice: `PIIMiddleware("phone", detector=r"07\d{3}\s?\d{6}", strategy="redact")`. That pattern is simplified: the lesson's own `PHONE_PATTERN` constant in `main.py` also accepts numbers that start with +44, such as `+44 7700 900123`. The `strategy` decides what replaces the match:

| `strategy` | A match such as `jo.smith@example.com` becomes |
|---|---|
| `"redact"` | `[REDACTED_EMAIL]` |
| `"mask"` | `jo.smith@****.com` (part of it stays readable) |
| `"hash"` | `<email_hash:aa6d229d>` (always the same for the same address, so you can still tell that two messages came from one address) |
| `"block"` | Nothing: the run raises `PIIDetectionError` |

Two facts matter. First, the change is made to the messages in the agent's state, not only to the copy that the model sees, so the saved conversation holds the masked text. Second, it finds only what the pattern matches. A name, a street address or a phone number in a format that your pattern does not know passes straight through. Masking lowers the risk and does not remove it. By default it checks the user's messages (`apply_to_input=True`); the model's replies (`apply_to_output`) and the tool results (`apply_to_tool_results`) are off until you switch them on.

**Limits.** Lesson 5 stopped a runaway agent with the recursion limit, which ends the run with an exception. Two built-in middleware end it more gently.

- `ModelCallLimitMiddleware(run_limit=3, exit_behavior="end")` allows three model calls in one run. On the next call it ends the run with an AI message, `Model call limits exceeded: run limit (3/3)`. With `exit_behavior="error"` it raises `ModelCallLimitExceededError` instead. A **run** is one `invoke`; a **thread** is a whole conversation that a checkpointer saves (below), so `thread_limit` counts across several runs and needs a checkpointer.
- `ToolCallLimitMiddleware(run_limit=2)` lets two tool calls run. The third and every later call does not run: its result is an error message, `Tool call limit exceeded. Do not make additional tool calls.`, and the model decides what to do next. This is the default, `exit_behavior="continue"`. The other values are `"end"` (stop the run) and `"error"` (raise `ToolCallLimitExceededError`). `tool_name="place_order"` limits one tool only.

Use the model limit as the stop, and keep the recursion limit of lesson 5 as the last line of defence behind it.

**Summarising a long conversation.** Every model call sends the whole conversation, so a long one gets slow, costly and, at last, too long for the model. `SummarizationMiddleware(model=summary_model, trigger=("messages", 20), keep=("messages", 6))` waits until the conversation has 20 messages (it also accepts `("tokens", n)` and `("fraction", f)` triggers), asks `summary_model` to write a summary of the older messages, and replaces them with one message that starts `Here is a summary of the conversation to date:`. The newest 6 stay as they are, and a tool call is never separated from its result. Two things to know: the summary costs one extra model call, so it is common to use a small model for it, and the replaced messages are gone from the state. If you need the full record, keep a copy elsewhere, for example with an audit log.

**Human approval.** Some actions should never run without a person. `HumanInTheLoopMiddleware` pauses the agent after the model has asked for a tool and before the tool runs. You list the tools that need approval, and what the person may decide:

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware

HumanInTheLoopMiddleware(interrupt_on={"place_order": {"allowed_decisions": ["approve", "reject"]}})
```

`True` instead of the dictionary allows all four decisions: `approve` (run the tool as asked), `edit` (run it with other arguments), `reject` (do not run it) and `respond` (do not run it and answer on its behalf). A tool that has no entry runs without a question. The guide is [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop).

A pause is a LangGraph **interrupt**: the graph stops, saves where it stopped and returns. To save it the agent needs a **checkpointer**, an object that stores the state of a run after every step. `InMemorySaver` (from `langgraph.checkpoint.memory`) keeps it in memory, which is enough for this lesson and is lost when the program ends; lesson 9 covers checkpointers in depth, and why this one does not last. The checkpointer files each conversation under a **thread id** that you put in the config, so that one agent can serve many conversations. The whole flow has four steps:

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

agent = create_agent(model, tools, middleware=[approval], checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "customer-1"}}

result = agent.invoke({"messages": [...]}, config)       # 1. runs until the model asks for place_order
result["__interrupt__"][0].value["action_requests"]      # 2. what waits: [{'name': 'place_order', 'args': {...}, 'description': ...}]
agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)   # 3. the person decides, the run carries on
```

Details that decide whether your code works, each checked against the installed version:

- The paused call returns normally. It does not raise. The result is the usual dictionary, with one more key, `"__interrupt__"`, a list of interrupts. The same interrupts are in `agent.get_state(config).interrupts`, and `agent.get_state(config).next` is not empty while the run waits.
- You resume with `Command(resume=...)` and the same config. The value is `{"decisions": [...]}` with one decision for each action in `action_requests`, in the same order. A different number raises `ValueError`. A decision that the tool does not allow (`edit` for a tool that allows only `approve` and `reject`) raises `ValueError` too.
- A rejected call does not run. The model receives an error `ToolMessage`: `User rejected the tool call for place_order with reason: ...` if you give a `message`, or a text that says the tool was not executed and must not be retried unless the person asks, if you do not.
- Without a checkpointer, the first call pauses, but `Command(resume=...)` raises `RuntimeError: Cannot use Command(resume=...) without checkpointer`.
- Resuming a thread that has nothing paused does not raise. It starts the agent with no question at all, and the model is called with nothing but the system prompt. Check that something waits before you resume, as `decide` does in this lesson.
- After a resume the model may ask for another tool that needs approval, and the run pauses again. A loop that resumes until there is no interrupt handles that.

By default one pause covers all the gated calls of one model reply (`interrupt_mode="batched"`). The other mode, `"per_call"`, pauses once for each call. Lesson 10 uses interrupts directly in a graph that you build yourself.

**Approval is a guardrail, not a proof.** The person sees the tool name and the arguments that the model chose. They can check that these are sensible. They cannot see why the model chose them, and text from outside (a customer's message, a web page) may have steered it. Keep approval for actions that are hard to undo, show the person the arguments in plain words, and put a hard limit in code behind it, as the order cap of this lesson does.

**Testing middleware.** The fake model of lesson 1 works with middleware, because the middleware sits around the agent and the fake sits inside it. Two kinds of test are useful. A **unit test** calls a hook directly with a hand-made input, which needs no agent at all: `ToolCallRequest(tool_call={...}, tool=None, state={}, runtime=None)` is a valid request, and the middleware that `@wrap_tool_call` makes has the method `wrap_tool_call(request, handler)` that you call yourself. An **integration test** runs the whole agent with scripted replies and looks at the messages, the fake's `calls` and the side effects of the tools. The tests of this lesson do both.

**What to expect from small local models.** A small model is more likely to ask for the wrong tool, mistype an argument or skip a tool, so the limits and the approval fire more often with it than the lesson's scripts suggest. The guardrails do not depend on the model being clever, which is their point. Ollama is free and local; a paid provider charges for every model call, including the extra one that summarising makes, and the limits of this lesson are one way to cap that cost.

## Check questions

```question
id: what-middleware-is
prompt: What is middleware in create_agent?
options:
  - Code that you pass in middleware=[...] and that runs at hooks in the agent's loop, such as before a model call or around a tool call, where it can inspect, change, answer in place of, or stop what happens
  - A second model that reads the first model's answers and corrects them
  - A setting of the model, such as the temperature, that changes how it writes
answer: Code that you pass in middleware=[...] and that runs at hooks in the agent's loop, such as before a model call or around a tool call, where it can inspect, change, answer in place of, or stop what happens
explanation: >-
  Middleware is ordinary code, not a model and not a model setting. The agent runs it at fixed points: before_agent,
  before_model, wrap_model_call, after_model, wrap_tool_call and after_agent. Because it is plain Python it behaves
  the same whatever the model says, which is what makes it suitable for guardrails.
```

```question
id: order-of-middleware
prompt: You pass middleware=[A, B]. In which order do the two after_model hooks run, and which middleware is the outer layer of the two wrap_tool_call hooks?
answer: B's after_model hook runs first and A's second, because after hooks run in reverse order. A is the outer layer, so A's wrap_tool_call surrounds B's, which surrounds the tool.
explanation: >-
  The first middleware in the list is the outermost. Its before hooks run first and its after hooks run last, and
  its wrap hooks surround all the others. This is why a middleware that must see everything, such as one that masks
  personal data, goes first in the list, and why an audit log placed before a guard sees the guard's answer.
```

```question
id: limits-end-or-continue
prompt: A run with ModelCallLimitMiddleware(run_limit=3, exit_behavior="end") and ToolCallLimitMiddleware(run_limit=2) has a model that keeps asking for a tool. What happens to the third tool call, and what happens when the model is called a fourth time?
answer: The third tool call does not run. Its result is an error message, and the model carries on and may ask again. The model limit decides when the run ends. The fourth model call never happens, because the model limit ends the run with an AI message that says that the model call limit was exceeded.
explanation: >-
  The tool limit uses exit_behavior="continue" by default, so it blocks the call and tells the model, but it does not
  end the run. The model limit with exit_behavior="end" does end it, politely, with a message instead of an
  exception. Setting exit_behavior="error" on either would raise an exception instead.
```

```question
id: what-approval-needs
prompt: What must you give create_agent, besides HumanInTheLoopMiddleware, so that a run can pause for approval and be resumed, and what do you call invoke with to resume it?
answer: A checkpointer, such as InMemorySaver(), and a thread id in the config. You resume with agent.invoke(Command(resume=...), config), using the same config, where the resume value holds one decision for each waiting action.
explanation: >-
  The pause saves where the run stopped, and only a checkpointer can store that. Without one, the first invoke pauses
  but resuming raises RuntimeError. The thread id says which saved conversation to continue, and the decisions must
  match the waiting actions in number and order.
```

```question
id: masking-limits
prompt: A customer writes "I am Jo Smith, jo.smith@example.com" and the agent has PIIMiddleware("email", strategy="redact"). What does the model receive?
options:
  - I am Jo Smith, [REDACTED_EMAIL]
  - I am [REDACTED_NAME], [REDACTED_EMAIL]
  - The run stops with PIIDetectionError
answer: I am Jo Smith, [REDACTED_EMAIL]
explanation: >-
  The middleware replaces only what its detector finds, and the email detector finds email addresses. The name
  passes through, so masking lowers the risk but is not a guarantee. Only strategy="block" raises
  PIIDetectionError, and it does so without sending anything to the model.
```

## Hands-on

Open **Your code**. In `main.py`, the shop data (`STOCK`, `PRICES_PENCE`, `MAX_ORDER_QUANTITY`, `PHONE_PATTERN`), the three tools (`make_tools` builds `check_stock`, `price_for` and a new `place_order`, which adds an order to a list that you give it), `make_model`, `clean_question`, `Reply` (what the agent gives back: an `answer`, or a list of `pending` actions that wait for a decision) and `describe_requests` are written for you. Write eleven pieces, in this order. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

- `make_privacy_middleware()` returns two `PIIMiddleware`: one for emails and one for phone numbers with `PHONE_PATTERN`, both with the strategy `"redact"`.
- `make_limits(max_model_calls=6, max_tool_calls=4)` returns a `ModelCallLimitMiddleware` that ends the run, then a `ToolCallLimitMiddleware`.
- `make_summariser(model, trigger_messages=20, keep_messages=6)` returns a `SummarizationMiddleware`.
- `AuditLog` is a class with a `lines` list. Write its three hooks: `before_model`, `wrap_tool_call` and `after_agent`. Each adds one line and changes nothing else.
- `cap_order_size` is a function with the `@wrap_tool_call` decorator already on it. An order of more than `MAX_ORDER_QUANTITY` units is not run: it gets an error `ToolMessage`. Everything else goes through.
- `make_approval()` returns a `HumanInTheLoopMiddleware` for `place_order` that allows `approve` and `reject`.
- `make_support_agent(model, orders, ...)` builds the agent from `create_agent` with these middleware in the right order and an `InMemorySaver`. The summariser is not in the list by default: a caller passes it in `extra_middleware`.
- `reply_from(result)` turns what `invoke` returns into a `Reply`: the answer, or the waiting actions.
- `ask_agent(agent, question, thread_id)` asks one question in one conversation.
- `pending_approvals(agent, thread_id)` reads the waiting actions from the saved state.
- `decide(agent, thread_id, approve, reason=None)` approves or rejects what waits and lets the agent carry on. It gives one decision to every waiting action, which keeps the lesson short. A real application lets the person decide for each action separately.

The folder holds a file `pytest.ini`. It makes pytest print each failure in a short form, so the output of the unfinished starter stays short. Leave it as it is. The tests use the scripted fake model, so they pass without Ollama.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/06/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "Please order 3 of MUG-01. My email is jo.smith@example.com."
```

The program asks the agent, and when the model asks for `place_order` it prints the order and waits for you to type `y` or anything else. It then prints the answer, the orders that were placed and the audit log. Try these:

- Answer `n`, and read how the model reacts to the rejection.
- Ask for 50 mugs and answer `y`. The cap blocks the order after your approval, which is the reason for a hard limit behind a human check.
- Look for the email in the saved conversation. Run it with a question that contains an email address, for example `python main.py "I am Jo, jo@example.com. Please order 3 of MUG-01."` (the default question has none). Add `print(agent.get_state({"configurable": {"thread_id": "demo"}}).values["messages"][0].content)` at the end of `main()`. It shows `[REDACTED_EMAIL]`, because the masking changes the state itself. (The audit log does not show it: it records only counts, tool calls and tool results.)
- Ask a question that needs no order ("How many PEN-03 are in stock?") and see that no approval is asked.
- Change the order of the list in `make_support_agent`, for example put `cap_order_size` before the audit log, and see which tests fail.
- Set `max_model_calls=2` and ask a question that needs two tools.

A small model may skip the tool, ask for the wrong quantity or ask twice; the guardrails still hold. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

## Recap and next

You added guardrails to the agent of lesson 5 with middleware, the hooks that run before and after each model call and around each tool call. You saw the six hooks, how the order of the list sets which middleware is outermost, and how a wrap hook can change a request, retry or answer in place of the model or the tool. You used five built-in middleware: `PIIMiddleware` to mask an email address and a phone number, `ModelCallLimitMiddleware` and `ToolCallLimitMiddleware` to end a runaway run, `SummarizationMiddleware` to shorten a long conversation, and `HumanInTheLoopMiddleware` to pause for a person's decision. You wrote two of your own: an audit log as a class and an order cap as a decorated function. You paused an agent with an interrupt, saved it with a checkpointer under a thread id and resumed it with `Command(resume=...)`. All of it is tested with a fake model that scripts the replies. **Next:** lesson 7 covers retrieval and RAG, which gives the agent your own documents to answer from.

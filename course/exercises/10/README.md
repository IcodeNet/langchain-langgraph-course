# Human in the loop

## Concept

Some decisions should not be made by a program alone. A support bot that refunds £19.99 on its own is useful; one that refunds £249.00 on its own is a risk. **Human in the loop** means that a person takes part in the run: the graph stops at a point that you choose, shows the person what is about to happen, waits for as long as it takes, and carries on with what the person decides.

LangGraph does this with an **interrupt**: a call to the function `interrupt(...)`, made inside a node, that stops the run. The run does not crash and does not wait inside your program. It saves its state with the checkpointer of lesson 9 and returns to the code that started it, with the question for the person. When the person has decided, your code **resumes** the run: it calls the graph again with `Command(resume=answer)`. A `Command` is an object that tells LangGraph to do something other than start a new run; here, to carry on with an answer. The graph loads the saved state, the `interrupt(...)` call returns the answer, and the node finishes. An interrupt that has been raised and not answered yet is a **pending interrupt**, and the run is **paused** until it is answered.

Why it matters: a pause that survives (a saved checkpoint, not a program that sits and waits) can last a minute or a week, and one graph can serve many people at once, each with their own paused refund. Lesson 6 adds an approval to an agent's tool call with ready-made middleware, which is built on the same interrupt. This lesson uses the interrupt directly, in a graph that you build, so you choose where it pauses, what the person sees, which answers are allowed and what happens next.

This lesson builds a refund graph for the shop. A small refund is paid at once. A large one goes to a person, who can approve it, edit the amount or reject it.

```text
THE REFUND GRAPH

START ─► lookup ─► is the amount £50.00 or less? ── yes ──────────────► issue_refund ─► END
                              │                                              ▲
                              no                                             │ approve, or edit
                              ▼                                              │
                          summarise ─► approval ─────────────────────────────┤
                       (a model writes   (interrupt: the graph             reject
                        one sentence)     stops and waits)                   ▼
                                                                          decline ─► END

THE FOUR STEPS OF A PAUSE
1. start     graph.invoke(input, config)                 runs until `interrupt(...)`, saves, returns
2. look      output["__interrupt__"]                     the question; the person reads it
3. decide    (a person, a screen, an email, a day later)
4. resume    graph.invoke(Command(resume=answer), config)   `interrupt(...)` returns the answer; the run finishes
```

## Theory

**The words, in plain English.** Everything below is checked against the installed packages (langgraph 1.3.5, langgraph-checkpoint 4.4.1). The official guide is [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts); the [persistence guide](https://docs.langchain.com/oss/python/langgraph/persistence) covers the checkpointer.

- `interrupt(value)` (from `langgraph.types`) stops the run at that line. `value` is what you show the person: a string, or better a dictionary, such as the question and the facts the person needs. The first time it runs, it raises a special exception, `GraphInterrupt`, that LangGraph catches. You never see it, as long as you do not catch it yourself (see the traps below).
- `Command(resume=answer)` (from `langgraph.types`) is what you pass to `invoke` in place of an input. The answer is what `interrupt(...)` returns when the node runs again.
- An `Interrupt` object holds the `value` that you passed, an `id` (a text that names this interrupt; it is different in every run, so never write one into code) and an optional `response_schema` (below). A **schema** is a description of the shape that data must have, which a program can check: which keys, and what kind of value each one holds.
- A **thread** and its **thread id** are as in lesson 9: the config `{"configurable": {"thread_id": "..."}}` picks the conversation, here one refund. Two refunds are two threads, and each pauses and resumes on its own.

**How a pause looks from outside.** A run that reaches `interrupt` returns normally. It does not raise. The output is the usual state dictionary with one more key, `"__interrupt__"`, a list of `Interrupt` objects (a tuple when you use `stream`, as one more update). The same interrupts are saved in the checkpoint:

```python
output = graph.invoke({"order_id": "ord-1002", "reason": "The mug arrived broken."}, config)
output["__interrupt__"][0].value      # what the node passed to interrupt(...)
snapshot = graph.get_state(config)
snapshot.interrupts                   # the pending interrupts, (Interrupt(...),); () when nothing waits
snapshot.next                         # ('approval',): the node that runs again when the run resumes
snapshot.tasks[0].interrupts          # the same interrupts, filed under the task (one run of a node) that raised them
```

A pause is a checkpoint like any other. `get_state_history` for the paused refund lists steps -1, 0, 1 and 2, newest first. Lesson 9 explains the numbers: step -1 is the input saved before the graph has read it, step 0 is the input applied, and each node that finishes adds a step. Each checkpoint's `next` names the node that runs after it. So step 0 has `next == ("lookup",)`, step 1 (after `lookup`) has `("summarise",)`, and the newest one, step 2 (after `summarise`), has `next == ("approval",)`: the run waits there. `waiting_requests` of this lesson reads `snapshot.interrupts`. The state in the snapshot is what had been saved before the pause: here the order, the amount and the model's summary, and no `status` yet.

**The node runs again from the top.** This is the idea that decides whether your code is right. Python cannot stop in the middle of a function and carry on days later in another process. So when you resume, LangGraph runs the node that paused again from its first line. This time `interrupt(...)` does not stop: it returns the answer. A node that has already finished is not run again, because its result is in the checkpoint.

```python
def approval(state):
    print("before")                         # runs on the first call AND again on the resume
    answer = interrupt("Refund £89.50?")    # first call: stops. Second call: returns the answer
    print("after")                          # runs once
    return {"decision": answer}
```

Run this node and resume it, and the output is `before`, then (after the resume) `before` and `after`. Three rules follow, each seen by running them:

- **Put nothing with a side effect before `interrupt`.** A payment, an email, a database write or a counter that goes up would happen twice. This lesson pays in its own node, `issue_refund`, after the pause. The test appends to a list before an `interrupt` and finds two entries.
- **Put a model call in a node of its own, before the node that pauses.** A model call before `interrupt` in the same node is made again on the resume, and a paid provider charges for it twice. In this lesson `summarise` asks the model once; the resume runs only `approval`, and the scripted model records one call.
- **Keep the code before `interrupt` cheap and repeatable.** Building the question from the state is fine: it gives the same question every time.

**The answer.** The answer is whatever you put in `Command(resume=...)`. A string is enough for yes or no; a dictionary carries more, such as an action and an amount. Any value that is not `None` works, including `False`, `0` and an empty string. `Command(resume=None)` does not work: it raises `UnboundLocalError` (a Python error for a variable that has no value yet, which here is a fault inside LangGraph and not in your code), so use a value such as `False` or a dictionary.

**Checking the answer.** A person, or a screen that a person uses, can send a wrong answer. Two ways to deal with it behave very differently:

- Pass `response_schema=` to `interrupt`: `interrupt(request, response_schema=ReviewDecision)`. `ReviewDecision` is a pydantic model (a class that checks its data, as in lesson 3), and it is written for you. LangGraph checks the answer against it when you resume. A good answer reaches the node as a `ReviewDecision` object. A wrong one, such as `{"action": "maybe"}` or an `edit` with no amount, makes `invoke` raise a pydantic `ValidationError`, nothing is saved, and the run stays paused: the person can answer again. The interrupt also carries the schema as JSON Schema (a standard way to describe the shape of data) in `Interrupt.response_schema`, so that a screen can build a form from it.
- Raise your own error after `interrupt`. This is the trap: the bad answer is already saved, and every later resume replays it, so the new answer is ignored and the run fails the same way again. A rule that needs the state, such as "no more than the order total", cannot be a schema. This lesson handles it by asking again: `check_decision` finds the problem, and the node calls `interrupt` a second time with the problem added to the question.

**Approve, edit or reject.** `ReviewDecision` has an `action`: `approve` (refund the amount as asked), `edit` (refund `amount_pence` instead; `amount_pence` is a whole number of pence, so £45.00 is 4500; the schema is strict, so `True`, the text `"4500"` and the float `4500.0` are refused and not converted, and an `approve` or a `reject` never uses an amount that it carries) or `reject` (do not refund; `reason` is the text for the customer). The node returns the choice in `decision`, and the router `route_after_approval` sends `reject` to `decline` and the other two to `issue_refund`, which pays the amount that is in the state. Money is held as whole pence, and `pounds` turns it into text for people.

**More than one interrupt in a node.** A node may call `interrupt` several times. Each call is a separate question, and the answers are matched to the calls in the order that they happen. The node runs from the top each time, so on the second resume the first call returns its first answer at once, and the second call returns the second answer. After two answers the node has been started three times, and a node with two interrupts should follow the rules above for both. The refund graph uses this for asking again: an `edit` above the order total makes the node ask a second question, and a third if the next answer is wrong too. An answer can name the interrupt that it is for, with `Command(resume={interrupt_id: answer})`, where `interrupt_id` is the `id` of a pending `Interrupt`; the tests show it.

**Why a checkpointer and a thread id.** The pause saves the state, and the resume loads it, so both need the checkpointer of lesson 9 and a thread id to find the right saved run:

- A graph compiled **without a checkpointer** still pauses and returns the question, but nothing is saved. `Command(resume=...)` then raises `RuntimeError: Cannot use Command(resume=...) without checkpointer`.
- A graph with a checkpointer and a call **without a thread id** raises `ValueError: Checkpointer requires one or more of the following 'configurable' keys: thread_id, checkpoint_ns, checkpoint_id`.
- The **thread id picks the paused run.** Resume with the wrong id and you resume nothing (below).
- The in-memory saver of this lesson loses every pause when the program ends: a new saver has no waiting runs, and `waiting_requests` returns `[]`. A pause that lasts a day needs a database-backed saver, which lesson 9 describes and lesson 15 returns to.

**Traps, each seen by running it.**

- **A bare `except Exception` around `interrupt` swallows the pause.** `GraphInterrupt` is an ordinary exception, so `try: answer = interrupt(...) except Exception: ...` catches it, the run does not pause, and the node carries on with your fallback. Keep `interrupt` outside any `try`, or catch a narrower error type.
- **Resuming a thread with nothing waiting does not fail by itself.** `Command(resume=...)` on a thread that has no saved run starts the graph from the start with no input, and here `lookup_node` fails with a `KeyError` for `order_id`. `decide` checks `waiting_requests` first and refuses. A mistyped thread id is the usual cause.
- **A new input on a paused thread starts a new run.** `graph.invoke({...}, config)` on a thread that waits does not resume it: it begins a new run and the old question is gone from the state. `start_refund` refuses when the thread already waits.
- **The same pause is not shared between threads.** Two threads that both wait are two pending interrupts, and resuming one leaves the other waiting.
- **A static breakpoint is the older, simpler pause.** `graph.compile(checkpointer=..., interrupt_before=["approval"])` stops before a node runs. There is no question and no answer: `get_state(config).interrupts` is empty, `next` shows the node, and you resume with `graph.invoke(None, config)`. Use `interrupt()` when the person must see something and answer.
- **An interrupt is a guardrail, not a proof.** A guardrail (lesson 6) is a check that runs in your code and holds whatever the model says. The person sees what you show: the amount, the reason and a model's summary, and a model can summarise badly. Show the facts as well as the summary, and keep a hard rule in code behind the person, as `check_decision` does with the order total, so a slip of the finger cannot refund more than was paid.

**Testing a pause.** The tests need no model and no Ollama. They use the scripted fake model of lesson 1 for the summary (`model.calls` shows how often it was asked), the in-memory saver, a list that stands for the payment system (`ledger`), and small graphs of one node that show how `interrupt` behaves. An `interrupt` works only inside a running graph: called on its own it raises `RuntimeError: Called get_config outside of a runnable context`. So the tests run a node inside a graph that has one node, as `test_approval_node_pauses_with_a_question_for_the_person` does. They check that nothing is paid while a refund waits, that the model is asked once, that a wrong answer leaves the run waiting, and each trap above.

**What to expect from a small local model.** The model writes one sentence, the summary. The pause, the checks and the payment are plain Python and do not depend on the model. A small model may write a poor summary, so the question for the person also carries the amount and the customer's own words. Ollama is free and local; a paid provider charges for every model call, which is another reason for keeping the model call out of the node that pauses.

## Check questions

```question
id: node-runs-again
prompt: A node pays the customer, then calls interrupt to ask a person to confirm, and the person confirms. How many payments are made, and what is the fix?
options:
  - Two, because the resumed node runs again from its first line; pay in a node that comes after the interrupt
  - One, because LangGraph carries on from the line after interrupt
  - None, because a node that calls interrupt never finishes
answer: Two, because the resumed node runs again from its first line; pay in a node that comes after the interrupt
explanation: >-
  Python cannot stop in the middle of a function and carry on later, so a resume runs the node again from the top, and this time
  interrupt returns the answer. Anything before the interrupt runs twice: a payment, an email or a paid model call. Put the side
  effect after the interrupt, or in a later node, as the lesson's issue_refund does. Finished nodes are not run again.
```

```question
id: how-a-pause-looks
prompt: A node calls interrupt for the first time. What does graph.invoke do, and how do you see what the person has to answer?
options:
  - It returns normally, with the question in the output under "__interrupt__" and in get_state(config).interrupts
  - It raises GraphInterrupt, which you must catch to read the question
  - It waits inside invoke until the person has answered
answer: It returns normally, with the question in the output under "__interrupt__" and in get_state(config).interrupts
explanation: >-
  The run saves its state and returns, so the program is free to do other work, and the person may answer a week later in a
  different process. The pending interrupts are in the output as a list and in the checkpoint, where get_state(config).interrupts
  reads them and next names the node that runs again. LangGraph catches GraphInterrupt itself.
```

```question
id: checkpointer-and-thread
prompt: You compile a graph with no checkpointer, run it to an interrupt and then call invoke with Command(resume=...). What happens, and what does a graph that has a checkpointer need on every call?
answer: The first run pauses and returns the question, but nothing is saved, so the resume raises RuntimeError (Cannot use Command(resume=...) without checkpointer). With a checkpointer, every call needs a thread id in the config, or it raises ValueError.
explanation: >-
  The pause saves the state and the resume loads it, so both need a checkpointer, and the thread id says which saved run
  is meant. A graph that is paused for two customers has two threads, and each one resumes on its own.
```

```question
id: two-interrupts
prompt: A node calls interrupt twice, one question after the other. The person has answered the first question and the run resumes. What runs, and what does each interrupt call return?
answer: The node runs again from its first line. The first interrupt call returns the first answer at once, and the second call has no answer yet, so it stops the run with its own question.
explanation: >-
  Answers are matched to the interrupt calls in the order that they happen. The first call replays its saved answer, and
  the second is the pending interrupt. By the time both are answered, the node has been started three times, so its code
  before each interrupt must be safe to repeat.
```

```question
id: bad-answers
prompt: A person answers an edit with no amount. What happens with response_schema=ReviewDecision on the interrupt, and what happens if the node raises its own ValueError after the interrupt instead?
answer: With the schema, invoke raises a pydantic ValidationError, nothing is saved and the run stays paused, so the person can answer again. With your own error after the interrupt, the bad answer is already saved and every later resume replays it, so the run fails the same way each time.
explanation: >-
  The schema checks the answer before it is recorded, so a wrong answer is refused cleanly. An error raised after interrupt
  comes too late: the answer is part of the saved run and is replayed first. Check answers with a schema, or check them before you resume,
  as decide does by refusing a thread with nothing waiting and letting the schema refuse the rest.
```

## Hands-on

Open **Your code**. In `main.py`, the settings (`MODEL_NAME`, `ORDERS`, `AUTO_REFUND_LIMIT_PENCE`, `SUMMARY_PROMPT`), `make_model`, the state class `RefundState`, the schema `ReviewDecision`, the result class `RefundResult`, `thread_config` (from lesson 9) and `parse_answer` (which reads what a person types, and turns pounds into pence with exact decimal arithmetic: `edit 45.50` is 4550 pence, and `edit 1.005`, `edit inf` and `edit 1e5` are refused) are written for you. Write fifteen pieces, in this order. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

The helpers and the first nodes:

- `pounds(pence)` writes an amount of pence as pounds for people.
- `order_total(order_id)` looks up what an order cost.
- `lookup_node(state)` puts the order's total in the state as the amount to refund.
- `route_by_amount(state)` sends a small refund to `issue_refund` and a large one to `summarise`.
- `make_summarise_node(model)` makes the node in which the model writes the one-sentence summary.

The pause and what follows:

- `check_decision(decision, order_total_pence)` finds a problem that the schema cannot.
- `approval_node(state)` is the node that calls `interrupt`, and asks again when there is a problem.
- `route_after_approval(state)` sends a rejection to `decline` and the rest to `issue_refund`.
- `make_issue_refund_node(ledger)` makes the node that pays, once.
- `decline_node(state)` tells the customer that the refund was not made.
- `build_refund_graph(model, checkpointer, ledger)` builds the graph and compiles it with the checkpointer.

Running it and resuming it:

- `to_result(output)` reads the output of a run: waiting for a person, or finished.
- `waiting_requests(graph, thread_id)` reads the pending interrupts of a thread from its checkpoint.
- `start_refund(graph, thread_id, order_id, reason)` starts a refund and refuses a thread that already waits.
- `decide(graph, thread_id, decision)` resumes the run with the person's decision, and refuses a thread with nothing waiting.

The folder holds a file `pytest.ini`. It makes pytest print each failure in a short form, so the output of the unfinished starter stays short. Leave it as it is. The tests use the in-memory saver and the scripted fake model, so they pass without Ollama.

When you first run the tests on the starter, 58 of the 111 pass and 53 fail. That is expected, and nothing is broken. The tests that pass check the code that is written for you (such as `parse_answer` and `ReviewDecision`) and show how `interrupt` and `Command(resume=...)` behave on small graphs of their own, so they need none of your functions. The 53 that fail are the ones that your fifteen pieces make pass.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/10/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py ord-1002
```

The program starts a refund for the made-up order `ord-1002`, which cost £89.50. It prints the question, and you answer in the terminal: `approve`, `edit 45.50` or `reject Not eligible`. Then it prints the message for the customer and the payments made. Try these:

- Run it with `ord-1001` (£19.99). Nothing is asked, because the amount is under the limit.
- Answer `edit 200`. The node asks again with a problem, and nothing is paid until you answer sensibly.
- In `approval_node`, put `print("before")` above the `interrupt` call. Resume once and see it print twice.
- In `build_refund_graph`, remove `checkpointer=checkpointer` from `compile`. `start_refund` fails with `ValueError: No checkpointer set`, because it cannot look for a waiting thread. Call `graph.invoke(...)` yourself instead: the run pauses and returns its question, but `graph.invoke(Command(resume=...), config)` then raises `RuntimeError`.
- In `approval_node`, wrap the `interrupt` call in `try: ... except Exception:` and see the graph stop pausing.
- In `start_refund`, remove the check for a waiting thread, and start a second refund on a thread that waits. The first question is gone.
- Remove `response_schema=ReviewDecision` and resume with `{"action": "maybe"}`. See where the error comes from and whether the run can be answered again.

A small model may write a poor summary, but the amount and the customer's own words are in the question as well. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

## Recap and next

You paused a graph for a person. You called `interrupt(value, response_schema=...)` inside a node, so that the run stops, saves its state with the checkpointer and returns normally, with the question under `"__interrupt__"` in the output and in `get_state(config).interrupts`. You resumed it with `graph.invoke(Command(resume=answer), config)` on the same thread, and `interrupt` returned the answer, checked against a pydantic schema. You saw that the node that paused runs again from its first line, so a payment or a model call before the `interrupt` happens twice, and you kept the model in an earlier node and the payment in a later one. You let a person approve, edit or reject a refund, asked again when an edit was above the order total, and met a node with more than one interrupt, whose answers are matched in order. You saw why a checkpointer and a thread id are needed, and the traps: a bare `except Exception` that swallows the pause, a resume on a thread with nothing waiting, a new input on a paused thread, an error after the interrupt that keeps the bad answer, and the in-memory saver that forgets every pause when the program ends. All of it is tested with the scripted fake model. **Next:** lesson 11 covers multi-agent graphs: a supervisor that routes work to two specialist graphs.

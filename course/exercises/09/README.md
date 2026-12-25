# Persistence and memory

## Concept

The graphs of lesson 8 forget everything when a run ends. Call `invoke` twice and the second run starts from nothing, which is fine for a router and useless for a chat: a customer who says "my name is Sam" and then asks "what is my name?" expects the bot to know. This lesson gives a graph two kinds of memory.

**Short-term memory** is the memory of one conversation. LangGraph keeps it with a **checkpointer**, an object that saves the graph's state after every step. A saved copy of the state at one moment is a **checkpoint**. Checkpoints are filed under a **thread**, which is one conversation, named by a **thread id** that you choose (`"thread-a"`, or an id from your own system). Run the graph again with the same thread id and it carries on from the last checkpoint, with the whole conversation so far in its state. Run it with another thread id and it starts a new, empty conversation.

**Long-term memory** is what the bot knows across conversations: Sam's name, and that Sam prefers evening delivery, whichever chat Sam starts. LangGraph keeps it in a **store**, a small database that is separate from any thread. A store keeps **items**. Each item has a **key** (its name), a **value** (a dictionary of data) and a **namespace**: a tuple of text labels that works like the folders of a path, so `("customers", "cust-1001")` is the folder of one customer's facts. `cust-1001` is a made-up customer id.

Why it matters: a support bot that cannot resume a conversation makes people repeat themselves, and one that cannot remember a customer treats every visit as the first. The two memories answer different questions, so they live in different places. The next lessons build on both: lesson 10 pauses a graph for a person, which needs a checkpointer to hold the paused run, and lesson 16 combines memory with retrieval, tools and approval.

This lesson builds one graph for the shop. A `remember` node saves the facts that a customer states, and a `reply` node answers with the whole conversation and the facts that the shop knows.

```text
THE CHAT GRAPH

START ─► remember ─► reply ─► END
            │          ▲
        puts│          │reads
            ▼          │
   store, namespace ("customers", "cust-1001"):
     name: {"value": "Sam"}    delivery: {"value": "evening"}
   (every thread of this customer reads the same facts)

SHORT-TERM: the checkpointer files the state of each step under the thread
  thread-a:  checkpoint ─► checkpoint ─► checkpoint ─► ...   (the conversation grows)
  thread-b:  checkpoint ─► ...                                (a separate, empty start)
```

## Theory

**The words, in plain English.** Everything below is checked against the installed packages (langgraph 1.3.5, langgraph-checkpoint 4.4.1, langchain-core 1.9.6). The official guides are the [persistence guide](https://docs.langchain.com/oss/python/langgraph/persistence) and the [memory guide](https://docs.langchain.com/oss/python/langgraph/add-memory).

- A **checkpointer** saves checkpoints. `InMemorySaver` (from `langgraph.checkpoint.memory`) keeps them in your program's memory. `MemorySaver` is another name for the same class.
- A **checkpoint** holds the state, which nodes run next, and some details such as the step number. LangGraph runs in steps (lesson 8), and the checkpointer saves one checkpoint for each step, so a thread has a long list of them.
- A **thread** is one conversation. Its **thread id** is a string that you put in the config, which is the second argument of `invoke`: `{"configurable": {"thread_id": "thread-a"}}`. The `configurable` dictionary is where LangGraph looks for settings that belong to one run and not to the graph.
- A **store** keeps long-term memory. `InMemoryStore` (from `langgraph.store.memory`) keeps items in your program's memory. You give a graph both with `graph.compile(checkpointer=..., store=...)`. Each is optional, and they do not know about each other.

**What the in-memory versions cannot do.** `InMemorySaver` and `InMemoryStore` lose everything when the program ends. Their own documentation says so: the saver is for "debugging or testing", and the store's data "is lost when the process exits". A real service uses a database-backed saver and store. Postgres, a widely used database, has both in one package, `langgraph-checkpoint-postgres`: `PostgresSaver` and `PostgresStore`. This course does not install it and does not add packages, so this lesson uses the two in-memory classes. The graph, the config and the functions are the same with a database-backed saver, but the move is more than a different object passed to `compile`: you need a running Postgres server, a connection to it (`PostgresSaver.from_conn_string(...)`), and a one-time call to the saver's `setup()` method, which creates its tables (the package's own documentation says `setup()` must be called the first time). Lesson 15 covers running a graph as a service.

**Messages as state.** A chat's state is a list of messages (lesson 2). The state of this lesson has a `messages` key declared as `Annotated[list[AnyMessage], add_messages]`. `add_messages`, from `langgraph.graph.message`, is a **reducer** (lesson 8) that is made for chat: an update is added to the end of the list. It also gives every message an id if it has none, and a message that arrives with an id that is already in the list replaces that message and is not added again. So a node answers by returning `{"messages": [reply]}`, and the reply goes on the end of the conversation. `customer_id` has no reducer, so a new value replaces the old one.

**Resuming a conversation.** Compile with a checkpointer and give every run a thread id:

```python
from langgraph.checkpoint.memory import InMemorySaver

app = graph.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "thread-a"}}

app.invoke({"messages": [HumanMessage("Hi, my name is Sam")], "customer_id": "cust-1001"}, config)
app.invoke({"messages": [HumanMessage("What is my name?")]}, config)   # sees the first exchange
```

The second call sends only the new message. Before the first node runs, LangGraph loads the thread's last checkpoint and applies the input to it with the reducers, so `messages` holds the whole conversation and `customer_id` is still there. The model node receives the full list, and that is the whole of short-term memory: the model "remembers" because it is sent the earlier messages again, as lesson 2 explained. The `chat` function of this lesson does exactly this.

Details that decide whether your code works, each seen by running the lesson's graph:

- **Send only the new message.** The checkpointer already holds the history. If you send the history again as well, built fresh (new messages with no id yet, as when you rebuild them from your own records), the reducer gives each one a new id and adds it a second time: the conversation holds "Hello", "one", "Hello", "one", "More", "two". Sending back the very message objects that `invoke` returned does not duplicate them, because they carry the ids that the thread already holds, and `add_messages` replaces a message that has the same id. Do not rely on that: the saved history is the checkpointer's job. The `chat` function sends one message.
- **Forgetting the thread id is an error, once there is a checkpointer.** `invoke` without a thread id raises `ValueError: Checkpointer requires one or more of the following 'configurable' keys: thread_id, checkpoint_ns, checkpoint_id`. LangGraph does not invent an id, because two callers would share one conversation without knowing it. For the same reason `thread_config` refuses a blank id, which LangGraph itself accepts.
- **No checkpointer, no memory, and no warning.** A graph compiled without one ignores the thread id: every run starts afresh, and `get_state` raises `ValueError: No checkpointer set`. A chat that "forgets" is often a graph that was compiled without a checkpointer.
- **A thread that does not exist is not an error.** `get_state` for an unknown id returns a snapshot with empty `values`, so a mistyped thread id looks like a new, empty conversation. `conversation` returns `[]` for it.
- **A new saver knows no threads.** Thread ids belong to a checkpointer. Two graphs that share one `InMemorySaver` share their threads, and a graph with a new saver starts every thread again. That is also what a restart does to the in-memory saver.
- **A run that fails keeps what it saved.** Each step is saved as it completes. If the model fails in `reply`, the thread already holds the customer's message, and `get_state(config).next` is `("reply",)`. The next message is added after it, so the conversation holds two human messages in a row, and the model sees both. Check what you can before the run (`chat` checks the customer id first), and design for retries.
- **Every turn sends the whole thread to the model.** A long conversation costs more tokens each turn and in the end does not fit the model's context window (the most text it can read at once). This lesson keeps the whole thread. Trimming it is a later decision.

**Reading checkpoints.** The compiled graph can show what it saved:

```python
snapshot = app.get_state(config)             # the latest checkpoint of the thread
snapshot.values                              # the state: {"messages": [...], "customer_id": "cust-1001"}
snapshot.next                                # the nodes that run next; () when the run is over
snapshot.metadata["step"]                    # the step that made this checkpoint
snapshot.config                              # a config that points at this exact checkpoint
for snapshot in app.get_state_history(config):   # every checkpoint of the thread, newest first
    ...
```

`get_state_history` takes a `limit` to stop early. `app.get_state(snapshot.config)` reads an older checkpoint by the config that it carries. A checkpoint is a whole copy of the state, not a difference, so reading an old one is cheap to understand. The checkpoints of one turn of this lesson's graph, from `checkpoint_log`:

| `step` | `next` | messages | what it is |
|---|---|---|---|
| -1 | `("__start__",)` | 0 | the input, saved before the graph has read it |
| 0 | `("remember",)` | 1 | the input applied: the customer's message is in the state, and `remember` runs next |
| 1 | `("reply",)` | 1 | `remember` has run; `reply` runs next |
| 2 | `()` | 2 | `reply` has run: the answer is in the state and nothing is left to run |

A run of this graph makes four checkpoints, which is the number of nodes plus two. A second turn on the same thread carries on counting (steps 3 to 6). Step -1 is the first run's input only. Every checkpoint carries `created_at`, a timestamp, and `parent_config`, which points at the checkpoint before it.

**Long-term memory with a store.** A store has four calls that this lesson uses. All of them take a namespace first:

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
store.put(("customers", "cust-1001"), "name", {"value": "Sam"})   # save: namespace, key, a dictionary
item = store.get(("customers", "cust-1001"), "name")              # one item, or None
item.value                                                        # {'value': 'Sam'}
store.search(("customers", "cust-1001"), limit=50)                # a list of items under a namespace
store.delete(("customers", "cust-1001"), "name")                  # remove one
```

`put` with a key that exists replaces the item. The guide is the [memory guide](https://docs.langchain.com/oss/python/langgraph/add-memory). The traps, each seen by running them:

- **A value must be a dictionary.** `store.put(ns, "k", "text")` raises `ValueError: dictionary update sequence element #0 has length 1; 2 is required`, which does not say what is wrong. This lesson keeps each fact's text under `"value"`: `{"value": "Sam"}`.
- **A namespace label cannot be empty or contain a full stop.** `("customers", "a.b")` raises `InvalidNamespaceError`. An email address is a full-stop id, so it does not work as a customer id. `facts_namespace` checks first and says so.
- **`search` returns only 10 items unless you ask for more, and does not say it left some out.** With 15 items in a namespace, `search(ns)` returned 10 and `search(ns, limit=100)` returned 15. `saved_facts` passes `limit=MAX_FACTS` (50, a number far above what one customer has here).
- **`search` takes a namespace prefix.** `search(("customers", "cust-1001"))` returns the items in that namespace and in any namespace below it, such as `("customers", "cust-1001", "archive")`, but not `("customers", "cust-10010")`, because labels are compared whole. `search(("customers",))` returns every customer's items, so use the full namespace of the customer and never the first label alone.
- **`query` does nothing without an index.** A store made as `InMemoryStore()` has no embeddings, so `search(ns, query="boots")` returns the same items as `search(ns)`. Searching by meaning needs an `index` with an embeddings model, and this lesson looks facts up by key.
- **What you read is the stored object.** In the in-memory store, changing `item.value["value"]` changes what the store holds, with no `put`. Treat an item as read-only and save a new dictionary with `put`. A database-backed store would not behave that way, which is one more reason to write as if it did not.

**Reading and writing the store in a node.** A node that has a keyword-only parameter named `store` is given the store that the graph was compiled with: `def remember_node(state, *, store)`. A node can also take `runtime: Runtime` (from `langgraph.runtime`) and read `runtime.store`. Both work in this version. Two traps: a parameter with another name, such as `db`, is not given the store. If it is required and keyword-only (`def node(state, *, db)`), the run raises `TypeError: ... missing 1 required keyword-only argument`; if it has a default (`def node(state, *, db=None)`), nothing fails and the node silently gets `None`, so a typo in the name can go unnoticed. And a graph compiled without a store gives the node `None`, so `store.put` raises `AttributeError: 'NoneType' object has no attribute 'put'`. A node that needs the model as well as the store, like `reply`, is made by a function, as in lesson 8: `make_reply_node(model)` returns `reply_node(state, *, store)`.

**Two memories, two places.** What is in the store is not in the checkpoints, and the other way round. The bot below reads the facts from the store on every turn, so clearing a customer's facts (`forget_customer`) changes the next answer, even though the earlier message "my name is Sam" is still in the thread. A fact stated in thread A is in thread B because both threads read the same namespace, not because the threads share anything. Facts about a real person are personal data, so a real bot stores only what it needs, tells the customer, and can delete it on request, which is what `forget_customer` is for. The data in this lesson is invented.

**Where the facts come from.** `extract_facts` finds facts with three regular expressions (patterns for matching text): a name, a delivery time and a shoe size. A real bot might ask a model to pull facts out of a message, which copes with more wording and gets some wrong. Plain rules never surprise you and are easy to test, so this lesson uses them, and the graph around them would not change.

**Testing memory.** The tests use the in-memory saver and store and the scripted fake model of lesson 1, so they need no Ollama. The fake records every call (`model.calls`), which lets a test check what the model was sent: the system message with the facts, then the whole thread. A test for "resumes a conversation" sends two messages on one thread and checks that the second call holds the first exchange. A test for "separate threads" checks that it does not. They also check the checkpoints and the traps above.

**What to expect from a small local model.** The memory code is plain Python and does not depend on the model. Whether the model uses the facts line in its system prompt does depend on it: a small model may ignore it, or answer "I don't know your name" with the name in front of it. The tests check what the model is sent, never what it says. Ollama is free and local, so every turn costs nothing but time; a paid provider charges for every token that it reads, and the whole thread is read again each turn.

## Check questions

```question
id: two-memories
prompt: A customer says "my name is Sam" in one chat and opens a new chat the next day. Which object holds the conversation of the first chat, and which one lets the bot know Sam's name in the second?
answer: The checkpointer holds the first chat, filed under its thread id. The store holds the name, filed under a namespace, and every thread can read it. The new chat is a new thread, so the checkpointer has nothing for it.
explanation: >-
  Short-term memory is the state of one thread, saved by the checkpointer after every step. Long-term memory is data
  that outlives a thread, so it lives in a store that every thread can reach. The two are compiled into the graph
  separately and know nothing about each other.
```

```question
id: thread-id
prompt: You compile a graph with a checkpointer and call invoke without a thread id in the config. What happens, and what does the thread id do when everything is right?
options:
  - It raises ValueError, because LangGraph needs a thread id to file the checkpoints; with one, the same id carries on the same conversation and a different id starts a new one
  - It starts a new conversation with a random id, and the thread id only makes the conversation easier to find later
  - It runs without saving anything, and the thread id turns saving on
answer: It raises ValueError, because LangGraph needs a thread id to file the checkpoints; with one, the same id carries on the same conversation and a different id starts a new one
explanation: >-
  A checkpointer files every checkpoint under a thread id, so a run without one cannot be saved, and LangGraph refuses
  it instead of guessing an id that two callers might share. The reverse mistake is quieter: a graph with no checkpointer
  ignores the thread id and forgets every turn without an error.
```

```question
id: send-only-the-new-message
prompt: On the second turn of a conversation, your code sends the whole list of earlier messages as well as the new one. What does the conversation hold afterwards, and why?
answer: The earlier messages appear twice when you rebuild them as new messages with no id, because the add_messages reducer gives each a new id and adds it to the end instead of recognising it. (Messages that keep the ids they were saved with are replaced, not duplicated, but rely on the checkpointer for the history.) Send only the new message.
explanation: >-
  add_messages adds an update to the list and replaces a message only when the id is already there. A fresh
  HumanMessage has no id yet, so it counts as new. The history is the checkpointer's job, and the caller's job is the one new message.
```

```question
id: checkpoints-per-turn
prompt: One turn of the lesson's chat graph, with its nodes remember and reply, makes four checkpoints. What are they?
options:
  - The input saved before the graph reads it (step -1), the input applied (step 0), the state after remember (step 1) and the state after reply (step 2)
  - One for each message in the conversation
  - One for each node, so two, plus one for the whole thread
answer: The input saved before the graph reads it (step -1), the input applied (step 0), the state after remember (step 1) and the state after reply (step 2)
explanation: >-
  A checkpoint is saved for the input and then for each step, and each one holds the whole state and the nodes that run next
  (the last one has none left). A run of this graph makes the number of nodes plus two. A later turn on the same thread keeps
  counting, so its checkpoints are steps 3 to 6.
```

```question
id: namespace-and-limit
prompt: Why does saved_facts search the namespace ("customers", customer_id) with a limit, and not search ("customers",)?
answer: Searching ("customers",) returns every customer's items, so one customer would see another's facts. Searching the full namespace returns only that customer's items (and anything below it, but not a customer whose id merely starts the same way). The limit matters because search returns only 10 items by default and does not say when it leaves some out.
explanation: >-
  A search takes a namespace prefix and returns everything under it, which is why the namespace is the way to keep customers
  apart. Labels are compared whole, so "cust-100" does not match "cust-1001". Without a limit, an eleventh fact would
  silently go missing.
```

## Hands-on

Open **Your code**. In `main.py`, the settings (`MODEL_NAME`, `SYSTEM_PROMPT`, `FACTS_ROOT`, `MAX_FACTS`, `FACT_PATTERNS`), `make_model` and the state class `ChatState` are written for you. Write thirteen pieces, in this order. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

The facts and the store:

- `thread_config(thread_id)` makes the config that picks a conversation, and refuses a blank id.
- `facts_namespace(customer_id)` makes the namespace of one customer's facts, and refuses a blank id or one with a full stop.
- `extract_facts(text)` finds a name, a delivery time or a shoe size in a message.
- `saved_facts(store, customer_id)` reads all of a customer's facts with `search`.
- `saved_fact(store, customer_id, key)` reads one fact with `get`.
- `forget_customer(store, customer_id)` deletes a customer's facts and counts them.
- `system_prompt_for(facts)` puts what the shop knows about a customer into the system prompt.

The graph:

- `remember_node(state, *, store)` is a node that puts the facts of the latest message in the store.
- `make_reply_node(model)` makes the node that answers with the whole thread and the facts.
- `build_chat_graph(model, checkpointer, store)` builds the graph and compiles it with both memories.

Running it and reading it back:

- `chat(graph, thread_id, customer_id, text)` sends one message in one conversation.
- `conversation(graph, thread_id)` reads a thread back from the checkpointer.
- `checkpoint_log(graph, thread_id)` lists a thread's checkpoints, oldest first.

The folder holds a file `pytest.ini`. It makes pytest print each failure in a short form, so the output of the unfinished starter stays short. Leave it as it is. The tests use the in-memory saver and store and the scripted fake model, so they pass without Ollama.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/09/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py
```

The program has a short chat on `thread-a`, asks a question that depends on it, then talks on `thread-b` as the same customer. It prints each thread as the checkpointer holds it, the checkpoints of `thread-a` and the facts in the store. Try these:

- Read the checkpoints of `thread-a` and compare them with the table in the lesson.
- In `build_chat_graph`, remove `checkpointer=checkpointer` from `compile`. Nothing fails, and the bot forgets each turn, in both threads.
- Remove `store=store` instead. The graph fails with `AttributeError`, because the node is given `None`.
- In `main`, give every line of `script` the same thread id. The two chats are now one conversation.
- Build the graph a second time with a new `InMemorySaver()` and read `thread-a` from it: it is empty. That is what a restart does to an in-memory saver.
- Remove `limit=MAX_FACTS` from `saved_facts`, and put twelve facts in the store. Only ten come back.
- Call `forget_customer(store, "cust-1001")` between two chats and watch the system prompt lose its facts while the thread keeps its messages.

A small model may ignore the facts line, or the earlier messages, so its answers can be wrong even when the memory is right. Print what the model is sent to tell the two apart. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

## Recap and next

You gave a graph two memories. You compiled it with an `InMemorySaver` and gave every run a `thread_id` in `config["configurable"]`, so that the same id resumed a conversation, a different id started a new one, and you sent only the new message because the checkpointer holds the history. You kept the conversation in a `messages` key with the `add_messages` reducer. You read the saved state with `get_state` and listed the checkpoints, one for each step, with `get_state_history`. You kept facts across conversations in an `InMemoryStore`, with `put`, `get`, `search` and `delete` under a namespace for each customer, passed it through `compile(store=...)` and read it in nodes through the `store` parameter. You met the traps: no thread id, no checkpointer, no store, a run that fails half way, a store `search` that returns ten items, and a namespace that is too wide. The in-memory saver and store lose everything when the program ends, and a database-backed pair works the same way once you have set it up. All of it is tested with the scripted fake model. **Next:** lesson 10 covers human in the loop: an interrupt pauses the graph for a person, the checkpointer holds the paused run, and the graph resumes when the person decides.

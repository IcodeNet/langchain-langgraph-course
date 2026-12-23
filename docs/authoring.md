# Authoring a course

A short guide to building a course from this template. The engine's own reference is `docs/course-authoring.md` in the [Icode Workshop repository](https://github.com/IcodeNet/Icode-workshop), with check questions in `docs/check-questions.md` and actions, indicators and sidecars in `docs/course-operations.md`.

All commands run in `course/`.

## How the course is laid out

```text
course/
  course.json              title, repository, tracks, modules and step order
  exercises/NN/
    lab.json               title, description, runtime (python), entry (main.py)
    README.md              the lesson
    problem/               failing starter (main.py) and its tests (test_main.py)
    solution/              passing main.py and the same tests
  outline/NN-slug/         each lesson's title, learning goal and status: a link to the lesson, or "To be written"
  icode/                   runner scripts, the Python environment script and the engine pin (engine.json)
pyproject.toml             exact versions of the direct Python dependencies
requirements.lock          every Python package, pinned
src/course_support/        the fake chat model that lesson tests import
tests/                     the repository's own tests
```

Learners see step numbers within each module (`0.1`, `1.1`): the number at the start of the module title, a dot, and the step's position in the module. Folder IDs are internal two-digit IDs, unique across the course.

## Add a module

1. Reserve a block of step IDs for it, with room to grow (for example `10`–`19` for Module 2).
2. Add the module to `modules` in `course/course.json`. Its title starts with its number: `"Module 2 · Evaluation"`.
3. Add its steps (below), ending with one recap.

## Add a step

1. Create `course/exercises/NN/` with:
   - `lab.json`: `schemaVersion` 1, `title`, `description`, `"runtime": "python"`, `"entry": "main.py"`, and an optional one-line `task`. The Python runtime runs `python3 -m pytest -q` in the step's folder.
   - `README.md`: `# <title>`, then `## Concept`, `## Theory`, `## Check questions` (3–5 `question` blocks), `## Hands-on` and `## Recap and next`.
   - `problem/main.py`: every function to write raises `NotImplementedError("Not implemented: <name>")`.
   - `problem/test_main.py`: pytest tests that are the specification. They import the fake chat model with `from course_support.fakes import scripted` and never call a real model.
   - `problem/pytest.ini` and `solution/pytest.ini`: `addopts = --tb=short`, so that the output of the unfinished starter stays short. New lessons use this per-folder `pytest.ini` approach. Lesson 5 hides starter tracebacks with `__tracebackhide__` lines instead, and stays as it is.
   - `solution/`: the same files, with a passing `main.py`. The tests are identical to `problem/`.
2. Set the lesson's stub in `course/outline/` to "Written" with a link to the lesson, list the step in its module in `course/course.json`, in ascending ID order, before the module's recap, and update the README's lesson table.
3. Check questions are fenced `question` blocks of YAML (`prompt`, optional `options`, `answer`, `explanation`, optional `id`). Quote a value that contains `: `, or rephrase it. Prefer the option text as the `answer`, and give each question a stable `id`.

## Add a recap

Each module ends with exactly one recap step:

- `lab.json` has `"isRecap": true`, `"entry": "notes.md"`, a `task`, and no `testScript`.
- `problem/` and `solution/` each hold only `notes.md`, with the same content.
- `README.md` is titled `# Recap: what we learned` and has `## What each step solved` (the problem, our approach, and what changes in production, per step), `## Check questions` and `## Further reading`, and no `## Hands-on`.

## Mark a paid step

A step that can cost money declares `cost` in `lab.json`, and the workshop shows a notice in its header before anything is created:

```json
"cost": { "kind": "paid-optional", "note": "The live tests use cloud resources that cost money. The offline tests are free.", "link": "Cloud set-up and shutdown" }
```

`kind` is `paid` (the step itself uses paid resources) or `paid-optional` (only its live tests do). The lesson states what is created, how it is charged, how to shut it down and how to verify nothing remains. Set-up and shutdown scripts run as course actions in `course.json`, with a typed confirmation for anything destructive, and an indicator banner shows while resources exist (see the engine's `docs/course-operations.md`). A free course has none of these.

A free **course** is public, with the licence of this repository: free to use, not to copy. A paid **course** (one sold rather than free) is a separate matter: its repository is private and its `LICENSE` is replaced before anything is published.

## Real models

Every lesson defaults to `llama3.2` through Ollama, and its tests pin that default with fake models. A lesson whose evaluation needs more than a small model can manage (lessons 13 and 16) also reads the environment variable `COURSE_CHAT_MODEL`, so a learner can try a stronger free local model without editing the code; a test pins the default when the variable is not set and checks the override when it is. Its lesson says what to expect from `llama3.2` and shows the command for another model.

A tool's arguments reach an Ollama model through the Ollama Python client, which keeps only a property's `type`, `items`, `description` and `enum`. An optional field (`int | None`) is described by pydantic with `anyOf` and so reaches the model with no type at all. Give such a field a plain type for the model with `WithJsonSchema`, keep its checks in the pydantic model, and test the schema with `convert_to_openai_tool`, as lesson 16's `RefundArgs` does.

From `course/`, `bash ../scripts/live-run.sh` runs every solution against Ollama and writes a report to `docs/live-runs/` (see the README), and `bash ../scripts/live-run.sh <model>` runs lessons 13 and 16 with that model. `LIVE_RUN_TIMEOUT_SECONDS` raises the 600-second limit for each run, which a larger model can need. The report names only the course's models, and gives each run the model it used, read from the lesson's `MODEL_NAME` and `EMBEDDING_MODEL_NAME` (and from `COURSE_CHAT_MODEL` for a lesson whose code reads that variable), so a new lesson needs no change to the script to be reported correctly. Before a report is committed, check it for personal paths and names and replace them (a path becomes `<course>`).

## Microsoft Learn boxes (optional)

A step may list up to three Microsoft Learn pages in `learn` in its `lab.json`. `npm run learn:write` renders them as a "Learn alongside" box before the check questions, and `npm run test:tools` checks every list and box.

The box accepts Microsoft material only: pages on `learn.microsoft.com` and repositories in Microsoft's GitHub organisations (`HOSTS` in `course/icode/learn.mjs`). Link any other reading from the lesson text or the recap's Further reading. `RETIRED` in the same file lists retired Learn pages that still answer with status 200; keep it.

## Validate and test

```sh
npm run validate        # structure, manifests and check questions
npm test                # starters fail on Not implemented, solutions pass, learner journey
npm run test:tools      # runner script unit tests
npm run doctor:python   # Python, the pinned packages, and whether Ollama answers
python -m pytest        # at the repository root, with course/.venv active: the fake chat model's own tests
node --test ../scripts/check-links.test.mjs
node ../scripts/check-links.mjs --files exercises/NN/README.md   # links in one lesson
```

## Publish checklist

- [ ] The README, `LICENSE` and `AGENTS.md` describe this course, and the Codespaces badge points at this repository.
- [ ] Every lesson in the README's table is written, and every stub in `course/outline/` says "Written" and links to its lesson.
- [ ] CI is green on `main`: `verify`, `course` and link health, with fake models only.
- [ ] Every paid step declares `cost` and documents shutdown and verification.
- [ ] No secrets, personal data or real customer data; examples use synthetic data.
- [ ] Lessons are in the present tense.
- [ ] The learner review in [`learner-review-rubric.md`](learner-review-rubric.md) passes, with findings fixed or recorded.
- [ ] The repository's visibility and `LICENSE` match how the course is offered (free or paid).

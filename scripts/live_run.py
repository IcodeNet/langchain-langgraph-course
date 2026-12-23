"""Run every lesson's solution once against a real local model, and write a report.

The tests use fake models, so they cannot show whether a real model follows the lessons' prompts. This script runs
each lesson's solution `main.py` the way a learner would, with Ollama and the models the lessons name
(`llama3.2` and `nomic-embed-text`). It also runs the capstone's own evaluation (`main.py eval`). It writes what
happened to `docs/live-runs/live-run-<date>.md`.

Run it with the course's own Python, after `npm run setup` in `course/`:

    bash scripts/live-run.sh

Lessons 13 and 16 read the environment variable `COURSE_CHAT_MODEL`: set it to the name of another Ollama model, such as
`qwen3.5`, and those two lessons use it in place of `llama3.2`. `bash scripts/live-run.sh qwen3.5` sets it and downloads
the model first. The report says which model each lesson ran with: it reads `MODEL_NAME` (and `EMBEDDING_MODEL_NAME`, where
there is one) from each lesson's own `solution/main.py`, where each must be a plain string such as `MODEL_NAME = "llama3.2"`
(any other form stops the run before it starts, with a message that names the lesson), and uses `COURSE_CHAT_MODEL` in place of `MODEL_NAME` only for the
lessons whose code reads that variable.

The report names only the models that the course uses. Ollama lists every model on the computer, and a name there can be
private (a model made for an employer, for example), so the report gives the number of the other models and not their names.

A lesson that waits for a person's answer gets a fixed one (see ANSWERS), so the run needs nobody at the keyboard.
Each run has a time limit (TIMEOUT_SECONDS: 600 seconds, or LIVE_RUN_TIMEOUT_SECONDS when that is set).
A small local model answers slowly on a laptop, and it may answer
differently from one run to the next, so read a failure as "look at this lesson", not as proof of a bug.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXERCISES = ROOT / "course" / "exercises"
OUT_DIR = ROOT / "docs" / "live-runs"
DEFAULT_TIMEOUT_SECONDS = 600
TIMEOUT_VARIABLE = "LIVE_RUN_TIMEOUT_SECONDS"
TIMEOUT_MESSAGE = f"{TIMEOUT_VARIABLE} must be a whole number of seconds above 0, such as 1800."


def timeout_seconds(environ: dict[str, str]) -> int | None:
    """The seconds each run may take: 600 when LIVE_RUN_TIMEOUT_SECONDS is unset or blank, its value when that is a whole
    number above 0, and None for anything else (such as `abc`, `1.5`, `0` or `-5`), which main() refuses before any run."""
    raw = environ.get(TIMEOUT_VARIABLE, "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    if not raw.isdigit() or int(raw) < 1:
        return None
    return int(raw)


# Seconds each run may take. A larger model can need longer: set LIVE_RUN_TIMEOUT_SECONDS (for example 1800) to raise it.
TIMEOUT_SECONDS = timeout_seconds(dict(os.environ)) or DEFAULT_TIMEOUT_SECONDS
OUTPUT_LIMIT = 4000  # characters of output kept per run in the report

# The models that the lessons use. A name without a tag, such as `llama3.2`, means the tag `latest`, as it does in Ollama.
COURSE_MODELS = ("llama3.2", "nomic-embed-text")

# The environment variable that lessons 13 and 16 read for another chat model. Which lessons read it comes from their code
# (see lesson_models), so the report stays right when a lesson starts or stops reading it.
CHAT_MODEL_VARIABLE = "COURSE_CHAT_MODEL"

# The fixed answers given to lessons that ask a person a question.
ANSWERS = {
    "06": "y\n",  # "Approve? [y/N]"
    "10": "approve\n",  # "approve, edit AMOUNT or reject REASON"
    "16": "approve\napprove\napprove\n",  # the capstone: the same question, for each refund waiting
}

# Extra runs: (lesson, arguments, what the run shows).
EXTRA_RUNS = [
    ("16", ["Please refund order ord-1004."], "the capstone asks a person to approve a refund over £50"),
    ("16", ["eval"], "the capstone's own evaluation of its cases"),
]


def ollama_models() -> list[str] | None:
    """The models Ollama has downloaded, or None when Ollama does not answer at all."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
            return [m["name"] for m in json.load(response).get("models", [])]
    except OSError:
        return None


def chat_model_override() -> str | None:
    """The model named in `COURSE_CHAT_MODEL`, or None when it is not set or is blank."""
    return os.environ.get(CHAT_MODEL_VARIABLE, "").strip() or None


def same_model(listed: str, wanted: str) -> bool:
    """Whether a model that Ollama lists is the model wanted: `llama3.2:latest` is `llama3.2`, and `llama3.2:1b` is only `llama3.2:1b`.

    A tag is the part after a colon in the last segment of the name (after the last `/`), so the colon of a registry's port, as in
    `localhost:5000/foo`, is not a tag: that name means `localhost:5000/foo:latest`.
    """

    def tagged(name: str) -> str:
        return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"

    return tagged(listed) == tagged(wanted)


def models_line(models: list[str], wanted: list[str]) -> str:
    """The models for the report: those of `models` that are in `wanted`, by name, and how many others there are, without their names."""
    shown = [model for model in models if any(same_model(model, name) for name in wanted)]
    others = len(models) - len(shown)
    line = ", ".join(shown) or "none of the models that the course uses"
    if others:
        line += f" (and {others} other {'model' if others == 1 else 'models'}, not named here)"
    return line


def lesson_title(lesson: str, exercises: Path = EXERCISES) -> str:
    """The lesson's title: the first heading of its README, or "Lesson NN" when there is none."""
    readme = exercises / lesson / "README.md"
    if readme.exists():
        for line in readme.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return f"Lesson {lesson}"


class ModelNameError(ValueError):
    """A lesson sets `MODEL_NAME` or `EMBEDDING_MODEL_NAME` in a form that cannot be read without running the lesson's code."""

    def __init__(self, lesson: str, name: str) -> None:
        example = "nomic-embed-text" if name == "EMBEDDING_MODEL_NAME" else "llama3.2"
        super().__init__(
            f"Lesson {lesson}: {name} in solution/main.py must be a plain string, such as {name} = \"{example}\", with no type "
            "and nothing worked out when the lesson runs. The live run reads the model's name from the code without running it, "
            "so it cannot read any other form."
        )


def lesson_models(lesson: str, exercises: Path = EXERCISES) -> dict:
    """What a lesson's `solution/main.py` says about its models, read from the code without running it.

    Returns `chat` (the value of `MODEL_NAME`, or None when the code sets none), `embedding` (the value of
    `EMBEDDING_MODEL_NAME`, or None) and `reads_variable` (True when the code names `COURSE_CHAT_MODEL`, so that the variable
    can take the place of `MODEL_NAME`).

    Each name must be set as a plain string, such as `MODEL_NAME = "llama3.2"`. Any other form, such as one with a type
    (`MODEL_NAME: str = "llama3.2"`) or a value that is worked out when the lesson runs (`os.environ.get(...)`), raises
    `ModelNameError`, which names the lesson and what to write. The code is read without running it, so the value of such a
    form is unknown, and a report that guessed would name the wrong model or none.
    """
    script = exercises / lesson / "solution" / "main.py"
    found: dict = {"chat": None, "embedding": None, "reads_variable": False}
    if not script.exists():
        return found
    names = {"MODEL_NAME": "chat", "EMBEDDING_MODEL_NAME": "embedding"}
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], None  # a type in the line is a form that this script does not read
        else:
            targets, value = [], None
        for target in targets:
            if isinstance(target, ast.Name) and target.id in names:
                if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
                    raise ModelNameError(lesson, target.id)
                found[names[target.id]] = value.value
        if isinstance(node, ast.Constant) and node.value == CHAT_MODEL_VARIABLE:
            found["reads_variable"] = True
    return found


def joined(items: list[str]) -> str:
    """Items for a sentence: `13`, `13 and 16`, `13, 14 and 16`."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def chat_model_of(models: dict, override: str | None) -> str:
    """The chat model a lesson runs with: the one in `COURSE_CHAT_MODEL` when it is set and the lesson reads it, else its `MODEL_NAME`."""
    if override and models["reads_variable"]:
        return override
    return models["chat"] or "not named in the lesson's code"


def model_cell(models: dict, override: str | None) -> str:
    """The report's Model column for one lesson: its chat model, and its embedding model when it has one."""
    cell = f"{chat_model_of(models, override)} (chat)"
    if models["embedding"]:
        cell += f", {models['embedding']} (embeddings)"
    return cell


def build_plan(exercises: Path = EXERCISES) -> list[tuple[str, list[str], str]]:
    """Every run, in lesson order: each lesson with a solution once, the served lesson as one `POST /chat`, then the extra runs.

    A lesson folder without `solution/main.py` (the recap) is left out.
    """
    lessons = sorted(p.name for p in exercises.iterdir() if (p / "solution" / "main.py").exists())
    plan = []
    for lesson in lessons:
        if lesson == SERVICE_LESSON:
            plan.append((lesson, ["POST /chat"], "the agent served over HTTP answers one question"))
        else:
            plan.append((lesson, [], "the lesson's own demo"))
        plan += [run for run in EXTRA_RUNS if run[0] == lesson]
    return plan


def run(lesson: str, args: list[str]) -> dict:
    script = EXERCISES / lesson / "solution" / "main.py"
    started = time.monotonic()
    try:
        done = subprocess.run(
            [sys.executable, str(script), *args],
            cwd=script.parent,
            input=ANSWERS.get(lesson, ""),
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
        code, out, err = done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as error:
        code = "timeout"
        out = error.stdout.decode() if isinstance(error.stdout, bytes) else (error.stdout or "")
        err = f"Stopped after {TIMEOUT_SECONDS} seconds."
    return {
        "lesson": lesson,
        "args": args,
        "exit": code,
        "seconds": round(time.monotonic() - started, 1),
        "stdout": out[-OUTPUT_LIMIT:],
        "stderr": err[-OUTPUT_LIMIT:],
    }


SERVICE_LESSON = "15"  # "Running it as a service": the agent served over HTTP
SERVICE_PORT = 8000  # the port lesson 15 listens on: the number that tells the computer which program a connection is for


def port_in_use(port: int) -> bool:
    """True when a program already accepts connections on 127.0.0.1 at this port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def run_service(lesson: str = SERVICE_LESSON) -> dict:
    """Lesson 15 serves the agent over HTTP: start it, ask one question on `POST /chat`, then stop it."""
    script = EXERCISES / lesson / "solution" / "main.py"
    started = time.monotonic()
    # Another program on the port would answer in the lesson's place, so check before starting the lesson's server.
    if port_in_use(SERVICE_PORT):
        return {
            "lesson": lesson,
            "args": ["POST /chat"],
            "exit": "port busy",
            "seconds": 0.0,
            "stdout": "",
            "stderr": f"Another program is already using port {SERVICE_PORT}, so the lesson's server cannot start. Stop it, then run this again.",
        }
    server = subprocess.Popen([sys.executable, str(script)], cwd=script.parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    code, answer = "no answer", ""
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{SERVICE_PORT}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        if server.poll() is not None:
            raise OSError("the lesson's server stopped before it answered")
        request = urllib.request.Request(
            f"http://127.0.0.1:{SERVICE_PORT}/chat",
            data=json.dumps({"thread_id": "live-1", "message": "Where is order ord-1002?"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            answer = response.read().decode()
        # A server that has stopped by now did not give this answer.
        code = 0 if server.poll() is None else "server stopped"
    except OSError as error:
        answer = f"The request failed: {error}"
    finally:
        server.terminate()
        try:
            out, err = server.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            out, err = server.communicate()
    return {
        "lesson": lesson,
        "args": ["POST /chat"],
        "exit": code,
        "seconds": round(time.monotonic() - started, 1),
        "stdout": (f"Reply: {answer}\n\nServer output:\n{out}")[-OUTPUT_LIMIT:],
        "stderr": err[-OUTPUT_LIMIT:],
    }


def fence(text: str) -> str:
    return "```text\n" + (text.strip().replace("```", "'''") or "(nothing)") + "\n```"


def main() -> int:
    if timeout_seconds(dict(os.environ)) is None:
        print(TIMEOUT_MESSAGE)
        return 1
    models = ollama_models()
    if models is None:
        print("Ollama does not answer at http://127.0.0.1:11434. Start the Ollama app, then run this again.")
        return 1
    if not models:
        print("Ollama is running but has no models. Run `bash scripts/live-run.sh`, which downloads them first.")
        return 1
    override = chat_model_override()
    plan = build_plan()
    try:
        models_of = {lesson: lesson_models(lesson) for lesson in dict.fromkeys(lesson for lesson, _, _ in plan)}
    except ModelNameError as error:
        # Stop before any run: a report would otherwise name the wrong model for this lesson.
        print(error)
        return 1
    variable_lessons = [lesson for lesson, found in models_of.items() if found["reads_variable"]]
    chat_model = override or ", ".join(sorted({chat_model_of(models_of[lesson], None) for lesson in variable_lessons}))
    other_models = sorted({chat_model_of(found, None) for lesson, found in models_of.items() if lesson not in variable_lessons})
    results = []
    for lesson, args, why in plan:
        label = f"lesson {lesson}" + (f" {' '.join(args)}" if args else "")
        print(f"Running {label} ...", flush=True)
        result = run_service() if lesson == SERVICE_LESSON and args == ["POST /chat"] else run(lesson, args)
        result["why"] = why
        results.append(result)
        print(f"  exit {result['exit']} after {result['seconds']} s", flush=True)

    passed = sum(r["exit"] == 0 for r in results)
    stamp = dt.datetime.now().strftime("%Y-%m-%d-%H%M")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"live-run-{stamp}.md"
    lines = [
        f"# Live run, {stamp}",
        "",
        "Every lesson's solution, run once against a real local model through Ollama, by `scripts/live_run.py`.",
        "",
        f"- **Computer:** {platform.system()} {platform.machine()}, Python {platform.python_version()}",
        f"- **Ollama models:** {models_line(models, [*COURSE_MODELS, *([override] if override else [])])}",
        *(
            [
                f"- **Chat model of {'lesson' if len(variable_lessons) == 1 else 'lessons'} {joined(variable_lessons)}:** {chat_model}"
                + (f" (set with `{CHAT_MODEL_VARIABLE}`)" if override else " (the default)")
            ]
            if variable_lessons
            else []
        ),
        *(
            [
                f"- **Chat model of the other lessons:** {', '.join(other_models)}"
                f" (set in each lesson's code as `MODEL_NAME`; `{CHAT_MODEL_VARIABLE}` does not change it)"
            ]
            if other_models
            else []
        ),
        f"- **Result:** {passed} of {len(results)} runs ended without an error (exit code 0).",
        "",
        "An exit code of 0 means the program ran to the end. It does not mean the answer was good: read each answer.",
        "",
        "The Model column gives the model each run used, read from the lesson's own code.",
        "",
        "| Lesson | Title | Arguments | What it shows | Model | Exit | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        title = lesson_title(r["lesson"])
        model = model_cell(models_of[r["lesson"]], override)
        lines.append(f"| {r['lesson']} | {title} | {' '.join(r['args']) or '(none)'} | {r['why']} | {model} | {r['exit']} | {r['seconds']} |")
    for r in results:
        title = lesson_title(r["lesson"])
        heading = f"## Lesson {r['lesson']}" + ("" if title == f"Lesson {r['lesson']}" else f", {title}")
        if r["args"]:
            heading += f": `{' '.join(r['args'])}`"
        lines += ["", heading, "", f"Model: {model_cell(models_of[r['lesson']], override)}", "", "Output:", "", fence(r["stdout"])]
        if r["stderr"].strip():
            lines += ["", "Errors and warnings:", "", fence(r["stderr"])]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{passed} of {len(results)} runs ended without an error. Report: {path.relative_to(ROOT)}")
    # Exit 1 when any run failed, so a script that calls this one can tell.
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

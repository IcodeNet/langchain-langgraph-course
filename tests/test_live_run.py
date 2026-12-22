"""The live run's plan follows the lessons on disk: every lesson with a solution once, in order, the served lesson as one
request, and the extra capstone runs straight after the capstone. No model and no network are used."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import live_run  # noqa: E402


def make_lessons(root: Path, with_solution: list[str], without_solution: list[str]) -> Path:
    for lesson in with_solution:
        (root / lesson / "solution").mkdir(parents=True)
        (root / lesson / "solution" / "main.py").write_text("print('demo')\n", encoding="utf-8")
    for lesson in without_solution:
        (root / lesson).mkdir(parents=True)
        (root / lesson / "notes.md").write_text("Recap\n", encoding="utf-8")
    return root


def test_the_plan_runs_every_lesson_once_in_order_and_leaves_out_the_recap(tmp_path):
    exercises = make_lessons(tmp_path, ["16", "01", "15", "14"], ["17"])
    plan = live_run.build_plan(exercises)
    assert [lesson for lesson, _, _ in plan] == ["01", "14", "15", "16", "16", "16"]


def test_the_served_lesson_is_asked_one_question_instead_of_run_as_a_demo(tmp_path):
    exercises = make_lessons(tmp_path, ["14", "15", "16"], [])
    plan = live_run.build_plan(exercises)
    served = [args for lesson, args, _ in plan if lesson == live_run.SERVICE_LESSON]
    assert served == [["POST /chat"]]


def test_the_capstone_runs_its_demo_then_the_refund_then_its_evaluation(tmp_path):
    exercises = make_lessons(tmp_path, ["16"], [])
    plan = live_run.build_plan(exercises)
    assert [args for _, args, _ in plan] == [[], ["Please refund order ord-1004."], ["eval"]]


def test_every_extra_run_and_fixed_answer_names_a_lesson_that_has_a_solution():
    lessons = {p.name for p in live_run.EXERCISES.iterdir() if (p / "solution" / "main.py").exists()}
    assert {lesson for lesson, _, _ in live_run.EXTRA_RUNS} <= lessons
    assert set(live_run.ANSWERS) <= lessons
    assert live_run.SERVICE_LESSON in lessons


def test_a_lesson_title_comes_from_the_first_heading_of_its_readme(tmp_path):
    (tmp_path / "15").mkdir()
    (tmp_path / "15" / "README.md").write_text("Intro\n\n# Running it as a service\n\nText\n", encoding="utf-8")
    assert live_run.lesson_title("15", tmp_path) == "Running it as a service"
    assert live_run.lesson_title("99", tmp_path) == "Lesson 99"


def test_the_served_lesson_is_not_started_when_another_program_holds_its_port(monkeypatch):
    import socket

    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))  # port 0 asks the computer for any free port
    holder.listen()
    monkeypatch.setattr(live_run, "SERVICE_PORT", holder.getsockname()[1])
    started = []
    monkeypatch.setattr(live_run.subprocess, "Popen", lambda *a, **k: started.append(a))
    try:
        result = live_run.run_service()
    finally:
        holder.close()
    assert result["exit"] == "port busy"
    assert "already using port" in result["stderr"]
    assert started == []


def test_the_run_exits_1_when_any_run_fails_and_0_when_all_pass(monkeypatch, tmp_path):
    monkeypatch.setattr(live_run, "ROOT", tmp_path)
    monkeypatch.setattr(live_run, "OUT_DIR", tmp_path / "live-runs")
    monkeypatch.setattr(live_run, "ollama_models", lambda: ["llama3.2"])
    monkeypatch.setattr(live_run, "build_plan", lambda: [("01", [], "demo"), ("02", [], "demo")])

    def runs(codes):
        answers = iter(codes)
        return lambda lesson, args: {"lesson": lesson, "args": args, "exit": next(answers), "seconds": 0.1, "stdout": "", "stderr": ""}

    monkeypatch.setattr(live_run, "run", runs([0, 0]))
    assert live_run.main() == 0
    monkeypatch.setattr(live_run, "run", runs([0, 1]))
    assert live_run.main() == 1


def test_the_run_stops_with_a_clear_message_when_ollama_is_missing_or_has_no_models(monkeypatch, capsys):
    monkeypatch.setattr(live_run, "ollama_models", lambda: None)
    assert live_run.main() == 1
    assert "does not answer" in capsys.readouterr().out
    monkeypatch.setattr(live_run, "ollama_models", lambda: [])
    assert live_run.main() == 1
    assert "no models" in capsys.readouterr().out


def test_the_report_names_only_the_course_models_and_counts_the_others(monkeypatch, tmp_path):
    monkeypatch.setattr(live_run, "ROOT", tmp_path)
    monkeypatch.setattr(live_run, "OUT_DIR", tmp_path / "live-runs")
    monkeypatch.delenv(live_run.CHAT_MODEL_VARIABLE, raising=False)
    listed = ["nomic-embed-text:latest", "llama3.2:latest", "gemma4:12b", "private-assistant:latest", "mistral:latest"]
    monkeypatch.setattr(live_run, "ollama_models", lambda: listed)
    monkeypatch.setattr(live_run, "build_plan", lambda: [("01", [], "demo")])
    monkeypatch.setattr(live_run, "run", lambda lesson, args: {"lesson": lesson, "args": args, "exit": 0, "seconds": 0.1, "stdout": "", "stderr": ""})
    assert live_run.main() == 0
    report = next((tmp_path / "live-runs").glob("live-run-*.md")).read_text(encoding="utf-8")
    assert "- **Ollama models:** nomic-embed-text:latest, llama3.2:latest (and 3 other models, not named here)" in report
    assert "- **Chat model of lessons 13 and 16:** llama3.2 (the default)" in report
    for private in ("gemma4", "private-assistant", "mistral"):
        assert private not in report


def test_the_report_names_the_chat_model_chosen_with_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setattr(live_run, "ROOT", tmp_path)
    monkeypatch.setattr(live_run, "OUT_DIR", tmp_path / "live-runs")
    monkeypatch.setenv(live_run.CHAT_MODEL_VARIABLE, " gemma4:12b ")
    monkeypatch.setattr(live_run, "ollama_models", lambda: ["llama3.2:latest", "gemma4:12b", "private-assistant:latest"])
    monkeypatch.setattr(live_run, "build_plan", lambda: [("01", [], "demo")])
    monkeypatch.setattr(live_run, "run", lambda lesson, args: {"lesson": lesson, "args": args, "exit": 0, "seconds": 0.1, "stdout": "", "stderr": ""})
    assert live_run.main() == 0
    report = next((tmp_path / "live-runs").glob("live-run-*.md")).read_text(encoding="utf-8")
    assert "- **Ollama models:** llama3.2:latest, gemma4:12b (and 1 other model, not named here)" in report
    assert "- **Chat model of lessons 13 and 16:** gemma4:12b (set with `COURSE_CHAT_MODEL`)" in report
    assert "private-assistant" not in report


def test_a_model_name_without_a_tag_means_the_latest_tag():
    assert live_run.same_model("llama3.2:latest", "llama3.2")
    assert live_run.same_model("llama3.2", "llama3.2:latest")
    assert not live_run.same_model("llama3.2:1b", "llama3.2")
    assert not live_run.same_model("llama3.2-vision:latest", "llama3.2")
    assert live_run.same_model("localhost:5000/foo", "localhost:5000/foo:latest")
    assert live_run.same_model("localhost:5000/foo:latest", "localhost:5000/foo")
    assert not live_run.same_model("localhost:5000/foo:v2", "localhost:5000/foo")
    assert live_run.models_line(["mistral:latest"], ["llama3.2"]) == "none of the models that the course uses (and 1 other model, not named here)"


def test_the_shell_script_trims_the_model_name_and_skips_a_blank_one(tmp_path):
    """Runs only the part of `live-run.sh` that reads the model name, with a stand-in `ollama` that records what it pulls."""
    import os
    import subprocess

    script = (Path(__file__).resolve().parent.parent / "scripts" / "live-run.sh").read_text(encoding="utf-8")
    start = script.index('if [ "$#" -gt 1 ]')
    end = script.index("(cd course")
    part = tmp_path / "part.sh"
    part.write_text("set -euo pipefail\n" + script[start:end] + 'echo "variable=${COURSE_CHAT_MODEL-unset}"\n', encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ollama").write_text('#!/bin/sh\necho "pulled=[$2]"\n', encoding="utf-8")
    (bin_dir / "ollama").chmod(0o755)

    def run(*args, env_model=None):
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
        env.pop("COURSE_CHAT_MODEL", None)
        if env_model is not None:
            env["COURSE_CHAT_MODEL"] = env_model
        return subprocess.run(["bash", str(part), *args], capture_output=True, text=True, env=env, check=True).stdout

    out = run("  qwen3.5  ")
    assert "pulled=[qwen3.5]" in out and "variable=qwen3.5" in out
    out = run(env_model=" gemma4:12b ")
    assert "pulled=[gemma4:12b]" in out and "variable=gemma4:12b" in out
    for blank in (run("   "), run(env_model="  ")):
        assert blank.count("pulled=") == 2  # llama3.2 and nomic-embed-text only
        assert "variable=unset" in blank


def test_timeout_is_600_seconds_when_unset_or_blank():
    assert live_run.timeout_seconds({}) == 600
    assert live_run.timeout_seconds({"LIVE_RUN_TIMEOUT_SECONDS": ""}) == 600
    assert live_run.timeout_seconds({"LIVE_RUN_TIMEOUT_SECONDS": "  "}) == 600


def test_timeout_takes_a_whole_number_of_seconds():
    assert live_run.timeout_seconds({"LIVE_RUN_TIMEOUT_SECONDS": "1800"}) == 1800
    assert live_run.timeout_seconds({"LIVE_RUN_TIMEOUT_SECONDS": " 30 "}) == 30


def test_timeout_refuses_values_that_are_not_a_whole_number_above_0():
    for bad in ("abc", "1.5", "0", "-5", "+5", "1e3"):
        assert live_run.timeout_seconds({"LIVE_RUN_TIMEOUT_SECONDS": bad}) is None, bad


def test_main_refuses_a_bad_timeout_before_any_run(monkeypatch, capsys):
    monkeypatch.setenv("LIVE_RUN_TIMEOUT_SECONDS", "-5")
    monkeypatch.setattr(live_run, "ollama_models", lambda: (_ for _ in ()).throw(AssertionError("no run may start")))
    assert live_run.main() == 1
    assert "LIVE_RUN_TIMEOUT_SECONDS must be a whole number of seconds above 0" in capsys.readouterr().out

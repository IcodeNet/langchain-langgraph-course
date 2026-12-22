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

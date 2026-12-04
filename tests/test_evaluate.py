import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evaluate import evaluate, summarize


def dataset(tmp_path, categories=("history", "science", "history")):
    rows = [{"id": f"q{i}", "category": category, "text": "Choose the correct option.",
             "options": [{"id": 10, "text": "Wrong"}, {"id": 20, "text": "Right"}],
             "answer": 20, "source": "PRIVATE_LABEL_METADATA"}
            for i, category in enumerate(categories)]
    path = tmp_path / "dev.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_any_solver_keeps_traces_hides_labels_and_scores_categories(tmp_path):
    data = dataset(tmp_path)
    seen = []

    def solver(question):
        assert set(question) == {"id", "text", "options"}
        assert "PRIVATE_LABEL_METADATA" not in json.dumps(question)
        seen.append(question["id"])
        question["options"][0]["text"] = "MUTATED"
        if question["id"] == "q1":
            return 10
        return {"prediction": 20, "trace": [{"query": "example", "raw": "20"}],
                "initial_prediction": 10, "status": "complete"}

    report = evaluate(solver, data, tmp_path / "run", name="custom", limit=None)
    assert seen == ["q0", "q1", "q2"]
    assert report["overall"]["correct"] == 2
    assert report["by_category"]["history"]["accuracy_pct"] == 100
    assert report["by_category"]["science"]["accuracy_pct"] == 0
    rows = [json.loads(line) for line in (tmp_path / "run/answers.jsonl").read_text().splitlines()]
    assert rows[0]["trace"] == [{"query": "example", "raw": "20"}]
    assert rows[0]["details"]["initial_prediction"] == 10
    assert rows[0]["question"]["options"][0]["text"] == "Wrong"
    assert rows[1]["trace"] == []
    assert json.loads((tmp_path / "run/summary.json").read_text()) == report


def test_errors_and_invalid_outputs_stay_in_denominator_and_continue(tmp_path):
    data = dataset(tmp_path)

    def solver(question):
        if question["id"] == "q0":
            raise RuntimeError("network failed")
        if question["id"] == "q1":
            # The previous failed question must already be on disk.
            saved = (tmp_path / "run/answers.jsonl").read_text()
            assert json.loads(saved)["error"] == "RuntimeError: network failed"
            return "20"  # No guessing or silently parsing model prose.
        return {"prediction": 20, "trace": []}

    overall = evaluate(solver, data, tmp_path / "run")["overall"]
    assert overall["questions"] == 3
    assert overall["correct"] == 1
    assert overall["invalid"] == 2
    assert overall["errors"] == 1
    assert overall["accuracy_pct"] == pytest.approx(100 / 3)


def test_interruption_preserves_completed_answers_for_analysis(tmp_path):
    data = dataset(tmp_path)

    def solver(question):
        if question["id"] == "q1":
            raise KeyboardInterrupt
        return 20

    with pytest.raises(KeyboardInterrupt):
        evaluate(solver, data, tmp_path / "run")
    report = summarize(tmp_path / "run/answers.jsonl")
    assert report["overall"]["questions"] == 1
    assert report["overall"]["correct"] == 1
    with pytest.raises(FileExistsError):
        evaluate(lambda q: pytest.fail("Must not rerun or overwrite"), data, tmp_path / "run")


def test_overruns_are_measured_without_cancelling_or_shortening_run(monkeypatch, tmp_path):
    import evaluate as module

    data = dataset(tmp_path, categories=("history", "science"))
    clock = iter([0, 31, 40, 41])
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(clock))
    report = evaluate(lambda q: 20, data, tmp_path / "run")["overall"]
    assert report["questions"] == report["correct"] == 2
    assert report["over_30s"] == 1
    assert report["mean_seconds"] == 16
    assert report["p95_seconds"] == report["max_seconds"] == 31


def test_cli_loads_selected_solver_without_model_dependencies(tmp_path):
    data = dataset(tmp_path)
    (tmp_path / "demo_solver.py").write_text(
        'def solve(question):\n    return {"prediction": 20, "trace": [{"stage": "demo"}]}\n',
        encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "evaluate.py"
    run = tmp_path / "cli-run"
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, str(script), "--solver", "demo_solver:solve", "--data", str(data),
         "--output", str(run), "--limit", "2"],
        env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((run / "summary.json").read_text())
    assert report["solver"] == "demo_solver:solve"
    assert report["overall"]["questions"] == report["overall"]["correct"] == 2


def test_included_demo_runs_directly_on_real_dev_data(tmp_path):
    root = Path(__file__).resolve().parents[1]
    run = tmp_path / "demo"
    result = subprocess.run(
        [sys.executable, "evaluate.py", "--solver", "example_solver:solve",
         "--output", str(run), "--limit", "3"],
        cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((run / "summary.json").read_text())
    assert report["overall"]["questions"] == 3
    assert report["overall"]["invalid"] == report["overall"]["errors"] == 0
    rows = [json.loads(line) for line in (run / "answers.jsonl").read_text().splitlines()]
    assert all(row["trace"][0]["stage"] == "demo" for row in rows)


def test_missing_solver_explains_file_and_function_instead_of_traceback(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "evaluate.py", "--solver", "my_solver:solve",
         "--output", str(tmp_path / "unused")],
        cwd=root, capture_output=True, text=True)
    assert result.returncode == 2
    assert "function 'solve' in 'my_solver.py'" in result.stderr
    assert "example_solver:solve" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "unused").exists()

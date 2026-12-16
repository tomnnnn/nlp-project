from pathlib import Path

import pandas as pd

from course import read_course_log

REQUIRED_CATEGORIES = {
    "high_school_science", "university_knowledge", "science_nature",
    "ancient_history", "entertainment", "philosophy_psychology",
}


def competition_report(log_dir="quiz_runs"):
    """Print and display per-round competition tables from saved logs."""
    from IPython.display import HTML, display

    rounds = {}
    for path in sorted(Path(log_dir).glob("course_*.jsonl")):
        events = read_course_log(path)
        if not events or events[0].get("event") != "run":
            continue
        header = events[0]
        round_info = header.get("round") or {}
        mode, round_id = header.get("mode"), round_info.get("id")
        if round_info.get("practice") is not False or round_id is None or mode not in {"text", "voice"}:
            continue

        batch = rounds.setdefault(round_id, {"categories": set(), "questions": {}})
        batch["categories"].update(header.get("categories") or header.get("targets") or {})
        predictions = {row["id"]: row.get("decision") or {} for row in events if row["event"] == "prediction"}
        results = {row["id"]: row for row in events if row["event"] == "result"}

        for row in events:
            if row["event"] != "served":
                continue
            qid = row["id"]
            decision = predictions.get(qid, {})
            result = results.get(qid, {})
            outcome = result.get("outcome", "result_missing")
            server_ms = (result.get("server") or {}).get("elapsedMs")
            option_id = decision.get("prediction")
            options = (decision.get("question") or row.get("served", {}).get("question") or {}).get("options", [])
            option_text = next((opt.get("text") for opt in options if opt.get("id") == option_id), None)
            record = {
                "category": row["category"], "question_id": qid, "option_id": option_id, "answer": option_text,
                "outcome": outcome,
                "points": (result.get("points")
                           if outcome not in {"result_missing", "submission_unknown"} else None),
                "server_seconds": server_ms / 1000 if server_ms is not None else None,
            }
            existing = batch["questions"].get((mode, qid))
            if existing is None or existing["outcome"] in {"result_missing", "submission_unknown"}:
                batch["questions"][mode, qid] = record

    if not rounds:
        print("No Competition logs found in quiz_runs/.")
    for round_id, batch in rounds.items():
        categories = REQUIRED_CATEGORIES | batch["categories"]
        print(f"Competition round {round_id}")
        covered_categories = set()
        for mode in ("text", "voice"):
            records = [record for (record_mode, _), record in batch["questions"].items() if record_mode == mode]
            print(f"\n{mode.title()}")
            if not records:
                print("No questions logged in this mode.")
                continue

            rows = pd.DataFrame(records)
            rows["graded"] = rows["outcome"].isin(["correct", "wrong"])
            rows["correct"] = rows["outcome"].eq("correct")
            rows["points"] = pd.to_numeric(rows["points"])
            rows["server_seconds"] = pd.to_numeric(rows["server_seconds"])
            covered_categories.update(rows.loc[rows["graded"], "category"])
            by_category = rows.groupby("category").agg(
                served=("question_id", "size"), graded=("graded", "sum"), correct=("correct", "sum"),
                known_points=("points", "sum"), avg_server_seconds=("server_seconds", "mean"),
            )
            by_category = by_category.reindex(sorted(set(categories) | set(by_category.index)))
            counts = ["served", "graded", "correct", "known_points"]
            by_category[counts] = by_category[counts].fillna(0).astype(int)
            by_category["ungraded"] = by_category["served"] - by_category["graded"]
            by_category["accuracy_pct"] = (
                100 * by_category["correct"] / by_category["graded"].where(by_category["graded"] > 0)
            )
            graded = int(rows["graded"].sum())
            correct = int(rows["correct"].sum())
            accuracy = f"{correct / graded:.1%}" if graded else "unavailable"
            avg_seconds = rows["server_seconds"].mean()
            timing = f"{avg_seconds:.2f} s" if pd.notna(avg_seconds) else "unavailable"
            print(f"{len(rows)} served | {graded} graded | {correct} correct | {accuracy} accuracy | "
                  f"{rows['points'].sum():g} known points | {timing} average server time")
            display(by_category.round(2))

            output_columns = ["category", "question_id", "option_id", "answer", "outcome", "points", "server_seconds"]
            answers = rows[output_columns].copy()
            answers["option_id"] = answers["option_id"].astype("Int64")
            answers["points"] = answers["points"].astype("Int64")
            answers["server_seconds"] = answers["server_seconds"].round(2)
            display(HTML(f"<details><summary>Saved {mode} answers ({len(answers)})</summary>"
                         + answers.to_html(index=False, escape=True, max_rows=None)
                         + "</details>"))

        missing = sorted(set(categories) - covered_categories)
        if missing:
            print("\nCategories awaiting a graded Competition answer:", ", ".join(missing))
        else:
            print("\nAt least one graded Competition answer is saved for each category.")


def show_leaderboard(api, category=None):
    """Print and display the active round's overall or per-category leaderboard."""
    from IPython.display import display

    board = api._call("GET", "/api/challenge/leaderboard")
    round_info = board.get("round") or {}
    rows = board["total"] if category is None else board["byCategory"][category]

    scores = pd.DataFrame(rows)
    if not scores.empty:
        scores["accuracy_pct"] = pd.to_numeric(scores.pop("accuracy")) * 100
        scores["avg_seconds"] = pd.to_numeric(scores.pop("avgResponseMs")) / 1000

    print(f"{round_info.get('name', 'No round yet')} | {category or 'Overall'}")
    display(scores.round(2))

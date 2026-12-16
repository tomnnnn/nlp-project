import copy
import json
import math
import re
import time
from pathlib import Path

import pandas as pd

from agent import solve, wait_until_ready, warm_up
from config import CONFIG
from models import is_loaded, load_models, unload_models
from prompts import ANSWER_POLICY, answer_only
from state import DeadlineExpired, QuestionState

VARIANTS = (
    "baseline",
    "wikipedia_live",
    "wikipedia_offline_bm25",
    "wikipedia_offline_dense",
    "wikipedia_offline_hybrid",
    "calculator",
    "agent",
)
SINGLE_TOOLS = (
    "wikipedia_live",
    "wikipedia_offline_bm25",
    "wikipedia_offline_dense",
    "wikipedia_offline_hybrid",
    "calculator",
)
VARIANT_LABELS = {
    "baseline": "Baseline",
    "wikipedia_live": "Wikipedia live only",
    "wikipedia_offline_bm25": "Wikipedia offline (BM25 only)",
    "wikipedia_offline_dense": "Wikipedia offline (dense only)",
    "wikipedia_offline_hybrid": "Wikipedia offline (hybrid)",
    "calculator": "Calculator only",
    "agent": "Agent (Wiki live + Calculator)",
}
SHORT_LABELS = {
    "baseline": "Baseline",
    "wikipedia_live": "Wiki live",
    "wikipedia_offline_bm25": "Offline BM25",
    "wikipedia_offline_dense": "Offline dense",
    "wikipedia_offline_hybrid": "Offline hybrid",
    "calculator": "Calculator",
    "agent": "Agent",
}


def load_questions(path, limit=None):
    """Read JSONL questions and optionally take a category-balanced subset."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No questions in {path}")
    if limit is None or limit >= len(rows):
        return rows
    if limit < 1:
        raise ValueError("limit must be positive or None")

    groups = {}
    for row in rows:
        groups.setdefault(row.get("category", "unknown"), []).append(row)
    selected = []
    for index in range(max(map(len, groups.values()))):
        for category in sorted(groups):
            if index < len(groups[category]) and len(selected) < limit:
                selected.append(groups[category][index])
        if len(selected) == limit:
            break
    return selected


def load_offline_retriever(method, bm25_index, dense_index):
    """Load the offline BM25, dense, or hybrid retriever."""
    from rag import load_retriever

    return load_retriever(method, bm25_index=bm25_index, dense_index=dense_index)


def solve_baseline(question, budget_seconds=None):
    """Answer with one forced-choice model call and no tools."""
    seconds = CONFIG["budget_seconds"] if budget_seconds is None else float(budget_seconds)
    state = QuestionState(seconds)
    try:
        prediction = answer_only(question, ANSWER_POLICY, "", state, "initial")
        state.publish(prediction, initial=True)
        with state.lock:
            if not state.cancel.is_set():
                state.status = "complete"
    except DeadlineExpired:
        with state.lock:
            state.status = "deadline"
    except Exception as error:
        state.record(stage="error", error=f"{type(error).__name__}: {error}")
        with state.lock:
            state.status = "error"
    with state.lock:
        return {
            "id": question["id"],
            "prediction": state.best,
            "status": state.status,
            "seconds": time.monotonic() - state.started,
            "trace": copy.deepcopy(state.trace),
        }


def read_records(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            break
    return rows


def safe_name(text):
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", text)


def variant_path(model_dir, variant):
    return Path(model_dir) / f"{variant}.jsonl"


def run_variant(model_label, model_id, solver, questions, out_path, resume=True, progress=print):
    """Run one Solver on all questions and save each result as JSONL."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_records(out_path) if resume else []
    if any(
        row.get("model") != model_label
        or row.get("model_id") != model_id
        or row.get("variant") != solver.key
        for row in existing
    ):
        existing = []
        if out_path.exists():
            out_path.unlink()
    if existing:
        out_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in existing),
            encoding="utf-8",
        )
    done = {row["question_id"]: row for row in existing}

    for index, question in enumerate(questions, 1):
        qid = question["id"]
        if qid in done:
            continue
        wait_until_ready()
        public = {k: copy.deepcopy(question[k]) for k in ("id", "text", "options")}
        try:
            result = solver.solve(public)
        except Exception as error:
            result = {
                "id": qid,
                "prediction": None,
                "status": "error",
                "seconds": 0.0,
                "error": f"{type(error).__name__}: {error}",
            }
        prediction = result.get("prediction")
        answer = int(question["answer"])
        option_text = {option["id"]: option["text"] for option in question["options"]}
        record = {
            "model": model_label,
            "model_id": model_id,
            "variant": solver.key,
            "variant_label": solver.label,
            "question_id": qid,
            "category": question.get("category", "unknown"),
            "question": question.get("text", ""),
            "answer": answer,
            "answer_text": option_text.get(answer),
            "prediction": prediction,
            "prediction_text": option_text.get(prediction) if prediction is not None else None,
            "correct": prediction == answer,
            "status": result.get("status", "unknown"),
            "seconds": round(float(result.get("seconds", 0.0)), 3),
        }
        if result.get("error"):
            record["error"] = result["error"]
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        done[qid] = record
        if progress is not None:
            progress(
                f"[{model_label} | {solver.key}] {index}/{len(questions)} "
                f"{qid}: {'correct' if record['correct'] else 'wrong'} ({record['seconds']:.2f}s)"
            )
    return [done[q["id"]] for q in questions if q["id"] in done]


def variant_complete(path, model_label, model_id, variant, question_ids):
    if not Path(path).exists():
        return False
    rows = read_records(path)
    if len(rows) != len(question_ids):
        return False
    if {row.get("question_id") for row in rows} != set(question_ids):
        return False
    return all(
        row.get("model") == model_label
        and row.get("model_id") == model_id
        and row.get("variant") == variant
        for row in rows
    )


def records_frame(records):
    df = pd.DataFrame(records)
    if df.empty:
        return df
    columns = [
        "model", "model_id", "variant", "variant_label", "question_id", "category",
        "question", "answer", "answer_text", "prediction", "prediction_text",
        "correct", "status", "seconds",
    ]
    for column in columns:
        if column not in df.columns:
            df[column] = None
    return df[columns]


def _short_text(value, limit):
    text = str(value)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _models_in_order(df):
    return list(dict.fromkeys(df["model"].tolist()))


def _variants_in_order(df):
    present = set(df["variant"].tolist())
    return [variant for variant in VARIANTS if variant in present]



def solver_summary_table(records):
    """Return accuracy, timing, and status counts for the evaluated solver."""
    df = records_frame(records)
    rows = []
    for model in _models_in_order(df):
        model_df = df[df["model"] == model]
        for variant in _variants_in_order(model_df):
            group = model_df[model_df["variant"] == variant]
            label = group["variant_label"].iloc[0] if "variant_label" in group else None
            rows.append({
                "Model": model,
                "Variant": label or VARIANT_LABELS[variant],
                "Questions": len(group),
                "Accuracy (%)": round(100 * float(group["correct"].astype(bool).mean()), 2),
                "Deadline": int((group["status"] == "deadline").sum()),
                "Errors": int((group["status"] == "error").sum()),
                "Mean time (s)": round(float(group["seconds"].mean()), 2),
            })
    return pd.DataFrame(rows)

def summary_table(records):
    """Return accuracy, flips, regressions, timing, and status counts per model/variant."""
    df = records_frame(records)
    rows = []
    for model in _models_in_order(df):
        model_df = df[df["model"] == model]
        baseline = model_df[model_df["variant"] == "baseline"].set_index("question_id")
        base_accuracy = 100 * baseline["correct"].astype(bool).mean() if len(baseline) else math.nan
        for variant in _variants_in_order(model_df):
            group = model_df[model_df["variant"] == variant].set_index("question_id")
            common = baseline.index.intersection(group.index)
            base_ok = baseline.loc[common, "correct"].astype(bool)
            variant_ok = group.loc[common, "correct"].astype(bool)
            accuracy = 100 * group["correct"].astype(bool).mean() if len(group) else math.nan
            rows.append({
                "Model": model,
                "Variant": VARIANT_LABELS[variant],
                "Questions": len(group),
                "Accuracy (%)": round(float(accuracy), 2),
                "Δ vs baseline (pp)": round(float(accuracy - base_accuracy), 2),
                "Wins (wrong→right)": int((~base_ok & variant_ok).sum()),
                "Losses (right→wrong)": int((base_ok & ~variant_ok).sum()),
                "Deadline": int((group["status"] == "deadline").sum()),
                "Errors": int((group["status"] == "error").sum()),
                "Mean time (s)": round(float(group["seconds"].mean()), 2) if len(group) else math.nan,
            })
    return pd.DataFrame(rows)


def flip_sets(records):
    """Return {model: {variant: set(question_ids flipped from wrong to right vs baseline)}}."""
    df = records_frame(records)
    result = {}
    for model in _models_in_order(df):
        model_df = df[df["model"] == model]
        baseline = model_df[model_df["variant"] == "baseline"].set_index("question_id")
        base_wrong = set(baseline.index[~baseline["correct"].astype(bool)])
        sets = {}
        for variant in _variants_in_order(model_df):
            if variant == "baseline":
                continue
            group = model_df[model_df["variant"] == variant].set_index("question_id")
            correct_ids = set(group.index[group["correct"].astype(bool)])
            sets[variant] = base_wrong & correct_ids
        result[model] = sets
    return result


def flip_overlap_tables(records, variants=None):
    """Return {model: matrix of shared flip counts between variants}."""
    variants = list(variants or SINGLE_TOOLS)
    sets_by_model = flip_sets(records)
    tables = {}
    for model, sets in sets_by_model.items():
        labels = [SHORT_LABELS[variant] for variant in variants]
        matrix = pd.DataFrame(0, index=labels, columns=labels)
        for left in variants:
            for right in variants:
                matrix.loc[SHORT_LABELS[left], SHORT_LABELS[right]] = len(
                    sets.get(left, set()) & sets.get(right, set())
                )
        tables[model] = matrix
    return tables


def disjointness_table(records, variants=SINGLE_TOOLS):
    """Return flip counts, unique flips, and shared flips for each single-tool variant."""
    variants = list(variants)
    rows = []
    for model, sets in flip_sets(records).items():
        for variant in variants:
            flips = sets.get(variant, set())
            others = set().union(*(sets.get(other, set()) for other in variants if other != variant))
            rows.append({
                "Model": model,
                "Variant": VARIANT_LABELS[variant],
                "Flips": len(flips),
                "Unique flips": len(flips - others),
                "Shared with other tools": len(flips & others),
            })
    return pd.DataFrame(rows)


def disjointness_summary_table(records, variants=SINGLE_TOOLS):
    """Return sum-vs-union check showing whether single-tool flip sets are disjoint."""
    variants = list(variants)
    rows = []
    for model, sets in flip_sets(records).items():
        subsets = [sets.get(variant, set()) for variant in variants]
        total = sum(len(subset) for subset in subsets)
        union = set().union(*subsets) if subsets else set()
        rows.append({
            "Model": model,
            "Sum of single-tool flips": total,
            "Union of flips": len(union),
            "Overlap": total - len(union),
            "Disjoint": "yes" if total == len(union) else "no",
        })
    return pd.DataFrame(rows)


def combination_table(records, variants=SINGLE_TOOLS):
    """Compare single-tool flips with the combined live-Wikipedia + calculator agent."""
    variants = list(variants)
    df = records_frame(records)
    rows = []
    for model, sets in flip_sets(records).items():
        union = set().union(*(sets.get(variant, set()) for variant in variants))
        live_calc = sets.get("wikipedia_live", set()) | sets.get("calculator", set())
        agent = sets.get("agent", set())
        model_df = df[df["model"] == model]
        baseline = model_df[model_df["variant"] == "baseline"].set_index("question_id")
        agent_df = model_df[model_df["variant"] == "agent"].set_index("question_id")
        common = baseline.index.intersection(agent_df.index)
        base_ok = baseline.loc[common, "correct"].astype(bool)
        agent_ok = agent_df.loc[common, "correct"].astype(bool)
        rows.append({
            "Model": model,
            "Live Wiki ∪ Calculator flips": len(live_calc),
            "Agent flips": len(agent),
            "Agent ∩ live+calc": len(agent & live_calc),
            "Agent-only flips": len(agent - live_calc),
            "Live+calc misses": len(live_calc - agent),
            "Agent losses": int((base_ok & ~agent_ok).sum()),
            "All single-tool union flips": len(union),
        })
    return pd.DataFrame(rows)


def category_accuracy_table(records):
    """Return accuracy (%) per model, variant, and category."""
    df = records_frame(records)
    if df.empty:
        return df
    grouped = df.groupby(["model", "variant", "category"], sort=False)["correct"].mean() * 100
    table = grouped.reset_index().rename(columns={"correct": "Accuracy (%)"})
    table["Accuracy (%)"] = table["Accuracy (%)"].round(2)
    return table


def flips_detail_table(records, variants=None):
    """Return questions flipped from wrong to right, with the variants that fixed them."""
    variants = list(variants or [*SINGLE_TOOLS, "agent"])
    df = records_frame(records)
    sets_by_model = flip_sets(records)
    rows = []
    for model in _models_in_order(df):
        model_df = df[df["model"] == model]
        baseline = model_df[model_df["variant"] == "baseline"].set_index("question_id")
        if baseline.empty:
            continue
        baseline_wrong = baseline[~baseline["correct"].astype(bool)]
        flip_union = set().union(*(sets_by_model.get(model, {}).get(v, set()) for v in variants)) \
            if variants else set()
        for qid in baseline_wrong.index:
            if qid not in flip_union:
                continue
            row = baseline.loc[qid]
            baseline_answer = row.get("prediction_text") or f"option {row['prediction']}"
            correct_answer = row.get("answer_text") or f"option {row['answer']}"
            item = {
                "Model": model,
                "Question ID": qid,
                "Category": row["category"],
                "Question": _short_text(row["question"], 90),
                "Baseline answer": _short_text(baseline_answer, 45),
                "Correct answer": _short_text(correct_answer, 45),
            }
            for variant in variants:
                flipped = qid in sets_by_model.get(model, {}).get(variant, set())
                item[SHORT_LABELS[variant]] = "✓" if flipped else ""
            rows.append(item)
    return pd.DataFrame(rows)


def plot_accuracy(summary):
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(summary["Model"].tolist()))
    variants = [VARIANT_LABELS[v] for v in VARIANTS if VARIANT_LABELS[v] in set(summary["Variant"])]
    x = list(range(len(variants)))
    width = 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, model in enumerate(models):
        values = []
        for label in variants:
            match = summary[(summary["Model"] == model) & (summary["Variant"] == label)]
            values.append(float(match["Accuracy (%)"].iloc[0]) if len(match) else float("nan"))
        positions = [pos + (i - (len(models) - 1) / 2) * width for pos in x]
        bars = ax.bar(positions, values, width, label=model)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([label.replace(" only", "\nonly").replace(" (", "\n(") for label in variants],
                       fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, alpha=0.3)
    ax.legend(title="Model")
    ax.set_title("Accuracy by solver variant")
    fig.tight_layout()
    return fig


def plot_wins_losses(summary):
    import matplotlib.pyplot as plt

    non_baseline = [v for v in VARIANTS if v != "baseline"]
    models = list(dict.fromkeys(summary["Model"].tolist()))
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 3.6 * max(1, len(models))), squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        labels, wins, losses = [], [], []
        for variant in non_baseline:
            match = summary[(summary["Model"] == model) & (summary["Variant"] == VARIANT_LABELS[variant])]
            if not len(match):
                continue
            labels.append(SHORT_LABELS[variant])
            wins.append(int(match["Wins (wrong→right)"].iloc[0]))
            losses.append(int(match["Losses (right→wrong)"].iloc[0]))
        x = list(range(len(labels)))
        width = 0.38
        win_bars = ax.bar([p - width / 2 for p in x], wins, width, label="Wrong → right", color="#2ca02c")
        loss_bars = ax.bar([p + width / 2 for p in x], losses, width, label="Right → wrong", color="#d62728")
        ax.bar_label(win_bars, padding=2, fontsize=8)
        ax.bar_label(loss_bars, padding=2, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Questions")
        ax.set_title(f"{model}: changes vs baseline")
        ax.yaxis.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return fig


def plot_flip_uniqueness(records, variants=SINGLE_TOOLS):
    import matplotlib.pyplot as plt

    table = disjointness_table(records, variants=variants)
    models = list(dict.fromkeys(table["Model"].tolist()))
    if not models:
        return None
    fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 3.8), squeeze=False)
    for ax, model in zip(axes[0], models):
        group = table[table["Model"] == model]
        labels = group["Variant"].str.replace(" only", "", regex=False).tolist()
        unique = group["Unique flips"].tolist()
        shared = group["Shared with other tools"].tolist()
        x = list(range(len(labels)))
        first = ax.bar(x, unique, label="Unique to tool", color="#1f77b4")
        second = ax.bar(x, shared, bottom=unique, label="Shared with other tools", color="#ff7f0e")
        ax.bar_label(first, labels=[str(v) if v else "" for v in unique], label_type="center", fontsize=8)
        ax.bar_label(second, labels=[str(v) if v else "" for v in shared], label_type="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("Wrong → right flips")
        ax.set_title(f"{model}: unique vs shared flips")
        ax.yaxis.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_flip_overlaps(records, variants=SINGLE_TOOLS):
    import matplotlib.pyplot as plt

    tables = flip_overlap_tables(records, variants=variants)
    count = max(1, len(tables))
    fig, axes = plt.subplots(1, count, figsize=(4.6 * count, 4.0), squeeze=False)
    for ax, (model, matrix) in zip(axes[0], tables.items()):
        values = matrix.values
        vmax = max(1, int(values.max()))
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(matrix.columns)))
        ax.set_yticks(range(len(matrix.index)))
        ax.set_xticklabels(matrix.columns, rotation=20, ha="right")
        ax.set_yticklabels(matrix.index)
        ax.set_title(f"{model}: shared wrong→right flips")
        for i in range(len(matrix.index)):
            for j in range(len(matrix.columns)):
                value = int(values[i, j])
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if value > vmax / 2 else "black", fontsize=10)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_category_accuracy(records):
    import matplotlib.pyplot as plt

    table = category_accuracy_table(records)
    if table.empty:
        return None
    models = list(dict.fromkeys(table["model"].tolist()))
    categories = sorted(table["category"].unique().tolist())
    variants = _variants_in_order(records_frame(records))
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 3.5 * max(1, len(models)) + 1),
                             squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        pivot = (
            table[table["model"] == model]
            .pivot(index="category", columns="variant", values="Accuracy (%)")
            .reindex(index=categories, columns=variants)
        )
        values = pivot.fillna(0).values
        image = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([SHORT_LABELS[v] for v in variants], rotation=15, ha="right")
        ax.set_yticks(range(len(categories)))
        ax.set_yticklabels(categories)
        ax.set_title(f"{model}: accuracy (%) by category")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center",
                        color="white" if values[i, j] > 60 else "black", fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig

"""Score the summariser on the cases in cases/, and fail if a score is too low.

    uv run python -m evals.plenary_summary.run

Makes one model call per case, two more per case with key facts, and one more when a quote
has to be corrected or the judge skips an item.
Results are kept in MLflow; browse them with
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
"""

import os
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlflow

from estadodoestado import llm, logs, tracing
from estadodoestado.models import Page
from estadodoestado.parsing import parse_session
from estadodoestado.summary import PROMPT_VERSION, summarise
from evals.plenary_summary import scorers

# Otherwise MLflow answers the first case twice, to test the function, and uses up free calls.
os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"

CASES = Path(__file__).parent / "cases"

# Starting points, set before the first real run. Raise them once there is a baseline.
MINIMUM = {"grounded": 0.95, "votes": 1.0, "key_facts": 0.8, "supported": 0.9}


@dataclass
class Outcome:
    means: dict[str, float]
    problems: list[str]  # reasons to fail
    notes: list[str]  # every score below 1, with the scorer's reason


def load_case(case_id: str) -> dict:
    return tomllib.loads((CASES / f"{case_id}.toml").read_text("utf-8"))


def read_speeches(case: dict):
    page = int(case["source"].rsplit("/", 1)[1])
    paragraphs = (case.get("speaker_line", "") + case["excerpt"].strip()).split("\n")
    pages = [Page(number=page, total=page, url=case["source"], paragraphs=paragraphs)]
    return parse_session(pages).speeches


def evaluate(ask: Callable = llm.ask) -> Outcome:

    crashes: dict[str, str] = {}

    @mlflow.trace(name="summarise_case")
    def predict(case_id: str) -> dict:
        speeches = read_speeches(load_case(case_id))
        try:
            summary = summarise(speeches, ask)
        except Exception as error:
            crashes[case_id] = repr(error)
            raise
        speakers = {s.id: f"{s.speaker} ({s.party})" if s.party else s.speaker for s in speeches}
        return {"summary": summary.model_dump(), "speakers": speakers}

    data = []
    for path in sorted(CASES.glob("*.toml")):
        case = load_case(path.stem)
        expected = {"votes": case["votes"], "key_facts": case.get("key_facts", [])}
        data.append({"inputs": {"case_id": path.stem}, "expectations": expected})

    with mlflow.start_run(run_name="plenary-summary"):
        mlflow.log_params({"prompt_version": PROMPT_VERSION, "model": llm.SUMMARY_MODEL})
        result = mlflow.genai.evaluate(
            data=data,
            predict_fn=predict,
            scorers=[scorers.grounded, scorers.votes, scorers.make_judge(ask)],
        )

    has_facts = {row["inputs"]["case_id"]: bool(row["expectations"]["key_facts"]) for row in data}
    values: dict[str, list[float]] = {name: [] for name in MINIMUM}
    problems: list[str] = []
    notes: list[str] = []
    for row in result.result_df.to_dict("records"):
        case_id = row["request"]["case_id"]
        # The expected answers are listed as assessments too, without feedback.
        given = [a for a in row["assessments"] if a.get("feedback")]
        scores = {a["assessment_name"]: a["feedback"] for a in given}
        reasons = {a["assessment_name"]: a.get("rationale") for a in given}
        if case_id in crashes:
            has_facts.pop(case_id)
            problems.append(f"{case_id}: no summary, {crashes[case_id]}")
            continue
        for name in ["grounded", "votes"] + ["key_facts", "supported"] * has_facts.pop(case_id):
            value = scores.get(name, {}).get("value")
            # A crash is reported as a crash, not averaged in as a bad summary.
            if value is None:
                error = scores.get(name, scores.get("judge", {})).get("error", {})
                problems.append(f"{case_id}: no score for {name}, {error.get('error_message')}")
                continue
            values[name].append(float(value))
            if value < 1:
                notes.append(f"{case_id}: {name} is {value:.2f}. {reasons.get(name) or ''}")
    problems += [f"{case_id}: missing from the results" for case_id in has_facts]

    means = {name: sum(v) / len(v) for name, v in values.items() if v}
    problems += [
        f"{name} is {means[name]:.2f}, below {low}"
        for name, low in MINIMUM.items()
        if name in means and means[name] < low
    ]
    return Outcome(means, problems, notes)


def report(outcome: Outcome) -> str:
    lines = ["### Plenary summary evals", "", "| Score | Result | Minimum |", "|---|---|---|"]
    for name, low in MINIMUM.items():
        mean = f"{outcome.means[name]:.2f}" if name in outcome.means else "none"
        lines.append(f"| {name} | {mean} | {low} |")
    lines += ["", *(f"- ❌ {_one_line(p)}" for p in outcome.problems)]
    lines += [f"- {_one_line(note)}" for note in outcome.notes]
    if not outcome.problems:
        lines.append("\n✅ Passed")
    return "\n".join(lines) + "\n"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def main() -> int:
    logs.start()
    tracing.start("plenary-summary-evals")
    outcome = evaluate()
    print(report(outcome))
    Path("eval-report.md").write_text(report(outcome), "utf-8")
    return 1 if outcome.problems else 0


if __name__ == "__main__":
    sys.exit(main())

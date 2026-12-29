"""Check that every feature in features.toml has code, tests and evals, and vice versa.

    uv run python -m tools.traceability

Reads the source without running it. Prints a table for the CI summary and exits with 1
when evidence is missing, or when a marker names something that isn't in features.toml.
"""

import ast
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

FEATURE_LINE = re.compile(r"^Feature: (\S+)$", re.M)

Evidence = dict[str, list[str]]


def code_features(root: Path) -> Evidence:
    found = defaultdict(list)
    for path in sorted((root / "src").rglob("*.py")):
        docstring = ast.get_docstring(ast.parse(path.read_text("utf-8"))) or ""
        for feature in FEATURE_LINE.findall(docstring):
            found[feature].append(str(path.relative_to(root)))
    return found


def covered_criteria(root: Path, folder: str) -> Evidence:
    """Find functions decorated with covers(...), as a pytest marker or an eval one."""
    found = defaultdict(list)
    for path in sorted((root / folder).rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and _name(decorator.func) == "covers":
                    for argument in decorator.args:
                        found[ast.literal_eval(argument)].append(
                            f"{path.relative_to(root)}::{node.name}"
                        )
    return found


def check(root: Path) -> tuple[str, list[str]]:
    features = tomllib.loads((root / "features.toml").read_text("utf-8"))
    code = code_features(root)
    evidence = {"test": covered_criteria(root, "tests"), "eval": covered_criteria(root, "evals")}
    problems = []
    rows = ["| Criterion | Tests | Evals |", "|---|---|---|"]
    known = set()

    for feature_id, feature in features.items():
        rows.append(f"| **{feature_id}** {feature['title']} | | |")
        if feature_id not in code:
            problems.append(f"{feature_id} has no code")
        for number, criterion in feature["criteria"].items():
            criterion_id = f"{feature_id}.{number}"
            known.add(criterion_id)
            counts = {kind: len(found.get(criterion_id, [])) for kind, found in evidence.items()}
            problems += [
                f"{criterion_id} has no {kind}"
                for kind in criterion["verified_by"]
                if not counts[kind]
            ]
            cells = " | ".join(str(counts[kind] or "") for kind in ("test", "eval"))
            rows.append(f"| {criterion_id} {criterion['text']} | {cells} |")

    for feature_id in code.keys() - features.keys():
        problems.append(f"{code[feature_id][0]} names unknown feature {feature_id}")
    for found in evidence.values():
        for criterion_id in found.keys() - known:
            problems.append(f"{found[criterion_id][0]} names unknown criterion {criterion_id}")
    return "\n".join(rows), sorted(problems)


def _name(node: ast.expr) -> str:
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def main() -> int:
    table, problems = check(Path(__file__).parent.parent)
    print("### Feature traceability\n")
    print(table + "\n")
    print("\n".join(f"- ❌ {problem}" for problem in problems) or "✅ Every criterion has evidence")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

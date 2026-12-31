from pathlib import Path

import pytest

from tools.traceability import check

FEATURES = """
[ABC-001]
title = "A feature"
[ABC-001.criteria.1]
text = "It works"
verified_by = ["test", "eval"]
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    files = {
        "features.toml": FEATURES,
        "src/app.py": '"""An app.\n\nFeature: ABC-001\n"""',
        "tests/test_app.py": '@pytest.mark.covers("ABC-001.1")\ndef test_app(): ...',
        "evals/scorers.py": '@covers("ABC-001.1")\n@scorer\ndef good(): ...',
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    return tmp_path


def test_complete_feature_passes(repo):
    table, problems = check(repo)
    assert problems == []
    assert "| ABC-001.1 It works | 1 | 1 |" in table


@pytest.mark.parametrize(
    ("file", "problem"),
    [
        ("src/app.py", "ABC-001 has no code"),
        ("tests/test_app.py", "ABC-001.1 has no test"),
        ("evals/scorers.py", "ABC-001.1 has no eval"),
    ],
)
def test_missing_evidence_fails(repo, file, problem):
    (repo / file).write_text("")
    assert check(repo)[1] == [problem]


def test_unknown_ids_fail(repo):
    (repo / "tests/test_more.py").write_text('@pytest.mark.covers("ABC-009.1")\ndef test_x(): ...')
    assert check(repo)[1] == ["tests/test_more.py::test_x names unknown criterion ABC-009.1"]


def test_this_repository_is_traceable():
    assert check(Path(__file__).parent.parent)[1] == []

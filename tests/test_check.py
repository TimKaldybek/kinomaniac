"""Тесты набора запросов, check.py и show.py: без сети и без ключа."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import check
import show
from test_pick import FILMS, Stub, answer, completion

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def temporary_journal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


# ---------- набор запросов ----------

def test_query_set_is_valid():
    queries = load("queries.json")
    known = {f["id"] for f in load("films.json")}
    texts = [q["query"] for q in queries]

    assert len(queries) >= 30
    assert not [(a, b) for a in texts for b in texts if a is not b and a in b]
    for q in queries:
        expect = q["expect"]
        assert expect and set(expect) <= {"must", "forbid", "no_match"}, q
        listed = expect.get("must", []) + expect.get("forbid", [])
        assert set(listed) <= known, q
        assert not set(expect.get("must", [])) & set(expect.get("forbid", [])), q
        assert not (expect.get("no_match") and listed), q


# ---------- правило «запрос пройден» ----------

@pytest.mark.parametrize(
    "expect, outcome, ids, result",
    [
        ({"must": ["a", "b"]}, "ok", ["b", "z"], True),
        ({"must": ["a"]}, "ok", ["z"], False),
        ({"must": ["a"]}, "no_match", [], False),
        ({"forbid": ["x"]}, "ok", ["z"], True),
        ({"forbid": ["x"]}, "ok", ["z", "x"], False),
        ({"forbid": ["x"]}, "no_match", [], False),
        ({"must": ["a"], "forbid": ["x"]}, "ok", ["a", "x"], False),
        ({"no_match": True}, "no_match", [], True),
        ({"no_match": True}, "ok", ["a"], False),
        ({"no_match": True}, "invalid", [], False),
        ({"no_match": True}, "error_503", [], False),
    ],
)
def test_passed(expect, outcome, ids, result):
    assert check.passed(expect, outcome, ids) is result


# ---------- прогон набора ----------

QUERIES = [
    {"query": "первый", "expect": {"must": ["t-1"]}},
    {"query": "второй", "expect": {"no_match": True}},
]


def test_run_collects_outcomes_and_hides_film_output(capsys):
    results = check.run_set(Stub(completion(answer("t-1"))), "gpt-6-luna", QUERIES, FILMS)

    assert [(r["outcome"], r["passed"]) for r in results] == [("ok", True), ("ok", False)]
    assert FILMS[0]["description"] not in capsys.readouterr().out


def test_run_counts_alien_ids_and_violations():
    alien = check.run_set(Stub(completion(answer("t-99"))), "gpt-6-luna", QUERIES[:1], FILMS)
    assert alien[0]["rejected"] == ["t-99"]

    stub = Stub(completion(answer("t-1")), filters={"max_minutes": 1})
    assert check.run_set(stub, "gpt-6-luna", QUERIES[:1], FILMS)[0]["rejected"] == []

    films = FILMS + [{**FILMS[0], "id": "t-long", "minutes": 200}]
    stub = Stub(completion(answer("t-long")), filters={"max_minutes": 100})
    broken = check.run_set(stub, "gpt-6-luna", QUERIES[:1], films)
    assert broken[0]["violations"][0]["film_id"] == "t-long"


def test_run_marks_requests_that_failed_on_filters():
    stub = Stub(completion(answer("t-1")), filters=completion())
    result = check.run_set(stub, "gpt-6-luna", QUERIES[:1], FILMS)[0]
    assert result["outcome"] == "invalid"
    assert result["failed_step"] == "filters"


def test_report_shows_numbers(capsys):
    results = check.run_set(Stub(completion(answer("t-1"))), "gpt-6-luna", QUERIES, FILMS)
    check.report(results)

    printed = capsys.readouterr().out
    assert "ok 2, no_match 0, invalid 0" in printed
    assert "Чужих id: 0" in printed
    assert "Нарушений условий: 0" in printed
    assert "Пройдено: 1 из 2 (50%)" in printed
    assert "второй" in printed


# ---------- show.py ----------

def row(request_id, step, outcome="ok", model="m", **extra):
    return {"request_id": request_id, "step": step, "model": model, "request": "q",
            "outcome": outcome, "seconds": 1.0, "usd": 0.001,
            "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                      "prompt_tokens_details": {"cached_tokens": 40}}, **extra}


def test_summary_counts_requests_not_only_calls():
    empty = row("b", "choice", "no_match", called=False)
    del empty["usage"], empty["usd"]
    rows = [row("a", "filters"), row("a", "choice", "invalid", rejected=["x"]),
            row("b", "filters"), empty,
            row("c", "filters", "error_503"),
            row("d", "choice", model="other",
                violations=[{"film_id": "f", "fields": ["year_to"]}])]

    first = show.summarize(rows)["m"]
    assert first["requests"] == 3
    assert first["calls"] == 4
    assert first["outcomes"] == {"invalid": 1, "no_match": 1, "error_503": 1}
    assert first["rejected"] == 1
    assert (first["prompt"], first["cached"], first["completion"]) == (400, 160, 40)
    assert first["usd"] == pytest.approx(0.004)
    assert first["seconds"] == pytest.approx(5.0)
    assert show.summarize(rows)["other"]["violations"] == 1


def test_show_survives_missing_and_broken_journal(tmp_path, capsys):
    assert show.read_journal(tmp_path / "none.jsonl") == []
    path = tmp_path / "j.jsonl"
    path.write_text(json.dumps(row("a", "choice")) + "\nне json\n", encoding="utf-8")
    assert len(show.read_journal(path)) == 1
    assert "пропущена" in capsys.readouterr().out

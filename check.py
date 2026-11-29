"""Прогон всего queries.json: исходы, чужие id, нарушения и пройденные запросы."""

import argparse
import contextlib
import io
import json
from collections import Counter

from dotenv import load_dotenv

import kino
from show import read_journal


def passed(expect, outcome, ids):
    """Пройден: ожидаемый исход, есть хотя бы один из must и нет ни одного из forbid."""
    if expect.get("no_match"):
        return outcome == "no_match"
    must = set(expect.get("must", []))
    return (outcome == "ok"
            and (not must or bool(must & set(ids)))
            and not set(expect.get("forbid", [])) & set(ids))


def run_set(client, model, queries, films):
    """Один прогон набора. Подробности каждого запроса берутся из новых строк журнала."""
    results = []
    for number, item in enumerate(queries, 1):
        before = len(read_journal(kino.JOURNAL))
        with contextlib.redirect_stdout(io.StringIO()):  # фильмы здесь не нужны
            outcome, ids = kino.pick(client, model, item["query"], films)
        rows = read_journal(kino.JOURNAL)[before:]
        results.append({
            "query": item["query"],
            "expect": item.get("expect"),
            "outcome": outcome,
            "ids": ids,
            "passed": passed(item["expect"], outcome, ids) if item.get("expect") else None,
            "rejected": [i for row in rows for i in row.get("rejected") or []],
            "violations": [v for row in rows for v in row.get("violations") or []],
            "failed_step": None if rows[-1]["step"] == "choice" else rows[-1]["step"],
        })
        print(f"\r{number}/{len(queries)}", end="", flush=True)
    print("\r", end="")
    return results


def report(results):
    for r in results:
        if r["passed"] is False:
            print(f"НЕ ПРОЙДЕН: {r['query']}")
            print(f"  ожидалось {json.dumps(r['expect'], ensure_ascii=False)}")
            print(f"  получено {r['outcome']} {r['ids']}")
    outcomes = Counter(r["outcome"] for r in results)
    names = ["ok", "no_match", "invalid"] + sorted(set(outcomes) - {"ok", "no_match", "invalid"})
    print("Исходы: " + ", ".join(f"{name} {outcomes[name]}" for name in names))
    print(f"Чужих id: {sum(len(r['rejected']) for r in results)} (пойманы проверкой)")
    print(f"Нарушений условий: {sum(len(r['violations']) for r in results)} "
          "(пойманы проверкой)")
    checked = [r for r in results if r["passed"] is not None]
    if checked:
        good = sum(r["passed"] for r in checked)
        print(f"Пройдено: {good} из {len(checked)} ({good / len(checked):.0%})")
    for r in results:
        if r["failed_step"]:
            print(f"Сбой на шаге {r['failed_step']}, запрос нужно прогнать заново: {r['query']}")


def main():
    parser = argparse.ArgumentParser(description="Прогон queries.json")
    parser.add_argument("--model", choices=kino.MODELS, default=kino.DEFAULT_MODEL)
    parser.add_argument("--runs", type=int, default=1, help="сколько раз прогнать набор")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs должно быть не меньше 1")

    load_dotenv(kino.ROOT / ".env")
    films = json.loads((kino.ROOT / "films.json").read_text(encoding="utf-8"))
    queries = json.loads((kino.ROOT / "queries.json").read_text(encoding="utf-8"))
    client = kino.make_client(args.model)

    everything = []
    for run in range(1, args.runs + 1):
        print(f"\n=== {args.model}, прогон {run} из {args.runs}, запросов {len(queries)}")
        results = run_set(client, args.model, queries, films)
        report(results)
        everything += results
    if args.runs > 1:
        good = sum(r["passed"] is True for r in everything)
        total = sum(r["passed"] is not None for r in everything)
        print(f"\n=== Все прогоны: пройдено {good} из {total} ({good / total:.0%})")


if __name__ == "__main__":
    main()

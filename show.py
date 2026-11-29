"""Сводка по журналу calls.jsonl: запросы, вызовы, исходы, токены, время и цена."""

import argparse
import json
from collections import Counter
from pathlib import Path


def read_journal(path):
    """Строки журнала. Нет файла: пустой список; битая строка пропускается."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"Строка {number} пропущена: это не JSON")
    return rows


def summarize(rows):
    """Числа по каждой модели. Запрос это все строки с одним request_id."""
    result = {}
    for model in dict.fromkeys(row["model"] for row in rows):
        own = [row for row in rows if row["model"] == model]
        # Исход запроса: исход его последней строки.
        last = {row.get("request_id", n): row["outcome"] for n, row in enumerate(own)}
        usage = [row["usage"] for row in own if row.get("usage")]
        result[model] = {
            "requests": len(last),
            "calls": sum(row.get("called", True) for row in own),
            "outcomes": dict(Counter(last.values())),
            "rejected": sum(len(row.get("rejected") or []) for row in own),
            "violations": sum(len(row.get("violations") or []) for row in own),
            "prompt": sum(u.get("prompt_tokens") or 0 for u in usage),
            "cached": sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                          for u in usage),
            "completion": sum(u.get("completion_tokens") or 0 for u in usage),
            "seconds": sum(row.get("seconds") or 0 for row in own),
            "usd": sum(row.get("usd") or 0 for row in own),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Сводка по журналу вызовов")
    parser.add_argument("journal", nargs="?", default="calls.jsonl")
    args = parser.parse_args()

    rows = read_journal(args.journal)
    if not rows:
        print("Журнал пуст или не найден:", args.journal)
        return
    print(f"Строк в журнале: {len(rows)}")
    for model, s in summarize(rows).items():
        outcomes = ", ".join(f"{name} {count}" for name, count in s["outcomes"].items())
        print(f"\n{model}")
        print(f"  запросов {s['requests']}, вызовов модели {s['calls']}")
        print(f"  исходы запросов: {outcomes}")
        print(f"  чужих id {s['rejected']}, нарушений условий {s['violations']}")
        print(f"  токены: вход {s['prompt']} (из кэша {s['cached']}), "
              f"выход {s['completion']}")
        print(f"  секунды: всего {s['seconds']:.1f}, "
              f"на запрос {s['seconds'] / s['requests']:.1f}")
        print(f"  цена: ${s['usd']:.5f}, на запрос ${s['usd'] / s['requests']:.6f}")
    print(f"\nИтого: ${sum(row.get('usd') or 0 for row in rows):.5f}")


if __name__ == "__main__":
    main()

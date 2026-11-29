"""Build films.json and the Kazakhstan subset from Wikidata and curated plots."""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "raw" / "catalog.json"
ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA = "https://www.wikidata.org/wiki/"
MINUTE = "Q7727"
LANGUAGE_VARIANTS = {"американский вариант английского языка": "английский"}

# Map Wikidata genres and subgenres to the vocabulary used by the filters.
# Narrow tags with no direct equivalent in this vocabulary are omitted.
GENRES = {
    "Q1054574": ("мелодрама",),
    "Q109629396": ("ужасы",),
    "Q109733304": ("триллер",),
    "Q113485322": ("криминал", "драма"),
    "Q116456802": ("военный", "драма"),
    "Q116514801": ("исторический", "драма"),
    "Q118612349": ("комедия", "мелодрама"),
    "Q130232": ("драма",),
    "Q1361932": ("семейный",),
    "Q157394": ("фэнтези",),
    "Q157443": ("комедия",),
    "Q17013749": ("исторический",),
    "Q172980": ("вестерн",),
    "Q1788980": ("криминал", "комедия"),
    "Q188473": ("боевик",),
    "Q1919632": ("мелодрама",),
    "Q192881": ("драма", "комедия"),
    "Q19367312": ("криминал", "триллер"),
    "Q200092": ("ужасы",),
    "Q202866": ("анимация",),
    "Q20650540": ("анимация",),
    "Q20656232": ("фантастика", "боевик"),
    "Q2143665": ("детский",),
    "Q2484376": ("триллер",),
    "Q25533274": ("детектив",),
    "Q2678111": ("комедия", "боевик"),
    "Q319221": ("приключения",),
    "Q326439": ("фэнтези",),
    "Q3634883": ("мистика",),
    "Q369747": ("военный",),
    "Q3990883": ("боевик", "триллер"),
    "Q4686573": ("приключения", "фантастика"),
    "Q471839": ("фантастика",),
    "Q491158": ("вестерн",),
    "Q5778924": ("комедия",),
    "Q580850": ("триллер",),
    "Q622370": ("драма",),
    "Q622548": ("комедия",),
    "Q63214877": ("драма",),
    "Q645928": ("биография",),
    "Q7168625": ("исторический", "драма"),
    "Q725757": ("фантастика",),
    "Q7444356": ("криминал",),
    "Q761469": ("комедия", "фантастика"),
    "Q78528852": ("вестерн",),
    "Q842256": ("музыкальный",),
    "Q859369": ("комедия", "драма"),
    "Q959790": ("криминал",),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def entity_id(uri):
    return uri.rsplit("/", 1)[-1]


def fetch_rows(qids):
    template = Path(__file__).with_name("catalog.rq").read_text(encoding="utf-8")
    query = template.replace("__FILMS__", " ".join(f"wd:{qid}" for qid in qids))
    response = subprocess.check_output(
        [
            "curl", "-L", "--fail", "-sS", "--max-time", "55", "--get",
            "--data-urlencode", f"query={query}",
            "-H", "Accept: application/sparql-results+json",
            "-A", "KinomanyakCourseCatalog/1.0 (educational film metadata)",
            ENDPOINT,
        ]
    )
    return json.loads(response)


def group_rows(response):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in response["results"]["bindings"]:
        qid = entity_id(row["film"]["value"])
        grouped[qid][row["field"]["value"]].append(row)
    return grouped


def russian_labels(rows, field):
    labels = set()
    for row in rows:
        if "label" not in row:
            raise ValueError(f"нет русской метки для {field}: {row['value']['value']}")
        labels.add(row["label"]["value"])
    return labels


def normalize_minutes(fields, fallback):
    durations = [
        int(row["value"]["value"])
        for row in fields["minutes"]
        if entity_id(row["unit"]["value"]) == MINUTE
    ]
    if durations:
        return min(durations)

    entry = fallback.get("minutes")
    if entry and entry.get("source", "").startswith("https://"):
        match = re.fullmatch(r"([1-9][0-9]*) min", entry["value"])
        if match:
            return int(match[1])
    raise ValueError("нет продолжительности в минутах с подтверждённым источником")


def choose_title(film_id, fields):
    """Kazakh films get the Kazakh label, all others the Russian one."""
    field = "title_kk" if film_id.startswith("kz-") else "title"
    # Some labels carry a disambiguation suffix that is not part of the title.
    return fields[field][0]["value"]["value"].removesuffix(" (фильм)")


def build_film(seed, film_id, fields, fallback):
    language_labels = russian_labels(fields["languages"], "языка")
    film = {
        "id": film_id,
        "title": choose_title(film_id, fields),
        "year": min(int(row["value"]["value"][:4]) for row in fields["year"]),
        "minutes": normalize_minutes(fields, fallback),
        "genres": sorted({
            genre
            for row in fields["genres"]
            for genre in GENRES.get(entity_id(row["value"]["value"]), ())
        }),
        "countries": sorted(russian_labels(fields["countries"], "страны")),
        "languages": sorted({
            LANGUAGE_VARIANTS.get(label, label.removesuffix(" язык").lower())
            for label in language_labels
        }),
        "description": seed["description"],
        "source": WIKIDATA + seed["qid"],
    }
    if any(not value for value in film.values()):
        raise ValueError("пустое обязательное поле")
    if seed["plot_source"] not in {row["value"]["value"] for row in fields["article"]}:
        raise ValueError("источник сюжета отсутствует среди ссылок Wikidata")
    return film


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="fetch a new Wikidata snapshot")
    args = parser.parse_args()

    groups = read_json(DATA / "catalog_films.json")
    qids = [seed["qid"] for seeds in groups.values() for seed in seeds]
    if len(qids) != len(set(qids)) or any(not re.fullmatch(r"Q[1-9][0-9]*", qid) for qid in qids):
        parser.error("список должен содержать только уникальные идентификаторы Wikidata")

    fetch = args.refresh or not CACHE.exists()
    snapshot = fetch_rows(qids) if fetch else read_json(CACHE)
    grouped = group_rows(snapshot)
    fallback = read_json(DATA / "sources.json")

    results = {}
    for prefix, seeds in groups.items():
        width = 2 if prefix == "kz" else 3
        films = []
        for number, seed in enumerate(seeds, start=1):
            qid = seed["qid"]
            try:
                films.append(
                    build_film(seed, f"{prefix}-{number:0{width}d}", grouped[qid], fallback.get(qid, {}))
                )
            except (IndexError, KeyError, ValueError) as error:
                parser.exit(1, f"{qid}: {error}\n")
        results[prefix] = films

    kazakh = results["kz"]
    all_films = kazakh + results["f"]
    if not (
        40 <= len(all_films) <= 60
        and len(kazakh) >= 5
        and all("Казахстан" in film["countries"] for film in kazakh)
    ):
        parser.exit(1, "каталог не соответствует требованиям по числу фильмов и странам\n")

    if fetch:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        write_json(CACHE, snapshot)
    write_json(DATA / "films_kz.json", kazakh)
    write_json(ROOT / "films.json", all_films)
    print(f"films.json: {len(all_films)}, data/films_kz.json: {len(kazakh)}")


if __name__ == "__main__":
    main()

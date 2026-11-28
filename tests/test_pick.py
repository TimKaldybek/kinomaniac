"""Тесты pick с заглушкой вместо клиента OpenAI: без сети и без ключа."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest
from openai.types import CompletionUsage

try:
    import httpx2 as httpx
except ImportError:
    import httpx

import kino

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-6-luna"
QUERY = "что-нибудь доброе, но не комедия"
REQUEST = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")


def film(film_id, title):
    return {
        "id": film_id,
        "title": title,
        "year": 2001,
        "minutes": 95,
        "genres": ["драма"],
        "countries": ["Казахстан"],
        "languages": ["казахский"],
        "description": f"Описание фильма «{title}».",
    }


# Выдуманный каталог: pick обязана работать с тем, что получила.
FILMS = [film(f"t-{n}", f"Пробный фильм {n}") for n in range(1, 6)]


def answer(*ids, status="ok"):
    return kino.Choice(
        status=status,
        reason="причина",
        picks=[kino.Pick(film_id=i, why=f"подходит {i}") for i in ids],
    )


def completion(parsed=None, refusal=None):
    usage = CompletionUsage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class Stub:
    """Отвечает на оба вызова: разбор фильтров и выбор. Ответ или ошибка задаются."""

    def __init__(self, result=None, filters=None):
        self.result = result
        self.filters = filters or {}  # словарь полей Filters, исключение или готовый ответ
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        schema = kwargs["response_format"]
        if schema is kino.Choice:
            answer_ = self.result
        elif isinstance(self.filters, dict):
            answer_ = completion(schema.model_validate(self.filters))
        else:
            answer_ = self.filters
        if isinstance(answer_, Exception):
            raise answer_
        return answer_

    def choice_calls(self):
        return [c for c in self.calls if c["response_format"] is kino.Choice]


@pytest.fixture(autouse=True)
def temporary_journal(tmp_path, monkeypatch):
    """Тесты не должны писать в настоящий calls.jsonl."""
    monkeypatch.chdir(tmp_path)


def rows():
    text = Path("calls.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def run(result, films=FILMS, query=QUERY, model=MODEL):
    return kino.pick(Stub(result), model, query, films)


# ---------- верный ответ ----------

def test_ok_returns_ids_in_model_order_and_prints_catalog_data(capsys):
    assert run(completion(answer("t-3", "t-1"))) == ("ok", ["t-3", "t-1"])

    printed = capsys.readouterr().out
    for chosen in (FILMS[2], FILMS[0]):
        assert chosen["title"] in printed
        assert str(chosen["year"]) in printed
        assert f"{chosen['minutes']} мин" in printed
        assert chosen["description"] in printed
    assert "подходит t-3" in printed
    assert FILMS[1]["title"] not in printed


def test_three_films_are_allowed():
    assert run(completion(answer("t-1", "t-2", "t-3")))[0] == "ok"


def test_integer_ids_keep_their_type():
    films = [film(1, "Первый"), film(2, "Второй")]
    assert run(completion(answer("2")), films=films) == ("ok", [2])


# ---------- проверки кодом ----------

@pytest.mark.parametrize(
    "ids",
    [
        ("t-1", "t-99"),                  # чужой id
        ("t-1", "t-1"),                   # повтор
        ("t-1", "t-2", "t-3", "t-4"),     # больше трёх
        (),                               # ok без фильмов
    ],
    ids=["alien", "repeat", "four", "empty"],
)
def test_bad_answer_is_invalid_and_shows_nothing(ids, capsys):
    assert run(completion(answer(*ids))) == ("invalid", [])

    printed = capsys.readouterr().out
    assert not any(f["title"] in printed for f in FILMS)
    assert rows()[-1]["outcome"] == "invalid"


def test_alien_id_is_written_to_journal():
    run(completion(answer("t-1", "t-99")))
    assert rows()[-1]["rejected"] == ["t-99"]


@pytest.mark.parametrize("ids", [(), ("t-1",)], ids=["empty", "with_picks"])
def test_no_match_shows_nothing(ids, capsys):
    assert run(completion(answer(*ids, status="no_match"))) == ("no_match", [])
    assert FILMS[0]["title"] not in capsys.readouterr().out


# ---------- ошибки ----------

def validation_error():
    try:
        kino.Choice.model_validate({})
    except ValueError as error:
        return error


def status_error(code):
    response = httpx.Response(code, request=REQUEST)
    return openai.APIStatusError("ошибка", response=response, body=None)


@pytest.mark.parametrize(
    "result, outcome",
    [
        (openai.APIConnectionError(request=REQUEST), "no_connection"),
        (openai.APITimeoutError(request=REQUEST), "no_connection"),
        (status_error(503), "error_503"),
        (status_error(401), "error_401"),
        (openai.LengthFinishReasonError(completion=completion()), "length"),
        (openai.ContentFilterFinishReasonError(), "refusal"),
        (completion(refusal="Не могу."), "refusal"),
        (completion(), "invalid"),
        (validation_error(), "invalid"),
    ],
    ids=["connection", "timeout", "503", "401", "length", "content_filter",
         "refusal", "empty_parsed", "validation"],
)
def test_failures_do_not_crash(result, outcome):
    assert run(result) == (outcome, [])
    assert rows()[-1]["outcome"] == outcome


# ---------- промпт ----------

def test_call_sends_tagged_catalog_and_query():
    client = Stub(completion(answer("t-1")))
    kino.pick(client, "some-model", QUERY, FILMS)

    sent = client.choice_calls()[0]
    system, user = (m["content"] for m in sent["messages"])
    assert sent["model"] == "some-model"
    assert sent["response_format"] is kino.Choice
    assert f"<каталог>{json.dumps(FILMS, ensure_ascii=False)}</каталог>" in user
    assert f"<запрос>{QUERY}</запрос>" in user
    assert "данные" in system


def test_instructions_contain_no_real_titles():
    films = json.loads((ROOT / "films.json").read_text(encoding="utf-8"))
    leaked = [
        f["title"] for f in films
        if re.search(rf"(?<!\w){re.escape(f['title'])}(?!\w)", kino.INSTRUCTIONS)
    ]
    assert leaked == []


def test_unknown_model_gets_no_extra_parameters():
    client = Stub(completion(answer("t-1")))
    kino.pick(client, "some-model", QUERY, FILMS)
    for sent in client.calls:
        assert "reasoning_effort" not in sent
        assert "prompt_cache_options" not in sent
    assert "usd" not in rows()[-1]


def test_cache_breakpoint_stands_between_catalog_and_query():
    client = Stub(completion(answer("t-1")))
    kino.pick(client, "gpt-6-luna", QUERY, FILMS)

    sent = client.choice_calls()[0]
    catalog, query = sent["messages"][1]["content"]
    assert catalog["text"].startswith("<каталог>")
    assert catalog["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert query["text"] == f"<запрос>{QUERY}</запрос>"
    assert "prompt_cache_breakpoint" not in query
    assert sent["prompt_cache_options"] == {"mode": "explicit"}


def test_model_without_breakpoints_gets_plain_text():
    client = Stub(completion(answer("t-1")))
    kino.pick(client, "gpt-5.4-nano", QUERY, FILMS)

    sent = client.choice_calls()[0]
    assert isinstance(sent["messages"][1]["content"], str)
    assert "prompt_cache_options" not in sent


# ---------- цена ----------

@pytest.mark.parametrize(
    "details, tokens",
    [
        (None, (1000, 0, 0)),
        ({"cached_tokens": 0, "cache_write_tokens": 900}, (100, 900, 0)),
        ({"cached_tokens": 900, "cache_write_tokens": 0}, (100, 0, 900)),
    ],
    ids=["no_details", "cache_write", "cache_read"],
)
def test_price_depends_on_cache(details, tokens):
    usage = CompletionUsage.model_validate({
        "prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
        "prompt_tokens_details": details,
    })
    price = kino.MODELS["gpt-6-luna"].price
    plain, written, read = tokens
    expected = (plain * price.input + written * price.cache_write
                + read * price.cached + 100 * price.output) / 1e6
    assert kino.cost("gpt-6-luna", usage) == pytest.approx(expected)


# ---------- журнал ----------

def test_journal_has_two_rows_per_request_with_usage_and_price():
    run(completion(answer("t-1")))
    run(completion(answer(status="no_match")))

    first, second, third, fourth = rows()
    assert [r["step"] for r in rows()] == ["filters", "choice"] * 2
    assert first["request_id"] == second["request_id"] != third["request_id"]
    assert third["request_id"] == fourth["request_id"]
    price = kino.MODELS[MODEL].price
    for row in (first, second):
        assert row["model"] == MODEL
        assert row["outcome"] == "ok"
        assert f"<запрос>{QUERY}</запрос>" in row["request"]
        assert row["usage"]["prompt_tokens"] == 1000
        assert row["usd"] == pytest.approx((1000 * price.input + 100 * price.output) / 1e6)
        assert {"time", "seconds"} <= set(row)
    assert "t-5" in second["request"]
    assert FILMS[0]["description"] not in second["request"]


# ---------- фильтры (Rare) ----------

MIXED = [
    {**film("short", "Короткий"), "minutes": 80, "year": 1999,
     "genres": ["драма"], "languages": ["казахский"]},
    {**film("long", "Длинный"), "minutes": 150, "year": 2015,
     "genres": ["драма", "комедия"], "languages": ["русский", "английский"]},
    {**film("mid", "Средний"), "minutes": 90, "year": 2010,
     "genres": ["комедия"], "languages": ["русский"]},
]


def test_filters_have_defaults_and_use_catalog_words():
    assert all(value is None for value in kino.Filters().model_dump().values())
    schema = kino.filters_schema(MIXED)
    assert schema.model_validate({"languages": ["казахский"], "must_genres": ["драма"]})
    for wrong in ({"languages": ["kazakh"]}, {"exclude_genres": ["ужасы"]}):
        with pytest.raises(ValueError):
            schema.model_validate(wrong)


@pytest.mark.parametrize(
    "conditions, expected",
    [
        ({}, ["short", "long", "mid"]),
        ({"languages": [], "must_genres": [], "exclude_genres": []}, ["short", "long", "mid"]),
        ({"max_minutes": 90}, ["short", "mid"]),
        ({"year_from": 2010}, ["long", "mid"]),
        ({"year_to": 2010}, ["short", "mid"]),
        ({"languages": ["казахский", "английский"]}, ["short", "long"]),
        ({"must_genres": ["драма", "комедия"]}, ["long"]),
        ({"exclude_genres": ["комедия"]}, ["short"]),
        ({"max_minutes": 100, "exclude_genres": ["драма"]}, ["mid"]),
    ],
    ids=["none", "empty_lists", "minutes", "year_from", "year_to", "any_language",
         "all_genres", "excluded", "combined"],
)
def test_code_selects_films(conditions, expected):
    filters = kino.Filters.model_validate(conditions)
    assert [f["id"] for f in MIXED if not kino.violations(f, filters)] == expected


def test_choice_prompt_contains_only_selected_films():
    client = Stub(completion(answer("short")), filters={"max_minutes": 90})
    assert kino.pick(client, MODEL, QUERY, MIXED) == ("ok", ["short"])

    prompt = str(client.choice_calls()[0]["messages"][1]["content"])
    assert "Короткий" in prompt and "Средний" in prompt
    assert "Длинный" not in prompt
    assert rows()[0]["filters"] == {"max_minutes": 90}
    assert "long" not in rows()[1]["request"]


def test_filter_call_sends_catalog_words_but_no_films():
    client = Stub(completion(answer("short")))
    kino.pick(client, MODEL, QUERY, MIXED)

    system, user = (m["content"] for m in client.calls[0]["messages"])
    assert "данные" in system
    text = "\n".join(block["text"] for block in user)
    assert "казахский" in text and "комедия" in text
    assert f"<запрос>{QUERY}</запрос>" in text
    assert "Короткий" not in text


def test_chosen_film_that_breaks_filters_is_not_shown(capsys):
    client = Stub(completion(answer("short", "long")), filters={"max_minutes": 90})
    assert kino.pick(client, MODEL, QUERY, MIXED) == ("invalid", [])

    assert "Длинный" not in capsys.readouterr().out
    assert rows()[-1]["violations"] == [{"film_id": "long", "fields": ["max_minutes"]}]
    assert "rejected" not in rows()[-1]


def test_nothing_selected_means_no_second_call():
    client = Stub(filters={"max_minutes": 10})
    assert kino.pick(client, MODEL, QUERY, MIXED) == ("no_match", [])

    assert len(client.calls) == 1
    last = rows()[-1]
    assert (last["step"], last["outcome"], last["called"]) == ("choice", "no_match", False)
    assert "usage" not in last


@pytest.mark.parametrize(
    "failure, outcome",
    [
        (openai.APIConnectionError(request=REQUEST), "no_connection"),
        (status_error(503), "error_503"),
        (completion(refusal="Не могу."), "refusal"),
        (completion(), "invalid"),
    ],
    ids=["connection", "503", "refusal", "empty"],
)
def test_failed_filter_call_stops_the_request(failure, outcome):
    client = Stub(completion(answer("t-1")), filters=failure)
    assert kino.pick(client, MODEL, QUERY, FILMS) == (outcome, [])

    assert len(client.calls) == 1
    assert [(r["step"], r["outcome"]) for r in rows()] == [("filters", outcome)]

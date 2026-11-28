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
    """Возвращает заданный ответ или бросает заданную ошибку."""

    def __init__(self, result):
        self.result = result
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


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
    kino.pick(client, MODEL, QUERY, FILMS)

    sent = client.calls[0]
    system, user = (m["content"] for m in sent["messages"])
    assert sent["model"] == MODEL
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
    assert "reasoning_effort" not in client.calls[0]
    assert "usd" not in rows()[-1]


# ---------- журнал ----------

def test_journal_row_has_request_usage_and_price():
    run(completion(answer("t-1")))
    run(completion(answer(status="no_match")))

    first, second = rows()
    assert first["model"] == MODEL
    assert first["outcome"] == "ok"
    assert f"<запрос>{QUERY}</запрос>" in first["request"]
    assert "t-5" in first["request"]
    assert FILMS[0]["description"] not in first["request"]
    assert first["usage"]["prompt_tokens"] == 1000
    price_in, price_out = kino.MODELS[MODEL].price
    assert first["usd"] == pytest.approx((1000 * price_in + 100 * price_out) / 1e6)
    assert first["request_id"] != second["request_id"]
    assert {"time", "seconds"} <= set(first)

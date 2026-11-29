"""Сравнение ответов опыта с памятью: без сети и без ключа."""

import pytest

from scripts import memory_test

EXPECTED = {"year": 2001, "minutes": 95}


@pytest.mark.parametrize(
    "answer, verdict",
    [
        ({"year": 2001, "minutes": 95}, ("match", "match")),
        ({"year": 2002, "minutes": 96}, ("differ", "differ")),
        ({"year": None, "minutes": 95}, ("unknown", "match")),
        (None, ("unknown", "unknown")),
    ],
)
def test_compare(answer, verdict):
    result = memory_test.compare(EXPECTED, answer)
    assert (result["year"], result["minutes"]) == verdict


def test_sample_has_ten_catalog_films():
    ids = memory_test.SAMPLE["kz"] + memory_test.SAMPLE["other"]
    assert len(ids) == len(set(ids)) == 10

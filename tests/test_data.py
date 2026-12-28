import pandas as pd
import pytest
from dvc.repo import Repo

from common import ROOT
from prepare import prepare
from text_cleaning import build_cleaner
from validate import validate


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "category": ["sport", "tech", "business", "politics"] * 5,
            "text": [f"The players weren't running in {i} matches" for i in range(20)],
        }
    )


def test_valid_data(make_cfg, frame):
    assert validate(frame, make_cfg().data)["valid"]


@pytest.mark.parametrize(
    "column, value, rule",
    [("category", "weather", "isin"), ("text", "   ", "text_not_blank"),
     ("text", None, "not_nullable"), ("category", None, "not_nullable")],
)
def test_broken_data_is_reported(make_cfg, frame, column, value, rule):
    frame.loc[3, column] = value
    report = validate(frame, make_cfg().data)
    assert not report["valid"]
    assert any(f["row"] == 3 and rule in f["rule"] for f in report["failures"])


@pytest.mark.parametrize(
    "normalizer, expected",
    [("lemma", "player running match"), ("stem", "player run match"),
     ("none", "players running matches")],
)
def test_cleaning(make_cfg, normalizer, expected):
    cfg = make_cfg(f"preprocessing.normalizer={normalizer}").preprocessing
    assert build_cleaner(cfg)("The players were running in matches!") == expected


def test_split_is_reproducible_and_disjoint(make_cfg, frame):
    (train, test), (_, again) = prepare(frame, make_cfg()), prepare(frame, make_cfg())
    assert len(test) == 5 and test.equals(again)
    assert not set(train["row"]) & set(test["row"])


def test_dvc_sees_the_raw_data(make_cfg):
    """A too broad .gitignore hides the pointer from DVC: push and pull then skip the data."""
    tracked = {str(out).replace("\\", "/") for out in Repo(str(ROOT)).index.outs}
    assert make_cfg().data.raw_path in tracked

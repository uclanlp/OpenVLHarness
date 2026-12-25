"""VERBOSE is a logging switch and must not change multiple-choice scores.

The production path is prefetch_answer / extract_answer_from_item / eval_vanilla
under the default exact_matching policy. Default scoring leaves VERBOSE unset.
"""
import pandas as pd
import pytest

from evaluation_kit.dataset.utils.multiple_choice import (
    eval_vanilla,
    extract_answer_from_item,
    prefetch_answer,
)
from evaluation_kit.utils.matching_util import can_infer, can_infer_option

CHOICES = {"A": "elephant", "B": "zebra", "C": "hippo", "D": "giraffe"}
PRED = "The final choice is A."
ITEM = pd.Series({
    "prediction": PRED,
    "A": "elephant",
    "B": "zebra",
    "C": "hippo",
    "D": "giraffe",
    "GT": "A",
    "question": "Which animal?",
    "answer": "A",
})


def _item():
    return ITEM.copy()


@pytest.mark.parametrize("verbose", [None, "0", "1", "", "false"])
def test_verbose_does_not_change_option_a_inference(monkeypatch, verbose):
    if verbose is None:
        monkeypatch.delenv("VERBOSE", raising=False)
    else:
        monkeypatch.setenv("VERBOSE", verbose)
    assert can_infer_option(PRED, CHOICES) == "A"
    assert can_infer(PRED, CHOICES) == "A"
    assert prefetch_answer(_item()) == "A"
    assert extract_answer_from_item(None, _item())["opt"] == "A"
    assert eval_vanilla(None, _item())["hit"] == 1


def test_default_unset_verbose_keeps_published_choice_a(monkeypatch):
    monkeypatch.delenv("VERBOSE", raising=False)
    assert can_infer(PRED, CHOICES) == "A"
    assert eval_vanilla(None, _item())["hit"] == 1


def test_verbose_logs_quantifier_warning_without_changing_the_choice(monkeypatch, caplog):
    monkeypatch.setenv("VERBOSE", "1")
    with caplog.at_level("INFO"):
        assert can_infer_option(PRED, CHOICES) == "A"
    assert "A might be a quantifier" in caplog.text


@pytest.mark.parametrize("verbose", [None, "0", "1"])
def test_verbose_does_not_change_a_non_a_choice(monkeypatch, verbose):
    if verbose is None:
        monkeypatch.delenv("VERBOSE", raising=False)
    else:
        monkeypatch.setenv("VERBOSE", verbose)
    pred = "The final choice is B."
    item = _item()
    item["prediction"] = pred
    item["GT"] = "B"
    item["answer"] = "B"
    assert can_infer(pred, CHOICES) == "B"
    assert extract_answer_from_item(None, item)["opt"] == "B"
    assert eval_vanilla(None, item)["hit"] == 1

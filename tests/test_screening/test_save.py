"""Tests for the --save file output (CSV/JSON) of the screening CLIs."""

from __future__ import annotations

import csv
import json

import pytest

from src.screening.cli import _coerce_option, save_results
from src.screening.models import ScreenResult
from src.screening.pre_gate import save_batches


def test_coerce_option_types() -> None:
    assert _coerce_option("20") == 20
    assert isinstance(_coerce_option("20"), int)
    assert _coerce_option("1.5") == 1.5
    assert _coerce_option("true") is True
    assert _coerce_option("False") is False
    assert _coerce_option("technology") == "technology"


def test_save_results_csv(tmp_path) -> None:
    path = str(tmp_path / "screens" / "drawdown.csv")
    rows = [{"ticker": "MCD", "score": 34.0, "reason": "dropped 34%"}]
    written = save_results(rows, path, "drawdown_3m")
    assert written == 1

    with open(path, newline="") as fh:
        records = list(csv.DictReader(fh))
    assert records[0]["screener"] == "drawdown_3m"
    assert records[0]["ticker"] == "MCD"
    assert float(records[0]["score"]) == 34.0
    assert records[0]["reason"] == "dropped 34%"
    assert records[0]["date"]  # stamped


def test_save_results_json(tmp_path) -> None:
    path = str(tmp_path / "screens" / "dd.json")
    rows = [{"ticker": "MCD", "score": 34.0, "reason": "dropped 34%"}]
    written = save_results(rows, path, "drawdown_3m")
    assert written == 1

    records = json.loads((tmp_path / "screens" / "dd.json").read_text())
    assert records[0]["screener"] == "drawdown_3m"
    assert records[0]["ticker"] == "MCD"
    assert records[0]["score"] == 34.0


def test_save_results_rejects_bad_extension(tmp_path) -> None:
    with pytest.raises(ValueError):
        save_results([], str(tmp_path / "out.txt"), "drawdown_3m")


def test_save_batches_csv(tmp_path) -> None:
    path = str(tmp_path / "pre_gate.csv")
    batches = {
        "beaten_value": [
            ScreenResult(ticker="AMC", passed=True, metrics={"price": 3.5}, rank_key=0.42, reason="cheap"),
            ScreenResult(ticker="GME", passed=False, metrics={}, rank_key=0.0, reason="gates failed"),
        ]
    }
    written = save_batches(batches, path, "2026-12-22")
    assert written == 1  # only passers are saved

    with open(path, newline="") as fh:
        records = list(csv.DictReader(fh))
    assert records[0]["track"] == "beaten_value"
    assert records[0]["ticker"] == "AMC"
    assert json.loads(records[0]["metrics_json"]) == {"price": 3.5}


def test_save_batches_json(tmp_path) -> None:
    path = str(tmp_path / "pre_gate.json")
    batches = {
        "credit_stress": [
            ScreenResult(ticker="DKS", passed=True, metrics={"price": 90.0}, rank_key=1.1, reason="stress"),
        ]
    }
    written = save_batches(batches, path, "2026-12-22")
    assert written == 1

    records = json.loads((tmp_path / "pre_gate.json").read_text())
    assert records[0]["track"] == "credit_stress"
    assert records[0]["metrics"] == {"price": 90.0}


def test_save_batches_rejects_bad_extension(tmp_path) -> None:
    with pytest.raises(ValueError):
        save_batches({}, str(tmp_path / "out.txt"), "2026-12-22")
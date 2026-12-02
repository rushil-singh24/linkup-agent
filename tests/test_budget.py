import pytest

import linkup_agent.exa_client as c
from linkup_agent.linkup_budget import check_linkup_budget


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setenv("EXA_ACCOUNT", "t")
    monkeypatch.setenv("EXA_CREDIT_LIMIT", "10")
    monkeypatch.setenv("EXA_HARD_STOP", "10")
    monkeypatch.setenv("EXA_WARN_FRACTION", "0.9")
    return c


def test_spent_is_per_account(ledger):
    ledger._record({"account": "t", "cost_usd": 1.5})
    ledger._record({"account": "other", "cost_usd": 50})
    assert ledger.spent() == pytest.approx(1.5)


def test_no_warning_below_90pct(ledger, capsys):
    ledger._record({"account": "t", "cost_usd": 8.0})
    ledger.check_budget("medium")  # 8.10 < 9.00
    assert "WARNING" not in capsys.readouterr().err


def test_warning_above_90pct(ledger, capsys):
    ledger._record({"account": "t", "cost_usd": 8.8})
    ledger.check_budget("medium")  # 8.90 ... still under
    assert "WARNING" not in capsys.readouterr().err
    ledger.check_budget("high")  # 9.30 > 9.00
    assert "EXA BUDGET WARNING" in capsys.readouterr().err


def test_hard_stop_at_limit(ledger):
    ledger._record({"account": "t", "cost_usd": 9.6})
    with pytest.raises(ledger.ExaBudgetExceeded):
        ledger.check_budget("high")
    ledger.check_budget("low")  # 9.625 still fits


def test_metered_effort_rejected(ledger):
    with pytest.raises(ValueError):
        ledger.run_exa_agent("q", effort="auto")


def test_linkup_warning(monkeypatch, capsys):
    monkeypatch.setenv("LINKUP_STARTING_BALANCE", "70")
    monkeypatch.setenv("LINKUP_WARN_FRACTION", "0.1")
    assert check_linkup_budget(balance=20) is False
    assert check_linkup_budget(balance=6.5) is True
    assert "LINKUP BUDGET WARNING" in capsys.readouterr().err

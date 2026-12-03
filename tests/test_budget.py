import pytest

import linkup_agent.exa_client as c
from linkup_agent.linkup_budget import check_linkup_budget


def _clear_exa_env(monkeypatch):
    import os
    for k in list(os.environ):
        if k.startswith(("EXA_API_KEY_", "EXA_ACCOUNT_", "EXA_CREDIT_LIMIT_")):
            monkeypatch.delenv(k)
    monkeypatch.setenv("EXA_API_KEY", "test-key")


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    _clear_exa_env(monkeypatch)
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


@pytest.fixture
def pool(tmp_path, monkeypatch):
    _clear_exa_env(monkeypatch)
    monkeypatch.setattr(c, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setenv("EXA_API_KEY_1", "k1")
    monkeypatch.setenv("EXA_API_KEY_2", "k2")
    monkeypatch.setenv("EXA_CREDIT_LIMIT_2", "20")
    monkeypatch.setenv("EXA_WARN_FRACTION", "0.9")
    return c


def test_rotation_moves_to_next_account_when_full(pool, capsys):
    assert [a.label for a in pool.accounts()] == ["exa-1", "exa-2"]
    assert pool.accounts()[1].limit == 20
    assert pool.pick_account("high").label == "exa-1"
    pool._record({"account": "exa-1", "cost_usd": 9.8})
    assert pool.pick_account("high").label == "exa-2"   # 9.8 + 0.5 > 10
    assert pool.pick_account("low").label == "exa-1"    # 9.825 still fits
    assert "EXA BUDGET WARNING" in capsys.readouterr().err


def test_exhausted_account_skipped_and_pool_exhaustion_raises(pool):
    pool.mark_exhausted("exa-1", "402 insufficient credits")
    assert pool.pick_account("low").label == "exa-2"
    pool._record({"account": "exa-2", "cost_usd": 19.9})
    with pytest.raises(pool.ExaBudgetExceeded):
        pool.pick_account("high")


def test_pool_warning(pool, capsys):
    pool._record({"account": "exa-1", "cost_usd": 9.0})
    pool._record({"account": "exa-2", "cost_usd": 18.0})
    pool.pick_account("low")
    assert "EXA POOL WARNING" in capsys.readouterr().err


def test_credit_error_classifier():
    assert c._is_credit_error(Exception("Error 402: insufficient credits"))
    assert not c._is_credit_error(Exception("429 rate limit exceeded"))
    assert not c._is_credit_error(Exception("500 internal error"))


def test_numbered_keys_take_precedence_over_legacy(pool, monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "legacy")
    assert [a.key for a in pool.accounts()] == ["k1", "k2"]


def test_concurrent_reservations_cannot_overdraw(tmp_path, monkeypatch):
    import threading
    from linkup_agent import exa_client as ec
    _clear_exa_env(monkeypatch)
    monkeypatch.setattr(ec, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setenv("EXA_API_KEY_1", "k1")
    monkeypatch.setenv("EXA_CREDIT_LIMIT_1", "1.0")
    monkeypatch.setenv("EXA_API_KEY_2", "k2")
    monkeypatch.setenv("EXA_CREDIT_LIMIT_2", "1.0")
    got = []

    def go():
        try:
            got.append(ec.reserve_account("high")[0].label)  # $0.50 each: 2 per account, 4 total
        except ec.ExaBudgetExceeded:
            got.append(None)
    ts = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(x for x in got if x) == ["exa-1", "exa-1", "exa-2", "exa-2"] and got.count(None) == 2
    assert ec.spent("exa-1") == 1.0


def test_reservation_settled_or_released(tmp_path, monkeypatch):
    from linkup_agent import exa_client as ec
    _clear_exa_env(monkeypatch)
    monkeypatch.setattr(ec, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setenv("EXA_API_KEY_1", "k1")
    a, rid = ec.reserve_account("medium")
    assert ec.spent("exa-1") == 0.10
    ec._record({"account": "exa-1", "reservation_id": rid, "cost_usd": 0.10})  # settled: not double counted
    assert abs(ec.spent("exa-1") - 0.10) < 1e-9
    a, rid2 = ec.reserve_account("low")
    ec.release_reservation(a, rid2)
    assert abs(ec.spent("exa-1") - 0.10) < 1e-9

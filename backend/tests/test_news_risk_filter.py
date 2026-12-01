"""News is a risk filter for Supertrend 4h entries (macro calendar + shock headlines) and is recorded per trade."""

from __future__ import annotations

from types import SimpleNamespace

from app.quant.news_risk import evaluate_news_risk

NOW = 1_800_000_000.0


def _ev(mins: int, impact: str = "HIGH", cur: str = "USD", title: str = "CPI m/m") -> SimpleNamespace:
    return SimpleNamespace(currency=cur, impact=impact, minutes_until=mins, title=title)


def test_high_impact_usd_event_blocks_around_its_time() -> None:
    assert evaluate_news_risk("ETH/USDT", "BUY", calendar=[_ev(45)], intel=None, now_ts=NOW)["block"]
    assert evaluate_news_risk("ETH/USDT", "BUY", calendar=[_ev(-20)], intel=None, now_ts=NOW)["block"]
    # outside the window, medium impact, or another currency: no block
    assert not evaluate_news_risk("ETH/USDT", "BUY", calendar=[_ev(90)], intel=None, now_ts=NOW)["block"]
    assert not evaluate_news_risk("ETH/USDT", "BUY", calendar=[_ev(10, impact="MEDIUM")], intel=None, now_ts=NOW)["block"]
    assert not evaluate_news_risk("ETH/USDT", "BUY", calendar=[_ev(10, cur="JPY")], intel=None, now_ts=NOW)["block"]


def test_missing_calendar_does_not_block_but_is_recorded() -> None:
    r = evaluate_news_risk("SOL/USDT", "SELL", calendar=None, intel=None, now_ts=NOW)
    assert not r["block"] and r["record"]["macro_calendar_available"] is False


def test_fresh_urgent_btc_headline_blocks_altcoins_too() -> None:
    btc = {"top_catalyst": {"urgency_score": 92, "sentiment": -0.8, "published_ts": NOW - 600, "title_tr": "Borsa hack"}}
    assert evaluate_news_risk("XRP/USDT", "BUY", calendar=[], intel=None, btc_intel=btc, now_ts=NOW)["block"]
    old = {"top_catalyst": {"urgency_score": 92, "sentiment": -0.8, "published_ts": NOW - 3 * 3600}}
    assert not evaluate_news_risk("XRP/USDT", "BUY", calendar=[], intel=None, btc_intel=old, now_ts=NOW)["block"]
    mild = {"top_catalyst": {"urgency_score": 92, "sentiment": -0.3, "published_ts": NOW - 600}}
    assert not evaluate_news_risk("XRP/USDT", "BUY", calendar=[], intel=None, btc_intel=mild, now_ts=NOW)["block"]


def test_shockwave_blocks_and_alignment_is_recorded() -> None:
    assert evaluate_news_risk("BTC/USDT", "SELL", calendar=[], intel={"shockwave_active": True}, now_ts=NOW)["block"]
    rec = evaluate_news_risk("BTC/USDT", "SELL", calendar=[], intel={"sentiment": -0.4, "has_data": True}, now_ts=NOW)["record"]
    assert rec["news_alignment"] == "WITH" and rec["news_has_data"] is True
    rec = evaluate_news_risk("BTC/USDT", "BUY", calendar=[], intel={"sentiment": -0.4}, now_ts=NOW)["record"]
    assert rec["news_alignment"] == "AGAINST"
    rec = evaluate_news_risk("BTC/USDT", "BUY", calendar=[], intel={"sentiment": 0.05}, now_ts=NOW)["record"]
    assert rec["news_alignment"] == "NEUTRAL"

"""Automated tests for Institutional Real-Time X (Twitter) + Macro Causality + AI Sentiment & Shockwave Intelligence."""

from __future__ import annotations

import time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import _mobile_shock_notified, app
from app.news.causality import (
    classify_credibility_tier,
    compute_decayed_weight,
    evaluate_cross_asset_causality,
    evaluate_priced_in_and_shockwave,
    merge_or_insert_cluster,
)
from app.news.impact_learner import NewsImpactLearner
from app.news.service import InstitutionalNewsIntelligenceService, news_intel_service


@pytest.mark.asyncio
async def test_jaccard_event_clustering_and_credibility_tiers(tmp_path: Path) -> None:
    learner = NewsImpactLearner(db_path=str(tmp_path / "brain_cluster.db"))
    svc = InstitutionalNewsIntelligenceService(learner=learner)
    svc._hydrated_from_db = True
    svc._refresh_attempted = True

    now_ts = 1_760_000_000.0
    # 1. Unverified TIER_3 social rumor at urgency >= 85 with corroboration_count == 1 must NOT activate shockwave
    t3_tier, t3_mult = classify_credibility_tier("RandomTraderBlog", "@random_whale_99")
    assert t3_tier == "TIER_3_SOCIAL_UNVERIFIED"
    assert t3_mult == pytest.approx(0.40)

    ev1 = await svc.ingest_raw_event(
        {
            "id": "rumor-1",
            "title": "BREAKING: Federal Reserve emergency rate cut 50bps announced amid banking stress",
            "source": "RandomTraderBlog",
            "source_handle": "@random_whale_99",
            "origin": "TREEOFALPHA",
            "published_ts": now_ts,
        },
        persist=True,
        broadcast_ws=False,
        live_prices_override={"XAUUSD": 2400.0},
    )
    assert ev1.corroboration_count == 1
    intel_unverified = await svc.get_pair_intelligence(
        "XAUUSD",
        live_price=2401.0,
        atr_val=10.0,
        rsi_val=54.0,
        now_ts=now_ts + 30.0,
    )
    assert intel_unverified["shockwave_active"] is False

    # 2. Second syndicated retweet/wire within 30 minutes with Jaccard >= 0.65 merges into SAME cluster,
    # increments corroboration_count -> 2, and upgrades tier to TIER_1_OFFICIAL_WIRE!
    ev2 = await svc.ingest_raw_event(
        {
            "id": "wire-2",
            "title": "RT @WalterBloomberg: Federal Reserve emergency rate cut 50bps announced amid banking stress!",
            "source": "𝕏 @WalterBloomberg",
            "source_handle": "@WalterBloomberg",
            "origin": "TREEOFALPHA",
            "published_ts": now_ts + 45.0,
        },
        persist=True,
        broadcast_ws=False,
        live_prices_override={"XAUUSD": 2400.5},
    )
    assert len(svc._clusters) == 1
    assert ev2.id == ev1.id
    assert ev2.corroboration_count == 2
    assert ev2.credibility_tier == "TIER_1_OFFICIAL_WIRE"

    intel_corroborated = await svc.get_pair_intelligence(
        "XAUUSD",
        live_price=2401.0,
        atr_val=10.0,
        rsi_val=54.0,
        now_ts=now_ts + 60.0,
    )
    assert intel_corroborated["shockwave_active"] is True
    assert intel_corroborated["sentiment"] > 0.4


def test_cross_asset_macro_causality_matrix() -> None:
    # 1. Hawkish Fed / Hot CPI -> Bearish XAUUSD, EURUSD, NAS100 & Bullish USDJPY, USDCAD
    hawk = evaluate_cross_asset_causality(
        "BREAKING: US CPI hotter than expected as Fed Chair Powell signals hawkish higher for longer and rising Treasury yields",
        source_name="𝕏 @Tier10k",
        source_handle="@Tier10k",
    )
    assert hawk.source_type == "X_TWEET"
    assert hawk.urgency_score >= 85
    assert hawk.symbol_impacts["XAUUSD"] < -0.5
    assert hawk.symbol_impacts["EURUSD"] < -0.4
    assert hawk.symbol_impacts["NAS100"] < -0.4
    assert hawk.symbol_impacts["USDJPY"] > 0.4
    assert hawk.symbol_impacts["USDCAD"] > 0.3
    assert "DXY" in hawk.causal_chain_tr

    # 2. Geopolitical escalation + Central bank gold buying -> Strongly Bullish XAUUSD & XAGUSD
    geo = evaluate_cross_asset_causality(
        "ALERT: Missile strike escalation in Middle East sparks central bank gold buying and safe-haven demand",
        source_name="ForexLive",
    )
    assert geo.symbol_impacts["XAUUSD"] > 0.65
    assert geo.symbol_impacts["XAGUSD"] > 0.50
    assert geo.causal_chain_tr != ""

    # 3. Spot Bitcoin ETF record net inflows -> Bullish spillover across Crypto majors
    etf = evaluate_cross_asset_causality(
        "JUST IN: SEC approves options as Spot Bitcoin ETF sees record net inflows of $1.1B led by BlackRock",
        source_name="𝕏 @WatcherGuru",
        source_handle="@WatcherGuru",
    )
    assert etf.symbol_impacts["BTC/USDT"] > 0.65
    assert etf.symbol_impacts["ETH/USDT"] > 0.45
    assert etf.symbol_impacts["SOL/USDT"] > 0.40


def test_exponential_time_decay_and_priced_in_exhaustion() -> None:
    t0 = 1_760_000_000.0
    t_25m = t0 + 25 * 60.0

    # At +25 minutes: SCALP half-life is 25m (~0.50), INTRADAY (120m) > 0.85, SWING (720m) > 0.97
    w_scalp = compute_decayed_weight(t0, now_ts=t_25m, style="SCALP")
    w_intra = compute_decayed_weight(t0, now_ts=t_25m, style="INTRADAY")
    w_swing = compute_decayed_weight(t0, now_ts=t_25m, style="SWING")
    assert w_scalp == pytest.approx(0.50, abs=0.01)
    assert w_intra > 0.85
    assert w_swing > 0.97

    # Priced-in exhaustion check: +2.1 ATR move in direction of bullish news -> priced_in = True
    pi_exhausted = evaluate_priced_in_and_shockwave(
        sentiment_for_symbol=0.82,
        urgency_score=88,
        credibility_tier="TIER_1_OFFICIAL_WIRE",
        corroboration_count=1,
        published_ts=t0,
        now_ts=t0 + 120.0,
        price_now=2421.0,
        price_at_event=2400.0,
        atr_val=10.0,
        rsi_val=68.0,
        title_tr="SON DAKİKA: Fed faiz indirimi sinyali verdi",
    )
    assert pi_exhausted["priced_in"] is True
    assert "fiyatlandı" in pi_exhausted["priced_in_note_tr"].lower()
    assert pi_exhausted["shockwave_active"] is True

    # Fresh move (+0.4 ATR, RSI 56) -> priced_in = False
    pi_fresh = evaluate_priced_in_and_shockwave(
        sentiment_for_symbol=0.82,
        urgency_score=88,
        credibility_tier="TIER_1_OFFICIAL_WIRE",
        corroboration_count=1,
        published_ts=t0,
        now_ts=t0 + 120.0,
        price_now=2404.0,
        price_at_event=2400.0,
        atr_val=10.0,
        rsi_val=56.0,
        title_tr="SON DAKİKA: Fed faiz indirimi sinyali verdi",
    )
    assert pi_fresh["priced_in"] is False


@pytest.mark.asyncio
async def test_self_learning_impact_tracker_5m_15m_60m(tmp_path: Path) -> None:
    learner = NewsImpactLearner(db_path=str(tmp_path / "brain_impact.db"))
    svc = InstitutionalNewsIntelligenceService(learner=learner)
    svc._hydrated_from_db = True
    svc._refresh_attempted = True

    t0 = 1_760_010_000.0
    # Accurate source (@Tier10k): 3 consecutive bullish alerts that move higher at +5m, +15m, +60m
    for i in range(3):
        ts_i = t0 + i * 4000.0
        c = await svc.ingest_raw_event(
            {
                "id": f"good-src-{i}",
                "title": f"BREAKING: Central bank gold buying surges to record high wave {i}",
                "source": "𝕏 @Tier10k",
                "source_handle": "@Tier10k",
                "origin": "TREEOFALPHA",
                "published_ts": ts_i,
            },
            persist=True,
            broadcast_ws=False,
            live_prices_override={"XAUUSD": 2400.0, "XAGUSD": 30.0},
        )
        assert c.urgency_score >= 60
        await learner.evaluate_pending_outcomes({"XAUUSD": 2406.0, "XAGUSD": 30.25}, now_ts=ts_i + 305.0)
        await learner.evaluate_pending_outcomes({"XAUUSD": 2412.0, "XAGUSD": 30.45}, now_ts=ts_i + 905.0)
        stats_good = await learner.evaluate_pending_outcomes({"XAUUSD": 2418.0, "XAGUSD": 30.70}, now_ts=ts_i + 3605.0)

    w_good, pct_good = learner.get_source_reliability("𝕏 @Tier10k", "@Tier10k", "TIER_1_OFFICIAL_WIRE")
    assert 1.15 <= w_good <= 1.50
    assert pct_good >= 75
    assert "@tier10k" in stats_good

    # Noisy/wrong source (@NoisyPump): predicts bullish crypto move, but BTC drops at +5m, +15m, +60m
    for j in range(4):
        ts_j = t0 + 50_000.0 + j * 4000.0
        await svc.ingest_raw_event(
            {
                "id": f"bad-src-{j}",
                "title": f"BREAKING: Spot Bitcoin ETF net inflows hit record high batch {j}",
                "source": "NoisyPump",
                "source_handle": "@NoisyPump",
                "origin": "TREEOFALPHA",
                "published_ts": ts_j,
            },
            persist=True,
            broadcast_ws=False,
            live_prices_override={"BTC/USDT": 90000.0, "ETH/USDT": 3000.0},
        )
        await learner.evaluate_pending_outcomes({"BTC/USDT": 89100.0, "ETH/USDT": 2950.0}, now_ts=ts_j + 305.0)
        await learner.evaluate_pending_outcomes({"BTC/USDT": 88800.0, "ETH/USDT": 2930.0}, now_ts=ts_j + 905.0)
        await learner.evaluate_pending_outcomes({"BTC/USDT": 88400.0, "ETH/USDT": 2910.0}, now_ts=ts_j + 3605.0)

    w_bad, pct_bad = learner.get_source_reliability("NoisyPump", "@NoisyPump", "TIER_3_SOCIAL_UNVERIFIED")
    assert 0.30 <= w_bad < 0.75
    assert pct_bad < 45
    assert w_good > w_bad


def test_settings_keep_groq_gemini_intact_and_mobile_digest_shock_dedup() -> None:
    orig_groq = settings.groq_api_key
    orig_gemini = settings.gemini_api_key
    orig_xai = settings.xai_api_key
    orig_watch = settings.custom_x_watchlist
    orig_hide_idle = settings.mobile_hide_idle_bar
    orig_shocks = settings.mobile_shock_alerts
    orig_clusters = list(news_intel_service._clusters)

    try:
        with TestClient(app) as client:
            # 1. Verify Groq & Gemini runtime keys remain 100% intact alongside optional xAI + Custom X Watchlist
            put_res = client.put(
                "/api/settings",
                json={
                    "groq_api_key": "gsk_test_intact_key",
                    "gemini_api_key": "AIza_test_intact_key",
                    "xai_api_key": "xai_test_optional_key",
                    "custom_x_watchlist": "@Tier10k, Powell, XAUUSD",
                    "mobile_hide_idle_bar": True,
                    "mobile_shock_alerts": True,
                },
            )
            assert put_res.status_code == 200
            st = put_res.json()
            assert st["groq_api_key_set"] is True
            assert st["gemini_api_key_set"] is True
            assert st["xai_api_key_set"] is True
            assert st["mobile_hide_idle_bar"] is True
            assert "@Tier10k" in st["custom_x_watchlist"]

            # 2. Inject a verified breaking X shock (urgency >= 88) and test Quantum Uzman + /api/mobile/digest
            now_ts = time.time()
            _mobile_shock_notified.clear()
            news_intel_service._hydrated_from_db = True
            news_intel_service._refresh_attempted = True
            news_intel_service._clusters = []

            import asyncio

            loop = asyncio.new_event_loop()
            try:
                shock_cluster = loop.run_until_complete(
                    news_intel_service.ingest_raw_event(
                        {
                            "id": "live-shock-xau-1",
                            "title": "BREAKING: US CPI hotter than expected, Powell signals hawkish Fed rate path",
                            "source": "𝕏 @Tier10k",
                            "source_handle": "@Tier10k",
                            "origin": "TREEOFALPHA",
                            "published_ts": now_ts - 20.0,
                        },
                        persist=False,
                        broadcast_ws=False,
                        live_prices_override={"XAUUSD": 2410.0},
                    )
                )
            finally:
                loop.close()

            assert shock_cluster.urgency_score >= 88

            # Quantum Uzman answers live X/tweet causality questions in Turkish
            uzman_res = client.post(
                "/api/assistant/command",
                json={"prompt": "Son tweetler ne diyor? Altın neden düşüyor?", "symbol": "XAUUSD", "timeframe": "5m"},
            )
            assert uzman_res.status_code == 200
            uzman_body = uzman_res.json()
            assert "reply_tr" in uzman_body and len(uzman_body["reply_tr"]) > 25
            assert "XAUUSD" in uzman_body["reply_tr"]

            # /api/mobile/digest: quiet ongoing_bar when open_count == 0 (via mobile_hide_idle_bar=True) + emits 1 deduplicated SHOCK push card
            news_intel_service._clusters = [
                c for c in news_intel_service._clusters if c.id in ("live-shock-xau-1", "live-shock-xau-2")
            ]
            dig1 = client.get(f"/api/mobile/digest?now_override_ts={now_ts}").json()
            if dig1["open_count"] == 0:
                assert dig1["ongoing_bar"]["enabled"] is False
                assert dig1["ongoing_bar"]["quiet_when_idle"] is True

            shock_cards_1 = [c for c in dig1["push_cards"] if c["kind"] == "SHOCK"]
            assert len(shock_cards_1) == 1
            shock_uid = shock_cards_1[0]["event_uid"]
            assert shock_cards_1[0]["symbol"] in shock_cluster.affected_symbols

            # Once acked by Android client, same symbol does NOT spam a second SHOCK within the 60-min cooldown!
            loop2 = asyncio.new_event_loop()
            try:
                loop2.run_until_complete(
                    news_intel_service.ingest_raw_event(
                        {
                            "id": "live-shock-xau-2",
                            "title": "BREAKING: Treasury yields jump further after hotter US PPI inflation print",
                            "source": "𝕏 @WalterBloomberg",
                            "source_handle": "@WalterBloomberg",
                            "origin": "TREEOFALPHA",
                            "published_ts": now_ts + 30.0,
                        },
                        persist=False,
                        broadcast_ws=False,
                        live_prices_override={"XAUUSD": 2405.0},
                    )
                )
            finally:
                loop2.close()

            news_intel_service._clusters = [
                c for c in news_intel_service._clusters if c.id in ("live-shock-xau-1", "live-shock-xau-2")
            ]
            dig2 = client.get(
                f"/api/mobile/digest?now_override_ts={now_ts + 60.0}&last_ack_cursor={shock_uid}"
            ).json()
            shock_cards_2 = [c for c in dig2["push_cards"] if c["kind"] == "SHOCK"]
            assert shock_cards_2 == []
    finally:
        settings.groq_api_key = orig_groq
        settings.gemini_api_key = orig_gemini
        settings.xai_api_key = orig_xai
        settings.custom_x_watchlist = orig_watch
        settings.mobile_hide_idle_bar = orig_hide_idle
        settings.mobile_shock_alerts = orig_shocks
        news_intel_service._clusters = orig_clusters
        _mobile_shock_notified.clear()

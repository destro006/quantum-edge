# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
Closed-Loop AI Failure-Pathology Analyzer & Density-Preserving Dynamic Solver (`backend/app/nova/ai_postmortem.py`).

Analyzes every failed signal (`SL_HIT`) causally (`0..i` closed candles only — zero lookahead), classifies its
exact root-cause pathology, reports structured telemetry to the AI layer (Groq -> Gemini -> Quant-Cortex-AI),
and applies **density-preserving dynamic adaptations** so accuracy rises WITHOUT choking signal volume:

  1. `TP1_GIVEBACK`       (MFE >= +0.55R before SL)  -> Activates `AI_FAST_HARVEST` (+0.80R 68% quick bank + +0.18R lock).
  2. `WICK_STOP_SWEEP`    (Fast wick SL + rebound)   -> Widens causal `SL` ATR buffer (`1.16x`) against stop-hunts.
  3. `CHOP_WHIPSAW`       (Breakout loss in low ADX) -> Hot-swaps council priority to Liquidity-Sweep & Kernel Reversion.
  4. `COUNTER_WAVE_CRUSH` (Fading active wave lost)  -> Hot-swaps council priority to Wave-Pullback & Trend Continuation.
  5. `ENGINE_DRIFT`       (2 consecutive losses)     -> Benches cold specialist & promotes top healthy reserve from 12-engine pool.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from app.nova.config_state import nova_db_path

MEAN_REV_SWEEP_ARCHETYPE: frozenset[str] = frozenset(
    {
        "SMC_LIQ_SWEEP",
        "GOLD_STOP_HUNT_WICK",
        "ORDERFLOW_DIVERGENCE_REV",
        "NADARAYA_ENV",
        "VUMANCHU_CIPHER",
        "FISHER_EXTREME",
        "MFI_PIVOT_REV",
        "ZSCORE",
        "CCI",
        "RSI2_PB",
        "RSI2_P",
        "CONNORS",
        "ROUTER",
        "WAVETREND",
        "BB_RANGE",
        "ELLIOT",
        "STOCHRSI",
    }
)

WAVE_CONTINUATION_ARCHETYPE: frozenset[str] = frozenset(
    {
        "WAVE_PULLBACK",
        "MICRO_VWAP_PULLBACK",
        "MACRO_RSI_PULLBACK",
        "AI_DYNAMIC_FLOW",
        "ST_WAVE_FLIP",
        "ALPHATREND",
        "MEGALODON",
        "LORENTZIAN_KNN",
        "RANGEF",
        "ICHIMOKU",
        "ICHIMOKU_P",
        "CRYPTO_SQUEEZE_EXPANSION",
        "SESSION_ORB_VWAP_IMPULSE",
    }
)

PATHOLOGY_LABELS_TR: dict[str, str] = {
    "TP1_GIVEBACK": "Kârdan Dönüş (Hedef Öncesi Geri Çekilme)",
    "WICK_STOP_SWEEP": "Likidite İğnesi / Dar Stop Avı",
    "CHOP_WHIPSAW": "Yatay Testere / Sahte Kırılım Tuzağı",
    "COUNTER_WAVE_CRUSH": "Ana Dalgaya Karşı Erken Ters Giriş",
    "ENGINE_DRIFT": "Tekil Motor Rejim Uyumsuzluğu",
    "NONE": "Aktif Kayıp Patolojisi Yok (Konsey Dengede)",
}

SOLUTION_LABELS_TR: dict[str, str] = {
    "TP1_GIVEBACK": "AI Hızlı Kâr Kilidi (+0.78R'de %70 kısmi kâr + +0.18R başabaş kilidi) devreye alındı; sinyal sayısı azaltılmadan kârdan dönüşler kazanca çevrildi",
    "WICK_STOP_SWEEP": "Yapısal İğne Tamponu (1.16x ATR stop genişletmesi + hızlı kâr kilidi) devreye alındı; likidite süpürmelerinde erken stop elendi",
    "CHOP_WHIPSAW": "Yatay Rejim Motor Rotasyonu: Kırılım motorları kısılıp SMC Likidite Süpürmesi + Nadaraya Çekirdek Zarfı dönüş motorları (1.32x) öne alındı",
    "COUNTER_WAVE_CRUSH": "Dalga Uyumu Rotasyonu: Ters yönlü erken girişler kısıtlanıp Dalga İçi Geri Çekilme (WAVE_PULLBACK) + AlphaTrend/Megalodon devam motorları (1.32x) öne alındı",
    "ENGINE_DRIFT": "12-Motor Yedek Kulübesi Rotasyonu: Ardışık kayıp veren soğuk motor yedek kulübesine alınıp formdaki yedek uzman aktif konseye terfi ettirildi",
    "NONE": "12 motorlu çift yönlü (6 AL + 6 SAT) konsey tam kapasite taramada; sinyal akışı açık ve dengeli",
}

DDL_AI_POSTMORTEM = """
CREATE TABLE IF NOT EXISTS nova_ai_postmortems (
    slot_key TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    loss_fingerprint TEXT NOT NULL,
    losses_analyzed INTEGER NOT NULL DEFAULT 0,
    dominant_pathology TEXT NOT NULL,
    dominant_pathology_tr TEXT NOT NULL,
    dynamic_solution_tr TEXT NOT NULL,
    provider TEXT NOT NULL,
    ai_diagnosis_tr TEXT NOT NULL,
    benched_engines_json TEXT NOT NULL DEFAULT '[]',
    promoted_engines_json TEXT NOT NULL DEFAULT '[]',
    pathology_counts_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
"""


def family_archetype(family: str) -> str:
    fam_u = str(family or "").strip().upper()
    if fam_u in MEAN_REV_SWEEP_ARCHETYPE:
        return "MEAN_REV_SWEEP"
    if fam_u in WAVE_CONTINUATION_ARCHETYPE:
        return "WAVE_CONTINUATION"
    return "TREND_BREAKOUT"


def classify_failure_pathology(
    *,
    mfe_before_sl_r: float,
    bars_held: int,
    adx_val: float,
    wave_aligned: bool,
    family: str,
    rebounded_after_sl: bool = False,
    streak_losses: int = 1,
) -> str:
    """Deterministic causal root-cause classifier for a resolved `SL_HIT` signal."""
    if mfe_before_sl_r >= 0.55:
        return "TP1_GIVEBACK"
    if rebounded_after_sl and bars_held <= 4:
        return "WICK_STOP_SWEEP"
    if not wave_aligned and mfe_before_sl_r < 0.45:
        return "COUNTER_WAVE_CRUSH"
    arch = family_archetype(family)
    if adx_val < 20.5 or (arch == "TREND_BREAKOUT" and mfe_before_sl_r < 0.42):
        return "CHOP_WHIPSAW"
    if streak_losses >= 2:
        return "ENGINE_DRIFT"
    return "CHOP_WHIPSAW"


def compute_loss_fingerprint(symbol: str, timeframe: str, losses: Sequence[dict[str, Any]]) -> str:
    if not losses:
        return f"{symbol}|{timeframe}|CLEAN"
    tail = [f"{s.get('bar_ts')}:{s.get('specialist')}:{s.get('pathology', '')}" for s in losses[-10:]]
    digest = hashlib.sha1("|".join(tail).encode("utf-8")).hexdigest()[:12]
    return f"{symbol}|{timeframe}|{len(losses)}|{digest}"


def build_local_ai_diagnosis_tr(
    symbol: str,
    tf_label_tr: str,
    *,
    total_resolved: int,
    wins: int,
    losses_list: Sequence[dict[str, Any]],
    dominant_pathology: str,
    pathology_counts: dict[str, int],
    benched_engines: Sequence[str],
    promoted_engines: Sequence[str],
    fast_harvest_active: bool,
    sl_buffer_mult: float,
) -> str:
    loss_cnt = len(losses_list)
    if loss_cnt == 0:
        return (
            f"{symbol} {tf_label_tr} periyodunda incelenen {total_resolved} kapanmış sinyalde hatalı stop tespit edilmedi; "
            f"12 motorlu çift yönlü (6 AL + 6 SAT) konsey sinyal yoğunluğunu kısmadan tam kapasite çalışıyor."
        )

    wr = round(100.0 * wins / max(1, total_resolved), 1)
    dom_tr = PATHOLOGY_LABELS_TR.get(dominant_pathology, dominant_pathology)
    avg_giveback_mfe = 0.0
    gb_items = [float(s.get("mfe_r", 0.0)) for s in losses_list if s.get("pathology") == "TP1_GIVEBACK"]
    if gb_items:
        avg_giveback_mfe = sum(gb_items) / len(gb_items)

    parts = [
        f"Yapay Zeka Denetçisi {symbol} {tf_label_tr} grafiğindeki {loss_cnt} başarısız sinyali inceledi "
        f"(mevcut isabet %{wr:.1f}; baskın kök neden: {dom_tr})."
    ]

    actions: list[str] = []
    if fast_harvest_active or gb_items:
        mfe_note = f" (ort. +{avg_giveback_mfe:.2f}R kârdan dönüş)" if avg_giveback_mfe > 0 else ""
        actions.append(
            f"fiyatın kâra geçip geri döndüğü işlemler{mfe_note} için TP1 +0.78R (%70 hızlı kilit + +0.18R stop koruması) moduna çekildi"
        )
    if sl_buffer_mult > 1.03:
        actions.append(f"iğne kaynaklı erken stoplara karşı ATR stop tamponu {sl_buffer_mult:.2f}x genişletildi")
    if dominant_pathology == "CHOP_WHIPSAW" or pathology_counts.get("CHOP_WHIPSAW", 0) > 0:
        actions.append(
            "yatay testere kırılımları yerine SMC Likidite Süpürmesi ve Nadaraya Çekirdek Zarfı dönüş motorlarına 1.32x dinamik öncelik verildi"
        )
    elif dominant_pathology == "COUNTER_WAVE_CRUSH" or pathology_counts.get("COUNTER_WAVE_CRUSH", 0) > 0:
        actions.append(
            "ana dalgaya ters girişler yerine Dalga İçi Geri Çekilme (WAVE_PULLBACK) ve AlphaTrend devam motorlarına 1.32x öncelik verildi"
        )
    if benched_engines:
        promo_txt = f", yerlerine {' + '.join(promoted_engines[:2])} terfi ettirildi" if promoted_engines else ""
        actions.append(f"ardışık stop olan {', '.join(benched_engines[:2])} geçici yedeğe alındı{promo_txt}")

    if not actions:
        actions.append(SOLUTION_LABELS_TR.get(dominant_pathology, SOLUTION_LABELS_TR["NONE"]))

    parts.append("Sinyal yoğunluğu azaltılmadan devreye alınan dinamik çözüm: " + "; ".join(actions) + ".")
    return " ".join(parts)


def _connect_ai_table_sync(db_path: Optional[Path] = None):
    import sqlite3
    from app.core.volume_guard import is_sqlite_disk_full_error, resolve_tmp_fallback_db_path

    target = db_path or nova_db_path()
    try:
        conn = sqlite3.connect(str(target), timeout=12.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(DDL_AI_POSTMORTEM)
        return conn
    except Exception as exc:
        if is_sqlite_disk_full_error(exc):
            tmp_p = resolve_tmp_fallback_db_path("qe_nova_signals_fallback.db")
            conn = sqlite3.connect(str(tmp_p), timeout=12.0)
            conn.row_factory = sqlite3.Row
            conn.executescript(DDL_AI_POSTMORTEM)
            return conn
        raise


def get_or_persist_ai_postmortem_sync(
    symbol: str,
    timeframe: str,
    cortex_pack: dict[str, Any],
    *,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Reads cached LLM/Cortex post-mortem if fingerprint matches; otherwise persists fresh deterministic Cortex record."""
    slot_key = f"{symbol}|{timeframe}"
    fp = str(cortex_pack.get("loss_fingerprint") or f"{slot_key}|CLEAN")
    conn = _connect_ai_table_sync(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM nova_ai_postmortems WHERE slot_key = ?",
            (slot_key,),
        ).fetchone()
        if row is not None and str(row["loss_fingerprint"]) == fp:
            return {
                **cortex_pack,
                "provider": str(row["provider"]),
                "ai_diagnosis_tr": str(row["ai_diagnosis_tr"]),
                "updated_at": str(row["updated_at"]),
            }

        now_iso = datetime.now(timezone.utc).isoformat()
        provider = str(cortex_pack.get("provider") or "Quant-Cortex-AI")
        diag_tr = str(cortex_pack.get("ai_diagnosis_tr") or "")
        conn.execute(
            """
            INSERT INTO nova_ai_postmortems (
                slot_key, symbol, timeframe, loss_fingerprint, losses_analyzed,
                dominant_pathology, dominant_pathology_tr, dynamic_solution_tr,
                provider, ai_diagnosis_tr, benched_engines_json, promoted_engines_json,
                pathology_counts_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slot_key) DO UPDATE SET
                loss_fingerprint=excluded.loss_fingerprint,
                losses_analyzed=excluded.losses_analyzed,
                dominant_pathology=excluded.dominant_pathology,
                dominant_pathology_tr=excluded.dominant_pathology_tr,
                dynamic_solution_tr=excluded.dynamic_solution_tr,
                provider=excluded.provider,
                ai_diagnosis_tr=excluded.ai_diagnosis_tr,
                benched_engines_json=excluded.benched_engines_json,
                promoted_engines_json=excluded.promoted_engines_json,
                pathology_counts_json=excluded.pathology_counts_json,
                updated_at=excluded.updated_at
            """,
            (
                slot_key,
                symbol,
                timeframe,
                fp,
                int(cortex_pack.get("losses_analyzed", 0)),
                str(cortex_pack.get("dominant_pathology", "NONE")),
                str(cortex_pack.get("dominant_pathology_tr", PATHOLOGY_LABELS_TR["NONE"])),
                str(cortex_pack.get("dynamic_solution_tr", SOLUTION_LABELS_TR["NONE"])),
                provider,
                diag_tr,
                json.dumps(cortex_pack.get("benched_engines") or [], ensure_ascii=False),
                json.dumps(cortex_pack.get("promoted_engines") or [], ensure_ascii=False),
                json.dumps(cortex_pack.get("pathology_counts") or {}, ensure_ascii=False),
                now_iso,
            ),
        )
        conn.commit()
        return {**cortex_pack, "provider": provider, "updated_at": now_iso}
    finally:
        conn.close()


def list_recent_ai_postmortems_sync(limit: int = 12, db_path: Optional[Path] = None) -> list[dict[str, Any]]:
    conn = _connect_ai_table_sync(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM nova_ai_postmortems ORDER BY updated_at DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    finally:
        conn.close()

    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "slot_key": str(r["slot_key"]),
                "symbol": str(r["symbol"]),
                "timeframe": str(r["timeframe"]),
                "losses_analyzed": int(r["losses_analyzed"]),
                "dominant_pathology": str(r["dominant_pathology"]),
                "dominant_pathology_tr": str(r["dominant_pathology_tr"]),
                "dynamic_solution_tr": str(r["dynamic_solution_tr"]),
                "provider": str(r["provider"]),
                "ai_diagnosis_tr": str(r["ai_diagnosis_tr"]),
                "benched_engines": json.loads(r["benched_engines_json"] or "[]"),
                "promoted_engines": json.loads(r["promoted_engines_json"] or "[]"),
                "pathology_counts": json.loads(r["pathology_counts_json"] or "{}"),
                "updated_at": str(r["updated_at"]),
            }
        )
    return out


async def upgrade_postmortem_with_llm_async(
    symbol: str,
    timeframe: str,
    tf_label_tr: str,
    cortex_pack: dict[str, Any],
    *,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Reports failed signal telemetry to Groq Llama-3.3-70B / Google Gemini 2.5 Flash when runtime keys exist,
    or returns the Quant-Cortex-AI Turkish root-cause & density-preserving dynamic adaptation report.
    """
    from app.ai.intelligence import ai_intelligence
    from app.config import settings

    persisted = await asyncio.to_thread(
        get_or_persist_ai_postmortem_sync,
        symbol,
        timeframe,
        cortex_pack,
        db_path=db_path,
    )
    losses_cnt = int(cortex_pack.get("losses_analyzed", 0))
    if losses_cnt == 0 or not (settings.groq_api_key or settings.gemini_api_key):
        return persisted

    if str(persisted.get("provider", "")).startswith(("Groq", "Gemini")):
        return persisted

    prompt = (
        "Sen kurumsal bir nicel (quant) sinyal otopsi ve öz-adaptif portföy yapay zekasısın. "
        "Yalnızca %100 Türkçe, 2 kısa ve net cümle yaz.\n"
        f"Parite/Periyot: {symbol} {tf_label_tr} | İncelenen Hatalı Stop Sayısı: {losses_cnt}\n"
        f"Baskın Kök Neden: {cortex_pack.get('dominant_pathology_tr')} | Dağılım: {cortex_pack.get('pathology_counts')}\n"
        f"Yedeğe Alınan Soğuk Motorlar: {cortex_pack.get('benched_engines')} | Terfi Eden Motorlar: {cortex_pack.get('promoted_engines')}\n"
        f"Uygulanan Dinamik Çözüm (Sinyal Yoğunluğunu Azaltmadan): {cortex_pack.get('dynamic_solution_tr')}\n"
        "Başarısız sinyallerin kök nedenini ve sinyal sıklığını düşürmeden devreye alınan motor/çıkış adaptasyonunu açıkla."
    )
    reply = await ai_intelligence._call_groq(prompt, max_tokens=200)
    provider = f"Groq ({settings.groq_model})" if reply else ""
    if not reply:
        reply = await ai_intelligence._call_gemini(prompt)
        provider = f"Gemini ({settings.gemini_model})" if reply else ""

    if not reply:
        return persisted

    def _save_llm() -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = _connect_ai_table_sync(db_path)
        try:
            conn.execute(
                """
                UPDATE nova_ai_postmortems
                SET provider=?, ai_diagnosis_tr=?, updated_at=?
                WHERE slot_key=? AND loss_fingerprint=?
                """,
                (provider, reply.strip(), now_iso, f"{symbol}|{timeframe}", str(cortex_pack.get("loss_fingerprint"))),
            )
            conn.commit()
        finally:
            conn.close()
        return {**persisted, "provider": provider, "ai_diagnosis_tr": reply.strip(), "updated_at": now_iso}

    return await asyncio.to_thread(_save_llm)


def summarize_signals_pathology(
    symbol: str,
    tf_label_tr: str,
    signals: Sequence[dict[str, Any]],
    *,
    benched_engines: Sequence[str],
    promoted_engines: Sequence[str],
    fast_harvest_active: bool,
    sl_buffer_mult: float,
    active_archetype_boost_tr: str,
) -> dict[str, Any]:
    """Builds the `ai_cortex` telemetry object attached to `/api/nova/signals`."""
    resolved = [s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT")]
    wins = sum(1 for s in resolved if s.get("outcome") == "TP_HIT")
    losses = [s for s in resolved if s.get("outcome") == "SL_HIT"]
    counts = Counter(str(s.get("pathology") or "CHOP_WHIPSAW") for s in losses)
    dom_code = counts.most_common(1)[0][0] if counts else "NONE"
    dom_tr = PATHOLOGY_LABELS_TR.get(dom_code, dom_code)
    sol_tr = SOLUTION_LABELS_TR.get(dom_code, SOLUTION_LABELS_TR["NONE"])
    fp = compute_loss_fingerprint(symbol, tf_label_tr, losses)

    diag_tr = build_local_ai_diagnosis_tr(
        symbol,
        tf_label_tr,
        total_resolved=len(resolved),
        wins=wins,
        losses_list=losses,
        dominant_pathology=dom_code,
        pathology_counts=dict(counts),
        benched_engines=benched_engines,
        promoted_engines=promoted_engines,
        fast_harvest_active=fast_harvest_active,
        sl_buffer_mult=sl_buffer_mult,
    )

    recent_loss_items = [
        {
            "bar_ts": int(s["bar_ts"]),
            "direction": str(s["direction"]),
            "specialist": str(s["specialist_label_tr"]),
            "mfe_r": float(s.get("mfe_r", 0.0)),
            "realized_r": float(s.get("realized_r", -1.0)),
            "pathology": str(s.get("pathology") or dom_code),
            "pathology_tr": str(s.get("pathology_tr") or PATHOLOGY_LABELS_TR.get(str(s.get("pathology") or dom_code), dom_tr)),
        }
        for s in losses[-5:]
    ]

    return {
        "active": True,
        "non_blocking_mode": True,
        "provider": "Quant-Cortex-AI",
        "loss_fingerprint": fp,
        "losses_analyzed": len(losses),
        "dominant_pathology": dom_code,
        "dominant_pathology_tr": dom_tr,
        "dynamic_solution_tr": sol_tr,
        "active_archetype_boost_tr": active_archetype_boost_tr,
        "fast_harvest_active": bool(fast_harvest_active),
        "sl_buffer_mult": round(float(sl_buffer_mult), 2),
        "benched_engines": list(benched_engines),
        "promoted_engines": list(promoted_engines),
        "pathology_counts": dict(counts),
        "recent_losses": recent_loss_items,
        "ai_diagnosis_tr": diag_tr,
    }

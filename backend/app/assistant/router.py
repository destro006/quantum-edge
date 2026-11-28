"""FastAPI Router for `Quantum Uzman` Specialist: Direct Execution, Voice STT, Diagnostics, Spotlight & Memory."""

from __future__ import annotations

import base64
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
import httpx
from pydantic import BaseModel, Field

from app.assistant.executor import specialist_executor
from app.assistant.memory import specialist_memory
from app.assistant.nlu import resolve_effective_llm_keys, specialist_nlu
from app.assistant.registry import specialist_registry
from app.brain.meta_learner import brain_service
from app.config import settings

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


class AssistantUIContext(BaseModel):
    route: str = "/"
    workspace: Optional[str] = None
    active_tab: Optional[str] = "terminal"
    symbol: Optional[str] = "XAUUSD"
    timeframe: Optional[str] = "15m"


class AssistantCommandRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1200)
    ui_context: AssistantUIContext = Field(default_factory=AssistantUIContext)


class AssistantDiagnoseRequest(BaseModel):
    symbol: Optional[str] = None
    workspace: str = "PRO"
    timeframe: Optional[str] = None
    record_in_history: bool = True


class AssistantMemoryCreateRequest(BaseModel):
    rule_type: str = "PREFERENCE"
    trigger_phrase: str = Field(..., min_length=1, max_length=240)
    action_payload: dict[str, Any] = Field(default_factory=dict)
    scope: str = "GLOBAL"


class AssistantTranscribeRequest(BaseModel):
    audio_base64: str = ""
    mime_type: str = "audio/webm"
    locale: str = "tr"


@router.get("/state")
async def get_assistant_state(
    route: str = Query("/"),
    workspace: Optional[str] = Query(None),
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("15m"),
) -> dict[str, Any]:
    rules = await specialist_memory.list_rules(active_only=True)
    snap = await specialist_registry.assemble_live_snapshot(
        {"route": route, "workspace": workspace, "symbol": symbol, "timeframe": timeframe},
        learned_rules=rules,
    )
    chips = await specialist_memory.build_smart_chips(
        workspace=snap["workspace"],
        symbol=snap["symbol"],
        timeframe=snap["timeframe"],
    )
    history = await brain_service.storage.list_assistant_history(limit=40)
    undo_stack = await brain_service.storage.list_assistant_undo_snapshots(limit=15)
    return {
        "live_snapshot": snap,
        "smart_chips": chips,
        "rules": rules,
        "history": history,
        "undo_stack": undo_stack,
    }


@router.get("/capabilities")
async def get_assistant_capabilities() -> dict[str, Any]:
    return specialist_registry.get_capabilities()


@router.get("/memory")
async def list_assistant_memory() -> dict[str, Any]:
    rules = await specialist_memory.list_rules(active_only=False)
    return {"rules": rules, "count": len(rules)}


@router.post("/memory")
async def create_assistant_memory(body: AssistantMemoryCreateRequest) -> dict[str, Any]:
    saved = await specialist_memory.save_rule(
        rule_type=body.rule_type,
        trigger_phrase=body.trigger_phrase,
        action_payload=body.action_payload,
        scope=body.scope,
    )
    return {"rule": saved}


@router.delete("/memory/{rule_id}")
async def delete_assistant_memory(rule_id: str) -> dict[str, Any]:
    deleted = await specialist_memory.delete_rule(rule_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Kural bulunamadı.")
    return {"deleted": True, "rule_id": rule_id}


@router.delete("/history")
async def clear_assistant_chat_history() -> dict[str, Any]:
    await brain_service.storage.clear_assistant_history()
    return {"cleared": True}


@router.post("/diagnose")
async def run_assistant_diagnosis(body: AssistantDiagnoseRequest) -> dict[str, Any]:
    diag = await specialist_registry.diagnose_system_or_pair(
        symbol=body.symbol,
        workspace=body.workspace,
        timeframe=body.timeframe,
    )
    if body.record_in_history:
        await brain_service.storage.append_assistant_history(
            {
                "role": "assistant",
                "content": f"{diag['headline_tr']} — {diag['summary_tr']}",
                "diagnosis": diag,
            }
        )
    return {"diagnosis": diag}


@router.post("/command")
async def execute_assistant_command(body: AssistantCommandRequest) -> dict[str, Any]:
    prompt = body.prompt.strip()
    ctx_dict = body.ui_context.model_dump()
    rules = await specialist_memory.list_rules(active_only=True)
    snap = await specialist_registry.assemble_live_snapshot(ctx_dict, learned_rules=rules)
    ws = str(snap["workspace"])

    await brain_service.storage.append_assistant_history(
        {
            "role": "user",
            "content": prompt,
        }
    )

    # Match existing learned rules/macros/preferences first
    rule_ctx = await specialist_memory.match_rules_for_prompt(prompt, workspace=ws)

    # Parse intent & safety gates
    plan = await specialist_nlu.parse_command(
        prompt,
        live_snapshot=snap,
        rule_context=rule_ctx,
    )

    # Check if prompt also teaches an explicit rule/alias/macro
    learned_rule = await specialist_memory.detect_explicit_learning(
        prompt,
        workspace=ws,
        recent_actions=plan.get("steps") or None,
    )

    if plan["intent"] == "SPOTLIGHT":
        sp = plan["spotlight"]
        reply_tr = str(sp["reason_tr"])
        msg = await brain_service.storage.append_assistant_history(
            {
                "role": "assistant",
                "content": reply_tr,
                "spotlight": sp,
            }
        )
        chips = await specialist_memory.build_smart_chips(ws, snap["symbol"], snap["timeframe"])
        return {
            "mode": "SPOTLIGHT",
            "reply_tr": reply_tr,
            "spoken_reply_tr": reply_tr,
            "actions": [],
            "client_effects": None,
            "spotlight": sp,
            "diagnosis": None,
            "learned_rule": learned_rule,
            "undo_id": None,
            "message": msg,
            "smart_chips": chips,
            "provider": plan.get("provider", "Safety-Spotlight-Gate"),
        }

    if plan["intent"] == "DIAGNOSE":
        diag = await specialist_registry.diagnose_system_or_pair(
            symbol=plan.get("symbol"),
            workspace=plan.get("workspace", ws),
            timeframe=plan.get("timeframe"),
        )
        reply_tr = f"{diag['headline_tr']}. {diag['summary_tr']}"
        msg = await brain_service.storage.append_assistant_history(
            {
                "role": "assistant",
                "content": reply_tr,
                "diagnosis": diag,
            }
        )
        chips = await specialist_memory.build_smart_chips(ws, diag["symbol"], diag["timeframe"])
        return {
            "mode": "DIAGNOSIS",
            "reply_tr": reply_tr,
            "spoken_reply_tr": reply_tr,
            "actions": [],
            "client_effects": None,
            "spotlight": None,
            "diagnosis": diag,
            "learned_rule": learned_rule,
            "undo_id": None,
            "message": msg,
            "smart_chips": chips,
            "provider": plan.get("provider", "Live-System-Doctor"),
        }

    if plan["intent"] == "EXECUTE" and plan.get("steps"):
        # If the prompt is strictly a standing instruction ("Bundan sonra altın dediğimde 5dk aç") without immediate verb
        low_p = prompt.lower()
        only_rule_definition = bool(
            learned_rule
            and learned_rule["rule_type"] in ("ALIAS", "PREFERENCE")
            and ("bundan sonra" in low_p or "dediğimde" in low_p or "dedigimde" in low_p or "varsayılan" in low_p)
        )
        if only_rule_definition:
            reply_tr = (
                f"🧠 Kalıcı kural kaydedildi: '{learned_rule['trigger_phrase']}' tetiklendiğinde "
                f"tercihleriniz ({', '.join(f'{k}={v}' for k, v in learned_rule['action_payload'].items() if k not in ('raw_instruction', 'note_tr'))}) otomatik uygulanacak."
            )
            msg = await brain_service.storage.append_assistant_history(
                {"role": "assistant", "content": reply_tr}
            )
            chips = await specialist_memory.build_smart_chips(ws, snap["symbol"], snap["timeframe"])
            return {
                "mode": "LEARNED",
                "reply_tr": reply_tr,
                "spoken_reply_tr": "Kalıcı tercihiniz hafızaya kaydedildi.",
                "actions": [],
                "client_effects": None,
                "spotlight": None,
                "diagnosis": None,
                "learned_rule": learned_rule,
                "undo_id": None,
                "message": msg,
                "smart_chips": chips,
                "provider": "Specialist-Memory",
            }

        exec_res = await specialist_executor.execute_steps(plan["steps"], ui_context=ctx_dict)
        if exec_res["mode"] == "SPOTLIGHT":
            sp = exec_res["spotlight"]
            reply_tr = str(sp["reason_tr"])
            msg = await brain_service.storage.append_assistant_history(
                {
                    "role": "assistant",
                    "content": reply_tr,
                    "actions": exec_res.get("receipts", []),
                    "spotlight": sp,
                }
            )
            chips = await specialist_memory.build_smart_chips(ws, snap["symbol"], snap["timeframe"])
            return {
                "mode": "SPOTLIGHT",
                "reply_tr": reply_tr,
                "spoken_reply_tr": reply_tr,
                "actions": exec_res.get("receipts", []),
                "client_effects": None,
                "spotlight": sp,
                "diagnosis": None,
                "learned_rule": learned_rule,
                "undo_id": None,
                "message": msg,
                "smart_chips": chips,
                "provider": "Executor-Safety-Gate",
            }

        receipts = exec_res["receipts"]
        undo_id = exec_res.get("undo_id")
        specialist_memory.record_execution_for_learning(prompt, plan["steps"], undo_id)

        # Implicit 90-second post-Undo correction learning
        implicit_rule = await specialist_memory.maybe_learn_post_undo_correction(
            prompt,
            plan["steps"],
            workspace=ws,
        )
        effective_learned = learned_rule or implicit_rule

        macro_prefix = f"⭐ '{plan['macro_label']}' kısayolu çalıştırıldı: " if plan.get("macro_label") else ""
        reply_tr = (
            plan.get("llm_reply_tr")
            or f"{macro_prefix}{len(receipts)} işlem doğrudan uygulandı: "
            + " · ".join(r["label_tr"] for r in receipts)
        )
        if effective_learned and effective_learned.get("rule_type") == "CORRECTION":
            reply_tr += " (🧠 Geri alma sonrası düzeltmeniz kalıcı olarak öğrenildi.)"
        elif effective_learned and effective_learned.get("rule_type") == "MACRO":
            reply_tr += f" (⭐ '{effective_learned['action_payload'].get('label')}' kısayolu kaydedildi.)"

        eff = exec_res["client_effects"]
        msg = await brain_service.storage.append_assistant_history(
            {
                "role": "assistant",
                "content": reply_tr,
                "actions": receipts,
                "undo_id": undo_id,
            }
        )
        chips = await specialist_memory.build_smart_chips(
            "PERSONAL" if eff.get("navigate_route") == "/ozel" else "PRO",
            eff.get("select_symbol") or snap["symbol"],
            eff.get("select_timeframe") or snap["timeframe"],
        )
        return {
            "mode": "EXECUTED",
            "reply_tr": reply_tr,
            "spoken_reply_tr": f"{len(receipts)} adım başarıyla uygulandı.",
            "actions": receipts,
            "client_effects": eff,
            "spotlight": None,
            "diagnosis": None,
            "learned_rule": effective_learned,
            "undo_id": undo_id,
            "message": msg,
            "smart_chips": chips,
            "provider": plan.get("provider", "Deterministic-TR-QuantNLU"),
        }

    # Domain 3: Live Market, Pair, Signal & Portfolio Intelligence Q&A
    if plan["intent"] == "QNA":
        qna_res = await specialist_registry.answer_live_market_or_portfolio_qna(
            str(plan.get("qna_kind") or "PAIR_STATUS"),
            symbol=str(plan.get("symbol") or snap["symbol"]),
            timeframe=str(plan.get("timeframe") or snap["timeframe"]),
            workspace=ws,
        )
        reply_tr = str(plan.get("llm_reply_tr") or qna_res["reply_tr"])
        spoken_tr = str(qna_res.get("spoken_reply_tr") or reply_tr[:180])
        msg = await brain_service.storage.append_assistant_history(
            {"role": "assistant", "content": reply_tr}
        )
        return {
            "mode": "INFO",
            "reply_tr": reply_tr,
            "spoken_reply_tr": spoken_tr,
            "actions": [],
            "client_effects": None,
            "spotlight": None,
            "diagnosis": None,
            "learned_rule": learned_rule,
            "undo_id": None,
            "message": msg,
            "smart_chips": qna_res["smart_chips"],
            "provider": plan.get("provider", "Live-Quant-Intelligence"),
        }

    # Domain 4: Natural Conversational Greetings & Capabilities
    if plan["intent"] == "GREETING":
        tick_info = snap.get("tick") or {}
        px_v = tick_info.get("price")
        chg_v = tick_info.get("change_24h_pct")
        live_line = (
            f"Canlı ekranda **{snap['symbol']}** anlık `{px_v}` ({float(chg_v or 0.0):+.2f}%) seviyesinde işlem görüyor."
            if px_v
            else f"Aktif çalışma alanınız ({ws}) ve tüm ticaret motorları emrinize hazır."
        )
        reply_tr = (
            f"Merhaba! Ben **Quantum Uzman** — sistemin tüm işlem, grafik ve ayar motorlarına doğrudan hakimim. {live_line}\n\n"
            "Bana doğrudan emir verebilir veya soru sorabilirsiniz:\n"
            "• **Canlı İcra:** *\"Altın 5dk aç ve 0.02 lot görünümüne geç\"*, *\"Test alanında AI seviyeleriyle 0.01 lot al\"*\n"
            "• **Görsel Rehber (Spotlight):** *\"Borsayı nasıl bağlarım?\"*, *\"WhatsApp bağla\"*, *\"Bildirim sıklığı\"*\n"
            "• **Canlı Analiz & Teşhis:** *\"Altın ne durumda?\"*, *\"En güçlü sinyal hangisi?\"*, *\"Neden işlem açmadı?\"*"
        )
        spoken_tr = f"Merhaba, ben Quantum Uzman. {snap['symbol']} grafiği ve tüm sistem emrinize hazır."
        msg = await brain_service.storage.append_assistant_history(
            {"role": "assistant", "content": reply_tr}
        )
        greet_chips = [
            {"label": f"📊 {snap['symbol']} Ne Durumda?", "prompt": f"{snap['symbol']} ne durumda?", "kind": "qna"},
            {"label": "🔌 Borsa Bağla", "prompt": "Borsayı nasıl bağlarım?", "kind": "spotlight"},
            {"label": "🧪 Test İşlemi Aç", "prompt": f"Test alanında {snap['symbol']} 0.01 lot AI seviyeleriyle al", "kind": "action"},
            {"label": "🎯 En Güçlü Sinyal Hangisi?", "prompt": "En güçlü sinyal hangisi?", "kind": "qna"},
        ]
        return {
            "mode": "INFO",
            "reply_tr": reply_tr,
            "spoken_reply_tr": spoken_tr,
            "actions": [],
            "client_effects": None,
            "spotlight": None,
            "diagnosis": None,
            "learned_rule": learned_rule,
            "undo_id": None,
            "message": msg,
            "smart_chips": greet_chips,
            "provider": plan.get("provider", "Specialist-Conversational-TR"),
        }

    # Explicit rule/macro saved without separate execution steps (e.g. "Bu işlemleri 'Sabah Kurulumum' kısayolu olarak kaydet")
    if learned_rule:
        lbl = learned_rule["action_payload"].get("label") or learned_rule["trigger_phrase"]
        reply_tr = f"🧠 '{lbl}' kuralı / kısayolu kalıcı hafızaya kaydedildi."
        msg = await brain_service.storage.append_assistant_history(
            {"role": "assistant", "content": reply_tr}
        )
        chips = await specialist_memory.build_smart_chips(ws, snap["symbol"], snap["timeframe"])
        return {
            "mode": "LEARNED",
            "reply_tr": reply_tr,
            "spoken_reply_tr": reply_tr,
            "actions": [],
            "client_effects": None,
            "spotlight": None,
            "diagnosis": None,
            "learned_rule": learned_rule,
            "undo_id": None,
            "message": msg,
            "smart_chips": chips,
            "provider": "Specialist-Memory",
        }

    if plan["intent"] == "LLM_REPLY" and plan.get("llm_reply_tr"):
        reply_tr = str(plan["llm_reply_tr"])
        msg = await brain_service.storage.append_assistant_history(
            {"role": "assistant", "content": reply_tr}
        )
        chips = await specialist_memory.build_smart_chips(ws, snap["symbol"], snap["timeframe"])
        return {
            "mode": "INFO",
            "reply_tr": reply_tr,
            "spoken_reply_tr": reply_tr[:180],
            "actions": [],
            "client_effects": None,
            "spotlight": None,
            "diagnosis": None,
            "learned_rule": None,
            "undo_id": None,
            "message": msg,
            "smart_chips": chips,
            "provider": plan.get("provider", "LLM-Conversational-TR"),
        }

    # Domain 5: Smart Clarification Recovery on Typos / Unrecognized Input (ZERO robotic status dumps)
    reply_tr = (
        "Bu ifadeyi tam çözemedim; yapmak istediğiniz işlemi kısaca yazabilir veya aşağıdan tek dokunuşla seçebilirsiniz:"
    )
    msg = await brain_service.storage.append_assistant_history(
        {"role": "assistant", "content": reply_tr}
    )
    clarify_chips = [
        {"label": "🔌 Borsa Bağla", "prompt": "Borsayı nasıl bağlarım?", "kind": "spotlight"},
        {"label": f"📊 {snap['symbol']} Analiz Et", "prompt": f"{snap['symbol']} ne durumda?", "kind": "qna"},
        {"label": "🧪 Test İşlemi Aç", "prompt": f"Test alanında {snap['symbol']} 0.01 lot AI seviyeleriyle al", "kind": "action"},
        {"label": "🔍 Neden İşlem Açmadı?", "prompt": f"{snap['symbol']} neden işlem açmadı?", "kind": "diagnose"},
    ]
    return {
        "mode": "INFO",
        "reply_tr": reply_tr,
        "spoken_reply_tr": "İfadeyi tam anlayamadım, aşağıdan tek dokunuşla seçebilirsiniz.",
        "actions": [],
        "client_effects": None,
        "spotlight": None,
        "diagnosis": None,
        "learned_rule": None,
        "undo_id": None,
        "message": msg,
        "smart_chips": clarify_chips,
        "provider": plan.get("provider", "Smart-Clarification-TR"),
    }


@router.post("/undo/{undo_id}")
async def undo_assistant_action(undo_id: str) -> dict[str, Any]:
    res = await specialist_executor.undo(undo_id)
    if not res:
        raise HTTPException(status_code=404, detail="Geri alınacak işlem kaydı bulunamadı.")
    specialist_memory.record_undo_triggered(undo_id, res["snapshot"]["summary_tr"])
    return res


@router.post("/redo/{undo_id}")
async def redo_assistant_action(undo_id: str) -> dict[str, Any]:
    res = await specialist_executor.redo(undo_id)
    if not res:
        raise HTTPException(status_code=404, detail="Yinelenecek işlem kaydı bulunamadı.")
    return res


@router.post("/transcribe")
async def transcribe_voice_command(body: AssistantTranscribeRequest) -> dict[str, Any]:
    """
    Zero-dependency JSON base64 Turkish voice transcription endpoint (never requires `python-multipart`).
    Cascade: Groq Whisper (`whisper-large-v3-turbo`) -> Gemini Multimodal Audio -> Graceful WebSpeech fallback.
    """
    raw_b64 = (body.audio_base64 or "").strip()
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1].strip()

    if not raw_b64:
        return {
            "ok": False,
            "text": "",
            "provider": "EMPTY_AUDIO",
            "status": "EMPTY_AUDIO",
            "message_tr": "Ses verisi boş; lütfen mikrofona konuşup tekrar deneyin.",
        }

    try:
        audio_bytes = base64.b64decode(raw_b64, validate=False)
    except Exception:
        return {
            "ok": False,
            "text": "",
            "provider": "INVALID_BASE64",
            "status": "INVALID_BASE64",
            "message_tr": "Ses verisi çözümlenemedi.",
        }

    if len(audio_bytes) < 16:
        return {
            "ok": False,
            "text": "",
            "provider": "SHORT_AUDIO",
            "status": "SHORT_AUDIO",
            "message_tr": "Ses kaydı çok kısa.",
        }

    mime = (body.mime_type or "audio/webm").split(";")[0].strip() or "audio/webm"
    ext = "ogg" if "ogg" in mime else ("mp4" if "mp4" in mime or "m4a" in mime else ("wav" if "wav" in mime else "webm"))
    lang = "tr" if (body.locale or "tr").lower().startswith("tr") else "en"

    llm_keys = await resolve_effective_llm_keys()

    # Tier 1: Groq Whisper Large v3 Turbo
    if llm_keys["groq_api_key"]:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {llm_keys['groq_api_key']}"},
                    data={"model": "whisper-large-v3-turbo", "language": lang},
                    files={"file": (f"voice.{ext}", audio_bytes, mime)},
                )
                if r.status_code == 200:
                    text = str(r.json().get("text") or "").strip()
                    if text:
                        return {
                            "ok": True,
                            "text": text,
                            "provider": "Groq Whisper (whisper-large-v3-turbo)",
                            "status": "TRANSCRIBED",
                            "message_tr": "Sesli komut çözümlendi.",
                        }
        except Exception:
            pass

    # Tier 2: Google Gemini Multimodal Audio
    if llm_keys["gemini_api_key"]:
        try:
            model = llm_keys["gemini_model"]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={llm_keys['gemini_api_key']}"
            async with httpx.AsyncClient(timeout=9.0) as client:
                r = await client.post(
                    url,
                    json={
                        "contents": [
                            {
                                "parts": [
                                    {
                                        "text": (
                                            "Bu Türkçe finansal/yazılım sesli komutunu birebir metne çevir. "
                                            "Yalnızca konuşulan metni yaz, ek açıklama ekleme."
                                        )
                                    },
                                    {"inlineData": {"mimeType": mime, "data": raw_b64}},
                                ]
                            }
                        ],
                        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 180},
                    },
                )
                if r.status_code == 200:
                    text = str(r.json()["candidates"][0]["content"]["parts"][0]["text"] or "").strip()
                    if text:
                        return {
                            "ok": True,
                            "text": text,
                            "provider": f"Gemini Audio ({model})",
                            "status": "TRANSCRIBED",
                            "message_tr": "Sesli komut çözümlendi.",
                        }
        except Exception:
            pass

    return {
        "ok": False,
        "text": "",
        "provider": "WEB_SPEECH_FALLBACK",
        "status": "NO_CLOUD_STT_KEY",
        "message_tr": "Tarayıcı ses tanıma (tr-TR) kullanılabilir; bulut ses çözümü için Groq veya Gemini API anahtarı eklenebilir.",
    }

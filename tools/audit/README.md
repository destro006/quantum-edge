# QUANTUM EDGE — Denetim Betikleri

Proje kökünden (backend venv ile) çalıştırın:

| Betik | Ne yapar | Komut |
|---|---|---|
| `qe_audit.py` | py_compile, async içinde bloklayan çağrılar (AST), korumasız opsiyonel importlar, tüm SQL literal'lerini gerçek lifespan şemasında `EXPLAIN`, FastAPI rotaları ↔ frontend `fetch('/api/...')`, WS mesaj tipleri, ölü `onClick`, İngilizce UI metni | `PYTHONPATH=backend python tools/audit/qe_audit.py . audit.json` |
| `smoke_endpoints.py` | Gerçek uvicorn'u geçici DATA_DIR ile açar, `/api/health` hazır olma süresini ölçer, parametresiz tüm GET uçlarını çağırır (5xx / NaN / yavaş uç) | `python tools/audit/smoke_endpoints.py backend 8765` |
| `lookahead_probe.py` | Kör backtest için gelecek-pertürbasyon testi: `t<T` karar/özellik/işlemlerin, `T` sonrası mumlar değiştirildiğinde bit-bit aynı kaldığını kanıtlar (3 ML modu) | `python tools/audit/lookahead_probe.py backend` |
| `contract_check.py` | `api.get<Tip>(url)` çağrılarındaki TS arayüzlerinin zorunlu alanlarını canlı JSON yanıtlarıyla karşılaştırır | `python tools/audit/contract_check.py . 8766` |

Not: `sql_issues` içinde `$1`, `GREATEST`, `ANY(...)` içerenler PostgreSQL dalıdır; `ohlcv_cache` / `signal_history_ledger` tabloları ilk kullanımda tembel oluşturulur (regresyon testi: `tests/test_quantum_edge_fixed_final.py`).

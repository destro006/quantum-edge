"use client";

import { useEffect, useState } from "react";
import { Check, Copy, Download, FileText, RefreshCw, Share2, X } from "lucide-react";
import { getApiBase } from "@/lib/api";
import { useEngineVersion } from "@/lib/version";

export type ReportModalKind = "performance" | "audit" | "brain_json" | null;

export function TxtReportViewerModal({
  open,
  kind,
  onClose,
}: {
  open: boolean;
  kind: ReportModalKind;
  onClose: () => void;
}) {
  const { version: engineVersion } = useEngineVersion();
  const [content, setContent] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  const endpoint =
    kind === "performance"
      ? "/api/evolution/export/performance-txt"
      : kind === "brain_json"
        ? "/api/evolution/export/brain-json"
        : "/api/evolution/export/audit-txt";
  const filename =
    kind === "performance"
      ? "QUANTUM_EDGE_PERFORMANS_VE_KAR_RAPORU.txt"
      : kind === "brain_json"
        ? "quantum_brain_backup.json"
        : "QUANTUM_EDGE_TEST_VE_DUZELTME_RAPORU.txt";
  const title =
    kind === "performance"
      ? "⚡ Performans, Kâr & Onaylı Sinyal Raporu (.TXT)"
      : kind === "brain_json"
        ? `🧠 Quantum Beyin ${engineVersion} Kalıcı Hafıza Yedeği (.JSON)`
        : "📄 Sistem Test & Düzeltme Denetim Raporu (.TXT)";

  const loadReport = async () => {
    if (!kind) return;
    setLoading(true);
    try {
      const res = await fetch(`${getApiBase()}${endpoint}`, { cache: "no-store" });
      if (kind === "brain_json") {
        const j = await res.json();
        setContent(JSON.stringify(j, null, 2));
      } else {
        const txt = await res.text();
        setContent(txt);
      }
    } catch {
      setContent("Rapor yüklenemedi. Lütfen sunucu bağlantısını kontrol edin.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open && kind) {
      void loadReport();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, kind]);

  if (!open || !kind) return null;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // ignore
    }
  };

  const handleShare = async () => {
    if (typeof navigator !== "undefined" && "share" in navigator) {
      try {
        await navigator.share({
          title,
          text: content,
        });
        return;
      } catch {
        // fallback to copy
      }
    }
    await handleCopy();
  };

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-[85] bg-black/75 backdrop-blur-[2px] flex items-end sm:items-center justify-center p-0 sm:p-4"
    >
      <section
        data-testid="txt-report-viewer-modal"
        onClick={(e) => e.stopPropagation()}
        className="w-full sm:w-[min(860px,96vw)] max-h-[88dvh] rounded-t-2xl sm:rounded-2xl bg-[#0D121B] border-t sm:border border-[#263349] shadow-2xl flex flex-col overflow-hidden pb-[env(safe-area-inset-bottom)]"
      >
        <div className="sm:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />

        <header className="px-4 py-3 border-b border-[#1E293B] bg-[#090D14] flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <FileText className="w-4 h-4 text-gold shrink-0" />
            <h2 className="text-xs sm:text-sm font-bold text-ink truncate">{title}</h2>
          </div>

          <div className="flex items-center gap-1.5 ml-auto">
            <button
              type="button"
              onClick={() => void loadReport()}
              className="h-8 px-2.5 rounded-lg bg-[#111824] border border-[#1E293B] text-xs text-muted hover:text-ink inline-flex items-center gap-1"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-gold" : ""}`} />
              <span className="hidden sm:inline">Yenile</span>
            </button>
            <button
              type="button"
              data-testid="report-modal-copy-btn"
              onClick={() => void handleCopy()}
              className="h-8 px-2.5 rounded-lg bg-[#111824] border border-[#1E293B] text-xs text-ink inline-flex items-center gap-1"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-long" /> : <Copy className="w-3.5 h-3.5 text-gold" />}
              <span>{copied ? "Kopyalandı" : "Kopyala"}</span>
            </button>
            <button
              type="button"
              data-testid="report-modal-share-btn"
              onClick={() => void handleShare()}
              className="h-8 px-2.5 rounded-lg bg-gold/15 border border-gold/50 text-xs font-semibold text-gold inline-flex items-center gap-1"
            >
              <Share2 className="w-3.5 h-3.5" />
              <span>Paylaş</span>
            </button>
            <a
              href={`${getApiBase()}${endpoint}`}
              download={filename}
              data-testid="report-modal-download-link"
              className="h-8 px-2.5 rounded-lg bg-long/15 border border-long/40 text-xs font-semibold text-long inline-flex items-center gap-1"
            >
              <Download className="w-3.5 h-3.5" />
              <span>İndir</span>
            </a>
            <button
              type="button"
              onClick={onClose}
              className="h-8 w-8 rounded-lg bg-[#111824] border border-[#1E293B] text-muted hover:text-ink inline-flex items-center justify-center"
              aria-label="Kapat"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </header>

        <div className="flex-1 overflow-y-auto p-3.5 sm:p-4 bg-[#070A0F]">
          {loading ? (
            <div className="py-12 text-center text-xs text-muted">Rapor yükleniyor...</div>
          ) : (
            <pre className="text-[11px] sm:text-xs font-mono text-ink/95 whitespace-pre-wrap break-words leading-relaxed">
              {content}
            </pre>
          )}
        </div>
      </section>
    </div>
  );
}

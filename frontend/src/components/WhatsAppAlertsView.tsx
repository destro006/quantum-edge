"use client";

import { useEffect, useState } from "react";
import { Plus, QrCode, RefreshCw, Send, Trash2, Unplug } from "lucide-react";
import { api } from "@/lib/api";
import { useTerminalStore } from "@/store/useTerminalStore";

interface BridgeStatus {
  status: string;
  phoneNumber?: string | null;
  hasQr?: boolean;
  lastError?: string | null;
  meta_configured?: boolean;
}

const PAIR_CHOICES = [
  "ALL",
  "XAUUSD",
  "XAGUSD",
  "BTC/USDT",
  "ETH/USDT",
  "SOL/USDT",
  "BNB/USDT",
  "EURUSD",
  "GBPUSD",
  "USDJPY",
  "GBPJPY",
];

export function WhatsAppAlertsView() {
  const { recipients, deliveries, locale, fetchRecipients, fetchDeliveries, showToast } =
    useTerminalStore();

  const isTr = locale === "tr";
  const [bridgeStatus, setBridgeStatus] = useState<BridgeStatus>({ status: "DISCONNECTED" });
  const [qrDataUrl, setQrDataUrl] = useState<string | null>(null);
  const [previewMsg, setPreviewMsg] = useState<string>("");

  const [name, setName] = useState("");
  const [phone, setPhone] = useState("");
  const [minConf, setMinConf] = useState(75);
  const [selectedPairs, setSelectedPairs] = useState<string[]>(["ALL"]);

  const refreshBridge = async () => {
    try {
      const [st, qr] = await Promise.all([
        api.get<BridgeStatus>("/api/whatsapp/status"),
        api.get<{ status: string; qrDataUrl: string | null }>("/api/whatsapp/qr"),
      ]);
      setBridgeStatus(st);
      setQrDataUrl(qr.qrDataUrl || null);
    } catch {
      // ignore transient
    }
  };

  useEffect(() => {
    void refreshBridge();
    const timer = setInterval(() => void refreshBridge(), 4000);
    return () => clearInterval(timer);
  }, []);

  const connectQr = async () => {
    try {
      const res = await api.post<{ status: string; qrDataUrl: string | null; lastError?: string }>(
        "/api/whatsapp/connect"
      );
      setQrDataUrl(res.qrDataUrl || null);
      await refreshBridge();
      showToast(isTr ? "WhatsApp Baileys QR eşleşmesi başlatıldı" : "WhatsApp Baileys pairing initiated", "ok");
    } catch (err) {
      showToast((err as Error).message, "err");
    }
  };

  const disconnectWa = async () => {
    await api.post("/api/whatsapp/disconnect");
    setQrDataUrl(null);
    await refreshBridge();
    showToast(isTr ? "WhatsApp oturumu kapatıldı" : "WhatsApp session disconnected", "warn");
  };

  const sendTestSignal = async () => {
    try {
      const res = await api.post<{ deliveries_count: number; preview: string }>(
        "/api/whatsapp/test?symbol=XAUUSD"
      );
      setPreviewMsg(res.preview);
      await fetchDeliveries();
      showToast(
        isTr
          ? `Test sinyali ${res.deliveries_count} alıcıya gönderildi`
          : `Test signal dispatched to ${res.deliveries_count} recipient(s)`,
        "ok"
      );
    } catch (err) {
      showToast((err as Error).message, "err");
    }
  };

  const addRecipient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !phone.trim()) return;
    try {
      await api.post("/api/recipients", {
        name: name.trim(),
        phone: phone.trim(),
        assigned_pairs: selectedPairs,
        min_confidence: minConf,
        enabled: true,
      });
      setName("");
      setPhone("");
      await fetchRecipients();
      showToast(isTr ? "Alıcı eklendi" : "Recipient added", "ok");
    } catch (err) {
      showToast((err as Error).message, "err");
    }
  };

  const togglePair = (pair: string) => {
    if (pair === "ALL") {
      setSelectedPairs(["ALL"]);
      return;
    }
    const next = selectedPairs.filter((p) => p !== "ALL");
    if (next.includes(pair)) {
      const cleaned = next.filter((p) => p !== pair);
      setSelectedPairs(cleaned.length ? cleaned : ["ALL"]);
    } else {
      setSelectedPairs([...next, pair]);
    }
  };

  const deleteRecipient = async (id: string) => {
    await api.del(`/api/recipients/${id}`);
    await fetchRecipients();
    showToast(isTr ? "Alıcı silindi" : "Recipient removed", "ok");
  };

  const toggleRecipientEnabled = async (r: (typeof recipients)[number]) => {
    await api.put(`/api/recipients/${r.id}`, {
      name: r.name,
      phone: r.phone,
      assigned_pairs: r.assigned_pairs,
      min_confidence: r.min_confidence,
      enabled: !r.enabled,
    });
    await fetchRecipients();
  };

  const statusText = (s: string) => {
    if (!isTr) return s;
    if (s === "CONNECTED") return "BAĞLI";
    if (s === "QR_READY") return "QR HAZIR";
    if (s === "BRIDGE_OFFLINE") return "KÖPRÜ KAPALI";
    return "BAĞLI DEĞİL";
  };

  const deliveryStatusText = (s: string) => {
    if (!isTr) return s;
    if (s === "DELIVERED") return "İLETİLDİ";
    if (s === "DEMO_PREVIEW") return "DEMO ÖNİZLEME";
    return "BAŞARISIZ";
  };

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 sm:space-y-5 bg-canvas">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-base sm:text-lg font-semibold text-ink">
            {isTr ? "Anlık Çoklu Alıcı WhatsApp Uyarıları" : "Instant Multi-Recipient WhatsApp Alerting"}
          </h1>
          <p className="text-xs text-muted">
            {isTr
              ? "Ücretsiz Baileys QR eşleşmesi (artı opsiyonel Meta Cloud API) ile 500ms altında eşzamanlı sinyal iletimi."
              : "Zero-fee Baileys QR pairing directly from the terminal (plus optional Meta Cloud API) with sub-500ms concurrent dispatch."}
          </p>
        </div>

        <button
          onClick={() => void sendTestSignal()}
          className="h-8 px-3 rounded bg-gold/20 hover:bg-gold/30 border border-gold/40 text-gold text-xs font-semibold flex items-center gap-1.5"
        >
          <Send className="w-3.5 h-3.5" />
          <span>{isTr ? "Test Mesajı / Anlık Durum Gönder (XAUUSD)" : "Send Test / Status (XAUUSD)"}</span>
        </button>
      </div>
      {isTr && (
        <div className="px-3 py-2 rounded bg-panel/70 border border-hairline text-[11px] text-muted">
          Otomatik WhatsApp bildirimleri yalnızca işlem onayı almış <strong className="text-ink">AL / SAT</strong> sinyalleri ve açık/kapanan işlem olayları için %100 Türkçe gönderilir; <strong className="text-ink">NÖTR (İZLEME)</strong> mesajları yalnızca manuel test butonunda iletilir.
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* QR Pairing Card */}
        <div
          data-ai-target="whatsapp-qr-card"
          className="p-4 rounded bg-panel border border-hairline space-y-3"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <QrCode className="w-4 h-4 text-gold" />
              <span className="text-sm font-semibold text-ink">
                {isTr ? "WhatsApp Web Köprüsü" : "WhatsApp Web Bridge"}
              </span>
            </div>
            <span
              className={`font-mono text-[11px] px-2 py-0.5 rounded ${
                bridgeStatus.status === "CONNECTED"
                  ? "bg-long/15 text-long"
                  : bridgeStatus.status === "QR_READY"
                    ? "bg-gold/15 text-gold"
                    : "bg-elevated text-muted"
              }`}
            >
              {statusText(bridgeStatus.status)}
            </span>
          </div>

          <div className="aspect-square max-h-60 mx-auto rounded bg-canvas border border-hairline flex items-center justify-center p-3">
            {qrDataUrl ? (
              <img
                src={qrDataUrl}
                alt={isTr ? "WhatsApp Eşleşme QR Kodu" : "WhatsApp Pairing QR Code"}
                className="w-48 h-48 rounded bg-white p-1"
              />
            ) : bridgeStatus.status === "CONNECTED" ? (
              <div className="text-center space-y-1">
                <div className="text-sm font-semibold text-long">
                  {isTr ? "WhatsApp Bağlandı" : "WhatsApp Linked"}
                </div>
                <div className="font-mono text-xs text-muted">{bridgeStatus.phoneNumber}</div>
              </div>
            ) : (
              <div className="text-center space-y-2 px-4">
                <div className="text-xs text-ink font-medium">
                  {isTr
                    ? "WhatsApp'ı 5 saniyede bağlamak için QR Oluştur'a tıklayın"
                    : "Click Generate QR to link WhatsApp in 5 seconds"}
                </div>
                <div className="text-[11px] text-muted">
                  {isTr
                    ? "Eşleşme yapılana kadar uyarılar tam format ve gecikme günlüğüyle Demo Önizleme modunda çalışır."
                    : "Until paired, alerts run cleanly in Demo Preview mode with full formatting & latency logs."}
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={() => void connectQr()}
              className="h-8 rounded bg-long/20 hover:bg-long/30 border border-long/40 text-long text-xs font-semibold flex items-center justify-center gap-1.5"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>{isTr ? "QR Oluştur" : "Generate QR"}</span>
            </button>
            <button
              onClick={() => void disconnectWa()}
              className="h-8 rounded bg-elevated hover:bg-short/20 border border-hairline text-muted hover:text-short text-xs font-medium flex items-center justify-center gap-1.5"
            >
              <Unplug className="w-3.5 h-3.5" />
              <span>{isTr ? "Bağlantıyı Kes" : "Disconnect"}</span>
            </button>
          </div>
        </div>

        {/* Multi-Recipient Management */}
        <div className="lg:col-span-2 p-4 rounded bg-panel border border-hairline space-y-4">
          <div className="text-sm font-semibold text-ink">
            {isTr ? "Çoklu Alıcı Yönlendirme Kuralları" : "Multi-Recipient Routing Rules"}
          </div>

          <form onSubmit={addRecipient} className="grid grid-cols-1 md:grid-cols-4 gap-2.5">
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={isTr ? "Etiket (ör. VIP Masa)" : "Label (e.g. VIP Desk)"}
              className="h-8 px-2.5 rounded bg-canvas border border-hairline text-xs text-ink placeholder:text-muted focus:outline-none focus:border-gold"
            />
            <input
              value={phone}
              onChange={(e) => setPhone(e.target.value)}
              placeholder="+905551234567"
              className="h-8 px-2.5 rounded bg-canvas border border-hairline text-xs font-mono text-ink placeholder:text-muted focus:outline-none focus:border-gold"
            />
            <input
              type="number"
              min={50}
              max={100}
              value={minConf}
              onChange={(e) => setMinConf(Number(e.target.value))}
              className="h-8 px-2.5 rounded bg-canvas border border-hairline text-xs font-mono text-ink focus:outline-none focus:border-gold"
              title={isTr ? "Minimum güven skoru" : "Minimum confidence score"}
            />
            <button
              type="submit"
              className="h-8 px-3 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-xs font-semibold flex items-center justify-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5 text-long" />
              <span>{isTr ? "Alıcı Ekle" : "Add Recipient"}</span>
            </button>
          </form>

          <div className="flex flex-wrap gap-1.5">
            {PAIR_CHOICES.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => togglePair(p)}
                className={`px-2 py-0.5 rounded text-[11px] font-mono border ${
                  selectedPairs.includes(p)
                    ? "bg-gold/15 border-gold/50 text-gold"
                    : "bg-canvas border-hairline text-muted"
                }`}
              >
                {p === "ALL" && isTr ? "TÜMÜ" : p}
              </button>
            ))}
          </div>

          <div className="overflow-x-auto border border-hairline rounded">
            <div className="md:hidden p-2.5 space-y-2">
              {recipients.length === 0 ? (
                <div className="p-3 text-center text-xs text-muted">
                  {isTr ? "Henüz alıcı eklenmedi." : "No recipients added yet."}
                </div>
              ) : (
                recipients.map((r) => (
                  <div key={r.id} className="p-2.5 rounded-xl bg-canvas border border-hairline space-y-1.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="font-semibold text-ink truncate">{r.name}</div>
                        <div className="font-mono text-[11px] text-muted">{r.phone}</div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => void toggleRecipientEnabled(r)}
                          className={`px-2 py-1 rounded text-[10px] font-mono ${
                            r.enabled ? "bg-long/15 text-long" : "bg-elevated text-muted"
                          }`}
                        >
                          {r.enabled ? (isTr ? "AKTİF" : "ENABLED") : isTr ? "DURAKLATILDI" : "PAUSED"}
                        </button>
                        <button
                          type="button"
                          onClick={() => void deleteRecipient(r.id)}
                          className="p-1.5 rounded border border-hairline text-muted hover:text-short"
                          aria-label={`${r.name} sil`}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                      <span className="text-muted truncate">
                        {r.assigned_pairs.map((p) => (p === "ALL" && isTr ? "TÜMÜ" : p)).join(", ")}
                      </span>
                      <span className="text-gold shrink-0">&ge; {r.min_confidence}</span>
                    </div>
                  </div>
                ))
              )}
            </div>

            <table className="hidden md:table w-full text-left border-collapse text-xs">
              <thead className="bg-canvas text-muted border-b border-hairline">
                <tr>
                  <th className="py-2 px-3 font-medium">{isTr ? "Alıcı" : "Recipient"}</th>
                  <th className="py-2 px-2 font-medium">{isTr ? "Telefon" : "Phone"}</th>
                  <th className="py-2 px-2 font-medium">{isTr ? "Pariteler" : "Pairs"}</th>
                  <th className="py-2 px-2 font-medium text-right">{isTr ? "Min Skor" : "Min Score"}</th>
                  <th className="py-2 px-2 font-medium">{isTr ? "Durum" : "Active"}</th>
                  <th className="py-2 px-3 font-medium text-right">{isTr ? "Sil" : "Remove"}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/60">
                {recipients.map((r) => (
                  <tr key={r.id}>
                    <td className="py-2 px-3 font-medium text-ink">{r.name}</td>
                    <td className="py-2 px-2 font-mono text-muted">{r.phone}</td>
                    <td className="py-2 px-2 font-mono text-[11px] text-ink">
                      {r.assigned_pairs.map((p) => (p === "ALL" && isTr ? "TÜMÜ" : p)).join(", ")}
                    </td>
                    <td className="py-2 px-2 text-right font-mono text-gold">
                      &ge; {r.min_confidence}
                    </td>
                    <td className="py-2 px-2">
                      <button
                        onClick={() => void toggleRecipientEnabled(r)}
                        className={`px-2 py-0.5 rounded text-[10px] font-mono ${
                          r.enabled ? "bg-long/15 text-long" : "bg-elevated text-muted"
                        }`}
                      >
                        {r.enabled ? (isTr ? "AKTİF" : "ENABLED") : isTr ? "DURAKLATILDI" : "PAUSED"}
                      </button>
                    </td>
                    <td className="py-2 px-3 text-right">
                      <button
                        onClick={() => void deleteRecipient(r.id)}
                        className="p-1 text-muted hover:text-short"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Preview + Delivery Log */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="p-4 rounded bg-panel border border-hairline space-y-2">
          <div className="text-xs font-semibold text-ink">
            {isTr ? "Zengin Mesaj Önizlemesi" : "Rich Message Format Preview"}
          </div>
          <pre className="p-3 rounded bg-canvas border border-hairline text-[11px] font-mono text-ink whitespace-pre-wrap leading-relaxed">
            {previewMsg ||
              deliveries[0]?.message_preview ||
              (isTr
                ? "Anlık formatlı mesajı görmek için 'Test Sinyali Gönder' butonuna tıklayın."
                : "Click 'Send Test Signal (XAUUSD)' to preview and log an instant formatted dispatch.")}
          </pre>
        </div>

        <div className="lg:col-span-2 rounded bg-panel border border-hairline overflow-hidden">
          <div className="px-4 py-2.5 border-b border-hairline text-xs font-semibold text-ink">
            {isTr ? "Anlık İletim Denetim Günlüğü" : "Sub-Second Delivery Audit Log"}
          </div>
          <div className="overflow-x-auto max-h-64">
            <div className="md:hidden p-2.5 space-y-2">
              {deliveries.length === 0 ? (
                <div className="p-3 text-center text-xs text-muted">
                  {isTr ? "Henüz iletim kaydı yok." : "No deliveries recorded yet."}
                </div>
              ) : (
                deliveries.map((d) => (
                  <div key={d.id} className="p-2.5 rounded-xl bg-canvas border border-hairline space-y-1 text-xs font-mono">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-ink">{d.symbol}</span>
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] ${
                            d.status === "DELIVERED"
                              ? "bg-long/15 text-long"
                              : d.status === "DEMO_PREVIEW"
                                ? "bg-gold/15 text-gold"
                                : "bg-short/15 text-short"
                          }`}
                        >
                          {deliveryStatusText(d.status)}
                        </span>
                        <span className="text-[11px] text-long tabular-nums">{d.latency_ms} ms</span>
                      </div>
                    </div>
                    <div className="flex items-center justify-between gap-2 text-[11px] font-sans text-muted">
                      <span className="truncate">
                        <strong className="text-ink font-medium">{d.recipient_name}</strong> ({d.recipient_phone})
                      </span>
                      <span className="font-mono text-[10px] shrink-0">{d.mode}</span>
                    </div>
                  </div>
                ))
              )}
            </div>

            <table className="hidden md:table w-full text-left border-collapse text-xs">
              <thead className="bg-canvas text-muted border-b border-hairline sticky top-0">
                <tr>
                  <th className="py-2 px-3 font-medium">{isTr ? "Parite" : "Pair"}</th>
                  <th className="py-2 px-2 font-medium">{isTr ? "Alıcı" : "Recipient"}</th>
                  <th className="py-2 px-2 font-medium">{isTr ? "Mod" : "Mode"}</th>
                  <th className="py-2 px-2 font-medium">{isTr ? "Durum" : "Status"}</th>
                  <th className="py-2 px-3 font-medium text-right">{isTr ? "Gecikme" : "Latency"}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/60 font-mono">
                {deliveries.map((d) => (
                  <tr key={d.id}>
                    <td className="py-2 px-3 font-semibold text-ink">{d.symbol}</td>
                    <td className="py-2 px-2 font-sans text-ink">
                      {d.recipient_name}{" "}
                      <span className="font-mono text-muted text-[11px]">{d.recipient_phone}</span>
                    </td>
                    <td className="py-2 px-2 text-muted">{d.mode}</td>
                    <td className="py-2 px-2">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          d.status === "DELIVERED"
                            ? "bg-long/15 text-long"
                            : d.status === "DEMO_PREVIEW"
                              ? "bg-gold/15 text-gold"
                              : "bg-short/15 text-short"
                        }`}
                      >
                        {deliveryStatusText(d.status)}
                      </span>
                    </td>
                    <td className="py-2 px-3 text-right text-long tabular-nums">
                      {d.latency_ms} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}

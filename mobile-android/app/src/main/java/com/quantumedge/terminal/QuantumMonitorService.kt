package com.quantumedge.terminal

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class QuantumMonitorService : Service() {

    companion object {
        const val CHANNEL_ONGOING = "qe_ongoing_status"
        const val CHANNEL_ALERTS = "qe_high_alerts"
        const val GROUP_SIGNALS = "QUANTUM_SIGNALS"
        const val GROUP_TRADES = "QUANTUM_TRADES"
        const val ONGOING_NOTIFICATION_ID = 4101
        private const val KEY_LAST_SIG_ID = "last_notified_sig_id"
        private const val KEY_LAST_EVT_ID = "last_notified_evt_id"
        private const val PREFIX_LAST_DIR = "last_alert_dir_"
        private const val PREFIX_LAST_TS = "last_alert_ts_"

        fun signalNotificationId(symbol: String): Int {
            return 20000 + (symbol.hashCode() and 0x7FFF)
        }

        fun tradeNotificationId(symbol: String): Int {
            return 53000 + (symbol.hashCode() and 0x3FFF)
        }
    }

    private val loopLock = Any()
    private var scheduler: ScheduledExecutorService? = null
    private val isPolling = AtomicBoolean(false)

    override fun onCreate() {
        super.onCreate()
        ensureChannels()
        val initial = buildOngoingNotification("Canlı sunucu senkronize ediliyor...")
        val fgType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        } else {
            0
        }
        try {
            ServiceCompat.startForeground(this, ONGOING_NOTIFICATION_ID, initial, fgType)
        } catch (_: Exception) {
        }
        ensureSinglePollingLoop()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Singleton loop guard: never spawn a second scheduler if already active
        ensureSinglePollingLoop()
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        synchronized(loopLock) {
            scheduler?.shutdownNow()
            scheduler = null
        }
        isPolling.set(false)
        super.onDestroy()
    }

    private fun ensureSinglePollingLoop() {
        synchronized(loopLock) {
            val current = scheduler
            if (current != null && !current.isShutdown && !current.isTerminated) {
                return
            }
            val exec = Executors.newSingleThreadScheduledExecutor()
            scheduler = exec
            exec.scheduleWithFixedDelay({ pollDigestOnce() }, 2L, 12L, TimeUnit.SECONDS)
        }
    }

    private fun pollDigestOnce() {
        // Non-reentrant AtomicBoolean mutex prevents overlapping HTTP calls from firing duplicate alerts
        if (!isPolling.compareAndSet(false, true)) return
        var conn: HttpURLConnection? = null
        try {
            val prefs = getSharedPreferences(QuantumNativeBridge.PREFS_NAME, Context.MODE_PRIVATE)
            if (!prefs.getBoolean(QuantumNativeBridge.KEY_MONITORING_ENABLED, true)) {
                stopSelf()
                return
            }
            val base = (prefs.getString(
                QuantumNativeBridge.KEY_SERVER_URL,
                QuantumNativeBridge.DEFAULT_SERVER_URL
            ) ?: QuantumNativeBridge.DEFAULT_SERVER_URL).trim().trimEnd('/')

            val endpoint = URL("$base/api/mobile/digest")
            conn = (endpoint.openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 6000
                readTimeout = 6000
                setRequestProperty("Accept", "application/json")
            }
            if (conn.responseCode != 200) return
            val raw = BufferedReader(InputStreamReader(conn.inputStream)).use { it.readText() }
            val json = JSONObject(raw)
            if (!json.optBoolean("ok", false)) return

            val openCount = json.optInt("open_count", 0)
            val dailyPnl = json.optDouble("daily_pnl", 0.0)
            val sign = if (dailyPnl >= 0.0) "+" else ""
            val pnlStr = String.format(Locale.US, "%s$%.2f", sign, dailyPnl)
            val summary = "Açık: $openCount · Günlük K/Z: $pnlStr"

            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.notify(ONGOING_NOTIFICATION_ID, buildOngoingNotification(summary))

            val nowMs = System.currentTimeMillis()

            // 1. Deduplicated Qualified Signal Check with Persistent (symbol, direction) Cooldown
            val sigObj = json.optJSONObject("latest_qualified_signal")
            if (sigObj != null) {
                val sigId = sigObj.optString("id", "").trim()
                val sym = sigObj.optString("symbol", "").trim()
                val rawDir = sigObj.optString("direction", "").trim().uppercase(Locale.US)
                val prevSigId = prefs.getString(KEY_LAST_SIG_ID, null)

                if (sigId.isNotEmpty() && sym.isNotEmpty() && (rawDir == "BUY" || rawDir == "SELL")) {
                    if (prevSigId == null) {
                        // Cold start seed: record baseline without firing stale heads-up alert
                        prefs.edit()
                            .putString(KEY_LAST_SIG_ID, sigId)
                            .putString("$PREFIX_LAST_DIR$sym", rawDir)
                            .putLong("$PREFIX_LAST_TS$sym", nowMs)
                            .commit()
                    } else if (sigId != prevSigId) {
                        val lastDir = prefs.getString("$PREFIX_LAST_DIR$sym", null)
                        val lastTs = prefs.getLong("$PREFIX_LAST_TS$sym", 0L)
                        val cooldownMin = prefs.getInt(
                            QuantumNativeBridge.KEY_ALERT_COOLDOWN_MIN,
                            QuantumNativeBridge.DEFAULT_COOLDOWN_MINUTES
                        )

                        val sameDir = (lastDir != null && lastDir == rawDir)
                        val suppressedByCooldown = if (!sameDir) {
                            false // True trend reversal (BUY <-> SELL) always fires immediately
                        } else if (cooldownMin < 0) {
                            true // Direction-change-only mode ("Yalnızca Yön Değişiminde")
                        } else {
                            (nowMs - lastTs) < (cooldownMin.toLong() * 60_000L)
                        }

                        val notifySignals = prefs.getBoolean(QuantumNativeBridge.KEY_NOTIFY_SIGNALS, true)
                        val editor = prefs.edit().putString(KEY_LAST_SIG_ID, sigId)

                        if (!suppressedByCooldown && notifySignals) {
                            editor.putString("$PREFIX_LAST_DIR$sym", rawDir)
                            editor.putLong("$PREFIX_LAST_TS$sym", nowMs)
                            editor.commit()

                            val dirTr = if (rawDir == "BUY") "AL" else "SAT"
                            val conf = sigObj.optInt("confidence", 0)
                            val entry = sigObj.optDouble("entry_price", 0.0)
                            fireSlotAlert(
                                notifId = signalNotificationId(sym),
                                groupKey = GROUP_SIGNALS,
                                title = "⚡ Onaylı Sinyal: $sym $dirTr (%$conf)",
                                body = "Giriş: $entry — Kokpitte incelemek için dokunun."
                            )
                        } else {
                            editor.commit()
                        }
                    }
                }
            }

            // 2. Closed/Partial Trade Event Check (Single deterministic slot per symbol)
            val evtObj = json.optJSONObject("latest_trade_event")
            if (evtObj != null) {
                val evtId = evtObj.optString("id", "").trim()
                val sym = evtObj.optString("symbol", "").trim()
                val prevEvtId = prefs.getString(KEY_LAST_EVT_ID, null)
                if (evtId.isNotEmpty() && sym.isNotEmpty() && evtId != prevEvtId) {
                    prefs.edit().putString(KEY_LAST_EVT_ID, evtId).commit()
                    val notifyTrades = prefs.getBoolean(QuantumNativeBridge.KEY_NOTIFY_TRADES, true)
                    if (prevEvtId != null && notifyTrades) {
                        val status = evtObj.optString("status", "CLOSED")
                        val pnl = evtObj.optDouble("pnl_usd", 0.0)
                        val pSign = if (pnl >= 0) "+" else ""
                        fireSlotAlert(
                            notifId = tradeNotificationId(sym),
                            groupKey = GROUP_TRADES,
                            title = "📊 İşlem Sonucu: $sym ($status)",
                            body = "Net K/Z: $pSign$${String.format(Locale.US, "%.2f", pnl)}"
                        )
                    }
                }
            }
        } catch (_: Exception) {
        } finally {
            conn?.disconnect()
            isPolling.set(false)
        }
    }

    private fun ensureChannels() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val ongoing = NotificationChannel(
            CHANNEL_ONGOING,
            "QUANTUM EDGE Canlı Durum",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Açık pozisyon ve günlük K/Z canlı durum çubuğu"
            setShowBadge(false)
        }
        val alerts = NotificationChannel(
            CHANNEL_ALERTS,
            "QUANTUM EDGE Sinyal ve İşlem Uyarıları",
            NotificationManager.IMPORTANCE_HIGH
        ).apply {
            description = "Onaylı AL/SAT sinyalleri ve TP/SL bildirimleri"
            enableVibration(true)
        }
        nm.createNotificationChannel(ongoing)
        nm.createNotificationChannel(alerts)
    }

    private fun mainPendingIntent(): PendingIntent {
        val launch = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        return PendingIntent.getActivity(this, 0, launch, piFlags)
    }

    private fun buildOngoingNotification(text: String): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ONGOING)
            .setSmallIcon(R.drawable.ic_stat_quantum)
            .setContentTitle("⚡ QUANTUM EDGE")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setContentIntent(mainPendingIntent())
            .build()
    }

    private fun fireSlotAlert(notifId: Int, groupKey: String, title: String, body: String) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val alreadyVisible = try {
            nm.activeNotifications.any { it.id == notifId }
        } catch (_: Exception) {
            false
        }
        val notif = NotificationCompat.Builder(this, CHANNEL_ALERTS)
            .setSmallIcon(R.drawable.ic_stat_quantum)
            .setContentTitle(title)
            .setContentText(body)
            .setGroup(groupKey)
            .setOnlyAlertOnce(alreadyVisible)
            .setAutoCancel(true)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_MESSAGE)
            .setContentIntent(mainPendingIntent())
            .build()
        nm.notify(notifId, notif)
    }
}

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

class QuantumMonitorService : Service() {

    companion object {
        const val CHANNEL_ONGOING = "qe_ongoing_status"
        const val CHANNEL_ALERTS = "qe_high_alerts"
        const val ONGOING_NOTIFICATION_ID = 4101
        private const val KEY_LAST_SIG_ID = "last_notified_sig_id"
        private const val KEY_LAST_EVT_ID = "last_notified_evt_id"
    }

    private var scheduler: ScheduledExecutorService? = null
    private var alertSeq = 4200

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
        startPollingLoop()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        scheduler?.shutdownNow()
        scheduler = null
        super.onDestroy()
    }

    private fun startPollingLoop() {
        if (scheduler != null) return
        val exec = Executors.newSingleThreadScheduledExecutor()
        scheduler = exec
        exec.scheduleWithFixedDelay({ pollDigestOnce() }, 2L, 12L, TimeUnit.SECONDS)
    }

    private fun pollDigestOnce() {
        val prefs = getSharedPreferences(QuantumNativeBridge.PREFS_NAME, Context.MODE_PRIVATE)
        if (!prefs.getBoolean(QuantumNativeBridge.KEY_MONITORING_ENABLED, true)) {
            stopSelf()
            return
        }
        val base = (prefs.getString(
            QuantumNativeBridge.KEY_SERVER_URL,
            QuantumNativeBridge.DEFAULT_SERVER_URL
        ) ?: QuantumNativeBridge.DEFAULT_SERVER_URL).trim().trimEnd('/')

        var conn: HttpURLConnection? = null
        try {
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

            // 1. Check latest qualified signal
            val sigObj = json.optJSONObject("latest_qualified_signal")
            if (sigObj != null) {
                val sigId = sigObj.optString("id", "")
                val prevSigId = prefs.getString(KEY_LAST_SIG_ID, null)
                if (sigId.isNotEmpty() && sigId != prevSigId) {
                    prefs.edit().putString(KEY_LAST_SIG_ID, sigId).apply()
                    if (prevSigId != null) {
                        val sym = sigObj.optString("symbol", "")
                        val dir = if (sigObj.optString("direction", "BUY") == "BUY") "AL" else "SAT"
                        val conf = sigObj.optInt("confidence", 0)
                        val entry = sigObj.optDouble("entry_price", 0.0)
                        fireHighAlert(
                            "⚡ Onaylı Sinyal: $sym $dir (%$conf)",
                            "Giriş: $entry — Kokpitte incelemek için dokunun."
                        )
                    }
                }
            }

            // 2. Check latest closed/partial trade event
            val evtObj = json.optJSONObject("latest_trade_event")
            if (evtObj != null) {
                val evtId = evtObj.optString("id", "")
                val prevEvtId = prefs.getString(KEY_LAST_EVT_ID, null)
                if (evtId.isNotEmpty() && evtId != prevEvtId) {
                    prefs.edit().putString(KEY_LAST_EVT_ID, evtId).apply()
                    if (prevEvtId != null) {
                        val sym = evtObj.optString("symbol", "")
                        val status = evtObj.optString("status", "CLOSED")
                        val pnl = evtObj.optDouble("pnl_usd", 0.0)
                        val pSign = if (pnl >= 0) "+" else ""
                        fireHighAlert(
                            "📊 İşlem Sonucu: $sym ($status)",
                            "Net K/Z: $pSign$${String.format(Locale.US, "%.2f", pnl)}"
                        )
                    }
                }
            }
        } catch (_: Exception) {
        } finally {
            conn?.disconnect()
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

    private fun fireHighAlert(title: String, body: String) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val notif = NotificationCompat.Builder(this, CHANNEL_ALERTS)
            .setSmallIcon(R.drawable.ic_stat_quantum)
            .setContentTitle(title)
            .setContentText(body)
            .setAutoCancel(true)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_ALARM)
            .setContentIntent(mainPendingIntent())
            .build()
        nm.notify(alertSeq++, notif)
    }
}

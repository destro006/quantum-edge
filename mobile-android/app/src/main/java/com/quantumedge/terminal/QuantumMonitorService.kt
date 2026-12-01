package com.quantumedge.terminal

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import org.json.JSONArray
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

        private const val KEY_ACK_EVENT_UIDS = "ack_event_uids_v2"
        private const val KEY_ACK_BOOT_SEEDED = "ack_boot_seeded_v2"
        private const val PREFIX_LAST_DIR = "last_alert_dir_"
        private const val PREFIX_LAST_TS = "last_alert_ts_"
        private const val MAX_ACK_RING_SIZE = 200

        fun fallbackSlotId(symbol: String): Int {
            return 20000 + (symbol.hashCode() and 0x7FFF)
        }
    }

    private val loopLock = Any()
    private var scheduler: ScheduledExecutorService? = null
    private val isPolling = AtomicBoolean(false)
    @Volatile
    private var pollIntervalSec: Long = 15L

    override fun onCreate() {
        super.onCreate()
        ensureChannels()
        val initial = buildOngoingNotification("⚡ QUANTUM EDGE", "Canlı bulut sunucusu senkronize ediliyor...")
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
        // Singleton guard: never spawn duplicate parallel polling loops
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
            scheduleNextTick(exec, 2L)
        }
    }

    private fun scheduleNextTick(exec: ScheduledExecutorService, delaySec: Long) {
        if (exec.isShutdown || exec.isTerminated) return
        try {
            exec.schedule({
                pollDigestOnce()
                scheduleNextTick(exec, pollIntervalSec)
            }, delaySec.coerceIn(5L, 120L), TimeUnit.SECONDS)
        } catch (_: Exception) {
        }
    }

    private fun loadServerUrl(prefs: SharedPreferences): String {
        val custom = prefs.getString(QuantumNativeBridge.KEY_SERVER_URL, null)?.trim()
        if (!custom.isNullOrEmpty()) return custom.trimEnd('/')
        val legacy = prefs.getString(QuantumNativeBridge.LEGACY_KEY_SERVER_URL, null)?.trim()
        if (!legacy.isNullOrEmpty()) return legacy.trimEnd('/')
        return QuantumNativeBridge.DEFAULT_SERVER_URL
    }

    private fun loadAckRing(prefs: SharedPreferences): MutableList<String> {
        val raw = prefs.getString(KEY_ACK_EVENT_UIDS, null) ?: return mutableListOf()
        val out = mutableListOf<String>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val v = arr.optString(i, "").trim()
                if (v.isNotEmpty()) out.add(v)
            }
        } catch (_: Exception) {
        }
        return out
    }

    private fun saveAckRing(editor: SharedPreferences.Editor, ring: List<String>) {
        val trimmed = if (ring.size > MAX_ACK_RING_SIZE) {
            ring.subList(ring.size - MAX_ACK_RING_SIZE, ring.size)
        } else {
            ring
        }
        val arr = JSONArray()
        trimmed.forEach { arr.put(it) }
        editor.putString(KEY_ACK_EVENT_UIDS, arr.toString())
    }

    private fun pollDigestOnce() {
        // AtomicBoolean mutex guarantees zero overlapping HTTP polls
        if (!isPolling.compareAndSet(false, true)) return
        var conn: HttpURLConnection? = null
        try {
            val prefs = getSharedPreferences(QuantumNativeBridge.PREFS_NAME, Context.MODE_PRIVATE)
            if (!prefs.getBoolean(QuantumNativeBridge.KEY_MONITORING_ENABLED, true)) {
                stopSelf()
                return
            }

            val base = loadServerUrl(prefs)
            val ackRing = loadAckRing(prefs)
            val ackSet = ackRing.toMutableSet()
            val lastCursor = ackRing.takeLast(6).joinToString(",")
            val cooldownMin = prefs.getInt(
                QuantumNativeBridge.KEY_ALERT_COOLDOWN_MIN,
                QuantumNativeBridge.DEFAULT_COOLDOWN_MINUTES
            )

            val uri = Uri.parse("$base/api/mobile/digest").buildUpon()
                .appendQueryParameter("client_core_v", QuantumNativeBridge.CORE_VERSION.toString())
                .appendQueryParameter("cooldown_min", cooldownMin.toString())
                .apply {
                    if (lastCursor.isNotEmpty()) {
                        appendQueryParameter("last_ack_cursor", lastCursor)
                    }
                }
                .build()

            conn = (URL(uri.toString()).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 6000
                readTimeout = 6000
                setRequestProperty("Accept", "application/json")
            }
            if (conn.responseCode != 200) return
            val raw = BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { it.readText() }
            val json = JSONObject(raw)
            if (!json.optBoolean("ok", false)) return

            // 1. Server-driven poll cadence
            val nextPoll = json.optLong("poll_interval_sec", 15L)
            if (nextPoll in 5L..120L) {
                pollIntervalSec = nextPoll
            }

            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager

            // 2. Server-driven ongoing foreground bar
            val ongoingObj = json.optJSONObject("ongoing_bar")
            if (ongoingObj != null) {
                if (ongoingObj.optBoolean("enabled", true)) {
                    val barTitle = ongoingObj.optString("title", "⚡ QUANTUM EDGE")
                    val barBody = ongoingObj.optString("body", "")
                    nm.notify(ONGOING_NOTIFICATION_ID, buildOngoingNotification(barTitle, barBody))
                }
            } else {
                val openCount = json.optInt("open_count", 0)
                val dailyPnl = json.optDouble("daily_pnl", 0.0)
                val sign = if (dailyPnl >= 0.0) "+" else ""
                val summary = String.format(Locale.US, "Açık: %d · Günlük K/Z: %s$%.2f", openCount, sign, dailyPnl)
                nm.notify(ONGOING_NOTIFICATION_ID, buildOngoingNotification("⚡ QUANTUM EDGE", summary))
            }

            // 3. Server-driven slot cancellations (auto-clears expired signals / closed trades)
            val cancelArr = json.optJSONArray("cancel_slot_ids")
            if (cancelArr != null) {
                for (i in 0 until cancelArr.length()) {
                    val slotId = cancelArr.optInt(i, -1)
                    if (slotId > 0 && slotId != ONGOING_NOTIFICATION_ID) {
                        nm.cancel(slotId)
                    }
                }
            }

            // 4. Generic declarative push_cards executor with 200-UID persistent ring buffer
            val cardsArr = json.optJSONArray("push_cards") ?: return
            val bootSeeded = prefs.getBoolean(KEY_ACK_BOOT_SEEDED, false)
            val nowMs = System.currentTimeMillis()
            var ringDirty = false
            val editor = prefs.edit()

            if (!bootSeeded) {
                for (i in 0 until cardsArr.length()) {
                    val card = cardsArr.optJSONObject(i) ?: continue
                    val uid = card.optString("event_uid", "").trim()
                    val sym = card.optString("symbol", "").trim()
                    val dir = card.optString("direction", "").trim().uppercase(Locale.US)
                    if (uid.isNotEmpty() && ackSet.add(uid)) {
                        ackRing.add(uid)
                    }
                    if (sym.isNotEmpty() && (dir == "BUY" || dir == "SELL")) {
                        editor.putString("$PREFIX_LAST_DIR$sym", dir)
                        editor.putLong("$PREFIX_LAST_TS$sym", nowMs)
                    }
                }
                editor.putBoolean(KEY_ACK_BOOT_SEEDED, true)
                saveAckRing(editor, ackRing)
                editor.commit()
                return
            }

            val allowSignals = prefs.getBoolean(QuantumNativeBridge.KEY_NOTIFY_SIGNALS, true)
            val allowTrades = prefs.getBoolean(QuantumNativeBridge.KEY_NOTIFY_TRADES, true)

            for (i in 0 until cardsArr.length()) {
                val card = cardsArr.optJSONObject(i) ?: continue
                val uid = card.optString("event_uid", "").trim()
                if (uid.isEmpty() || ackSet.contains(uid)) continue

                val group = card.optString("group", GROUP_SIGNALS)
                val sym = card.optString("symbol", "").trim()
                val dir = card.optString("direction", "").trim().uppercase(Locale.US)
                val slotId = card.optInt("slot_id", if (sym.isNotEmpty()) fallbackSlotId(sym) else 20999)
                val title = card.optString("title", "⚡ QUANTUM EDGE")
                val body = card.optString("body", "")
                val deepLink = card.optString("deep_link", "/")
                val onlyAlertOnce = card.optBoolean("only_alert_once", true)
                val vibrate = card.optBoolean("vibrate", true)

                val isSignalCard = group == GROUP_SIGNALS || card.optString("kind") == "SIGNAL"
                var suppressed = false

                if (isSignalCard) {
                    if (!allowSignals) suppressed = true
                    if (!suppressed && sym.isNotEmpty() && (dir == "BUY" || dir == "SELL")) {
                        val lastDir = prefs.getString("$PREFIX_LAST_DIR$sym", null)
                        val lastTs = prefs.getLong("$PREFIX_LAST_TS$sym", 0L)
                        if (lastDir != null && lastDir == dir) {
                            suppressed = if (cooldownMin < 0) {
                                true
                            } else {
                                (nowMs - lastTs) < (cooldownMin.toLong() * 60_000L)
                            }
                        }
                    }
                } else if (!allowTrades) {
                    suppressed = true
                }

                ackSet.add(uid)
                ackRing.add(uid)
                ringDirty = true

                if (!suppressed) {
                    if (isSignalCard && sym.isNotEmpty() && (dir == "BUY" || dir == "SELL")) {
                        editor.putString("$PREFIX_LAST_DIR$sym", dir)
                        editor.putLong("$PREFIX_LAST_TS$sym", nowMs)
                    }
                    saveAckRing(editor, ackRing)
                    editor.commit()
                    ringDirty = false

                    fireDeclarativeCard(
                        nm = nm,
                        slotId = slotId,
                        groupKey = group,
                        title = title,
                        body = body,
                        deepLink = deepLink,
                        onlyAlertOnce = onlyAlertOnce,
                        vibrate = vibrate
                    )
                }
            }

            if (ringDirty) {
                saveAckRing(editor, ackRing)
                editor.commit()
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
            description = "Sunucu kontrollü AL/SAT sinyalleri ve işlem bildirimleri"
            enableVibration(true)
        }
        nm.createNotificationChannel(ongoing)
        nm.createNotificationChannel(alerts)
    }

    private fun pendingIntentForDeepLink(deepLink: String, requestCode: Int): PendingIntent {
        val launch = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            if (deepLink.isNotEmpty()) {
                putExtra(MainActivity.EXTRA_DEEP_LINK, deepLink)
            }
        }
        val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        return PendingIntent.getActivity(this, requestCode, launch, piFlags)
    }

    private fun buildOngoingNotification(title: String, text: String): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ONGOING)
            .setSmallIcon(R.drawable.ic_stat_quantum)
            .setContentTitle(title)
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setContentIntent(pendingIntentForDeepLink("/", 0))
            .build()
    }

    private fun fireDeclarativeCard(
        nm: NotificationManager,
        slotId: Int,
        groupKey: String,
        title: String,
        body: String,
        deepLink: String,
        onlyAlertOnce: Boolean,
        vibrate: Boolean
    ) {
        val alreadyVisible = try {
            nm.activeNotifications.any { it.id == slotId }
        } catch (_: Exception) {
            false
        }
        val builder = NotificationCompat.Builder(this, CHANNEL_ALERTS)
            .setSmallIcon(R.drawable.ic_stat_quantum)
            .setContentTitle(title)
            .setContentText(body)
            .setStyle(NotificationCompat.BigTextStyle().bigText(body))
            .setGroup(groupKey)
            .setOnlyAlertOnce(onlyAlertOnce && alreadyVisible)
            .setAutoCancel(true)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_MESSAGE)
            .setContentIntent(pendingIntentForDeepLink(deepLink, slotId))

        if (!vibrate) {
            builder.setSilent(true)
        }
        nm.notify(slotId, builder.build())
    }
}

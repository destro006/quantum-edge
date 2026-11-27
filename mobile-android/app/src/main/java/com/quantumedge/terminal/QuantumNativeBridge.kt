package com.quantumedge.terminal

import android.app.Activity
import android.app.DownloadManager
import android.app.NotificationManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.Settings
import android.view.WindowManager
import android.webkit.JavascriptInterface
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

class QuantumNativeBridge(private val activity: MainActivity) {

    companion object {
        const val PREFS_NAME = "quantum_edge_prefs"
        const val KEY_SERVER_URL = "custom_server_url"
        const val LEGACY_KEY_SERVER_URL = "server_url"
        const val KEY_MONITORING_ENABLED = "monitoring_enabled"
        const val KEY_NOTIFY_SIGNALS = "notify_qualified_signals"
        const val KEY_NOTIFY_TRADES = "notify_trade_events"
        const val KEY_ALERT_COOLDOWN_MIN = "alert_cooldown_minutes"
        const val DEFAULT_COOLDOWN_MINUTES = 45
        const val DEFAULT_SERVER_URL = "https://quantum-edge-terminal-production.up.railway.app"
        const val DEFAULT_HOST = "quantum-edge-terminal-production.up.railway.app"
        const val APP_VERSION = "2.2.0-OTA"
        const val CORE_VERSION = 2
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val prefs = activity.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    val hostTrusted = AtomicBoolean(true)
    @Volatile
    private var insetsJson: String = """{"top":0,"bottom":0,"left":0,"right":0,"nativeApplied":false}"""
    private var activeDownloadId: Long = -1L
    private var downloadReceiver: BroadcastReceiver? = null

    fun isUrlTrusted(url: String?): Boolean {
        val raw = (url ?: "").trim()
        if (raw.isEmpty()) return false
        if (raw.startsWith("file:///android_asset/")) return true
        val uri = try {
            Uri.parse(raw)
        } catch (_: Exception) {
            return false
        }
        val host = (uri.host ?: "").lowercase(Locale.US)
        if (host.isEmpty()) return false
        if (host == DEFAULT_HOST || host == "localhost" || host == "127.0.0.1" || host == "10.0.2.2") {
            return true
        }
        val customHost = try {
            Uri.parse(getServerUrl()).host?.lowercase(Locale.US) ?: ""
        } catch (_: Exception) {
            ""
        }
        return customHost.isNotEmpty() && host == customHost
    }

    private fun checkTrustedCaller(): Boolean = hostTrusted.get()

    @JavascriptInterface
    fun setServerUrl(url: String?) {
        if (!checkTrustedCaller()) return
        val cleaned = (url ?: "").trim().trimEnd('/')
        val effective = if (cleaned.isEmpty()) DEFAULT_SERVER_URL else cleaned
        prefs.edit()
            .putString(KEY_SERVER_URL, effective)
            .putString(LEGACY_KEY_SERVER_URL, effective)
            .apply()
        mainHandler.post {
            if (isMonitoringEnabled()) {
                startMonitorServiceSafely()
            }
            activity.loadLiveTargetUrl(effective)
        }
    }

    @JavascriptInterface
    fun getServerUrl(): String {
        val custom = prefs.getString(KEY_SERVER_URL, null)?.trim()
        if (!custom.isNullOrEmpty()) return custom.trimEnd('/')
        val legacy = prefs.getString(LEGACY_KEY_SERVER_URL, null)?.trim()
        if (!legacy.isNullOrEmpty()) return legacy.trimEnd('/')
        return DEFAULT_SERVER_URL
    }

    @JavascriptInterface
    fun setMonitoringEnabled(enabled: Boolean) {
        if (!checkTrustedCaller()) return
        prefs.edit().putBoolean(KEY_MONITORING_ENABLED, enabled).apply()
        mainHandler.post {
            if (enabled) {
                startMonitorServiceSafely()
            } else {
                try {
                    activity.stopService(Intent(activity, QuantumMonitorService::class.java))
                } catch (_: Exception) {
                }
            }
        }
    }

    @JavascriptInterface
    fun isMonitoringEnabled(): Boolean {
        return prefs.getBoolean(KEY_MONITORING_ENABLED, true)
    }

    @JavascriptInterface
    fun setSignalAlertsEnabled(enabled: Boolean) {
        if (!checkTrustedCaller()) return
        prefs.edit().putBoolean(KEY_NOTIFY_SIGNALS, enabled).apply()
    }

    @JavascriptInterface
    fun setTradeAlertsEnabled(enabled: Boolean) {
        if (!checkTrustedCaller()) return
        prefs.edit().putBoolean(KEY_NOTIFY_TRADES, enabled).apply()
    }

    @JavascriptInterface
    fun setAlertCooldownMinutes(minutes: Int) {
        if (!checkTrustedCaller()) return
        val normalized = when {
            minutes < 0 -> -1
            minutes <= 15 -> 15
            minutes <= 45 -> 45
            else -> 120
        }
        prefs.edit().putInt(KEY_ALERT_COOLDOWN_MIN, normalized).apply()
    }

    @JavascriptInterface
    fun getAlertCooldownMinutes(): Int {
        return prefs.getInt(KEY_ALERT_COOLDOWN_MIN, DEFAULT_COOLDOWN_MINUTES)
    }

    @JavascriptInterface
    fun clearActiveNotifications() {
        if (!checkTrustedCaller()) return
        mainHandler.post {
            try {
                val nm = activity.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
                nm?.activeNotifications?.forEach { sbn ->
                    if (sbn.id != QuantumMonitorService.ONGOING_NOTIFICATION_ID) {
                        nm.cancel(sbn.id)
                    }
                }
            } catch (_: Exception) {
            }
        }
    }

    @JavascriptInterface
    fun setKeepScreenOn(enabled: Boolean) {
        if (!checkTrustedCaller()) return
        mainHandler.post {
            if (enabled) {
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            } else {
                activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }
    }

    @JavascriptInterface
    fun triggerHaptic(kind: String?) {
        if (!checkTrustedCaller()) return
        try {
            val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = activity.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                vm?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                activity.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            }
            if (vibrator == null || !vibrator.hasVibrator()) return
            when (kind ?: "execute") {
                "killswitch" -> {
                    vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 35, 45, 55), -1))
                }
                "spotlight" -> {
                    vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 16, 36, 24), -1))
                }
                else -> {
                    vibrator.vibrate(VibrationEffect.createOneShot(18, VibrationEffect.DEFAULT_AMPLITUDE))
                }
            }
        } catch (_: Exception) {
        }
    }

    @JavascriptInterface
    fun getAppVersion(): String = APP_VERSION

    @JavascriptInterface
    fun getCoreVersion(): Int = CORE_VERSION

    @JavascriptInterface
    fun getSystemInsetsJson(): String = insetsJson

    fun updateSystemInsets(top: Int, bottom: Int, left: Int, right: Int, nativeApplied: Boolean) {
        insetsJson = """{"top":$top,"bottom":$bottom,"left":$left,"right":$right,"nativeApplied":$nativeApplied}"""
        activity.bridge?.webView?.post {
            activity.bridge?.webView?.evaluateJavascript(
                "window.dispatchEvent(new CustomEvent('qe:native-insets-updated'));",
                null
            )
        }
    }

    @JavascriptInterface
    fun installCoreUpdate(apkUrl: String?) {
        if (!checkTrustedCaller()) return
        val effectiveUrl = (apkUrl ?: "").trim().ifEmpty {
            "${getServerUrl()}/api/mobile/QuantumEdge-Android-Universal.apk"
        }
        mainHandler.post {
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !activity.packageManager.canRequestPackageInstalls()) {
                    val permIntent = Intent(
                        Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                        Uri.parse("package:${activity.packageName}")
                    ).apply { addFlags(Intent.FLAG_ACTIVITY_NEW_TASK) }
                    activity.startActivity(permIntent)
                    dispatchUpdateStatusToWeb("permission_required", "Lütfen 'Bu kaynaktan izin ver' seçeneğini açıp tekrar dokunun.")
                    return@post
                }

                val targetDir = activity.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: activity.filesDir
                val apkFile = File(targetDir, "QuantumEdge-Android-Universal.apk")
                if (apkFile.exists()) {
                    apkFile.delete()
                }

                val dm = activity.getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
                val req = DownloadManager.Request(Uri.parse(effectiveUrl))
                    .setTitle("QUANTUM EDGE Çekirdek Güncellemesi")
                    .setDescription("İmzalı evrensel APK indiriliyor...")
                    .setMimeType("application/vnd.android.package-archive")
                    .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE)
                    .setDestinationUri(Uri.fromFile(apkFile))

                unregisterReceiverSafely()
                val receiver = object : BroadcastReceiver() {
                    override fun onReceive(ctx: Context?, intent: Intent?) {
                        val completedId = intent?.getLongExtra(DownloadManager.EXTRA_DOWNLOAD_ID, -1L) ?: -1L
                        if (completedId != activeDownloadId) return
                        unregisterReceiverSafely()
                        launchPackageInstaller(apkFile)
                    }
                }
                downloadReceiver = receiver
                ContextCompat.registerReceiver(
                    activity,
                    receiver,
                    IntentFilter(DownloadManager.ACTION_DOWNLOAD_COMPLETE),
                    ContextCompat.RECEIVER_EXPORTED
                )
                activeDownloadId = dm.enqueue(req)
                dispatchUpdateStatusToWeb("downloading", "Çekirdek APK indiriliyor — tamamlandığında güncelleme penceresi açılacak.")
            } catch (e: Exception) {
                dispatchUpdateStatusToWeb("error", "Güncelleme başlatılamadı: ${e.message ?: "Bilinmeyen hata"}")
            }
        }
    }

    private fun launchPackageInstaller(apkFile: File) {
        try {
            if (!apkFile.exists() || apkFile.length() < 100_000L) {
                dispatchUpdateStatusToWeb("error", "İndirilen APK doğrulanamadı.")
                return
            }
            val contentUri = FileProvider.getUriForFile(
                activity,
                "${activity.packageName}.fileprovider",
                apkFile
            )
            val installIntent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(contentUri, "application/vnd.android.package-archive")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            activity.startActivity(installIntent)
            dispatchUpdateStatusToWeb("ready", "Android güncelleme ekranı açıldı — 'Güncelle' düğmesine dokunun.")
        } catch (e: Exception) {
            dispatchUpdateStatusToWeb("error", "Kurulum ekranı açılamadı: ${e.message ?: ""}")
        }
    }

    fun unregisterReceiverSafely() {
        val rec = downloadReceiver ?: return
        downloadReceiver = null
        try {
            activity.unregisterReceiver(rec)
        } catch (_: Exception) {
        }
    }

    private fun dispatchUpdateStatusToWeb(stage: String, message: String) {
        val safeMsg = message.replace("\\", "\\\\").replace("'", "\\'")
        activity.bridge?.webView?.evaluateJavascript(
            "window.dispatchEvent(new CustomEvent('qe:apk-update-status', { detail: { stage: '$stage', message: '$safeMsg' } }));",
            null
        )
    }

    fun startMonitorServiceSafely() {
        try {
            val intent = Intent(activity, QuantumMonitorService::class.java)
            ContextCompat.startForegroundService(activity, intent)
        } catch (_: Exception) {
        }
    }
}

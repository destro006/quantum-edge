package com.quantumedge.terminal

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.WindowManager
import android.webkit.JavascriptInterface
import androidx.core.content.ContextCompat

class QuantumNativeBridge(private val activity: Activity) {

    companion object {
        const val PREFS_NAME = "quantum_edge_prefs"
        const val KEY_SERVER_URL = "server_url"
        const val KEY_MONITORING_ENABLED = "monitoring_enabled"
        const val DEFAULT_SERVER_URL = "https://quantum-edge-terminal-production.up.railway.app"
        const val APP_VERSION = "2.0.0"
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val prefs = activity.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    @JavascriptInterface
    fun setServerUrl(url: String?) {
        val cleaned = (url ?: "").trim().trimEnd('/')
        val effective = if (cleaned.isEmpty()) DEFAULT_SERVER_URL else cleaned
        prefs.edit().putString(KEY_SERVER_URL, effective).apply()
        if (isMonitoringEnabled()) {
            mainHandler.post { startMonitorServiceSafely() }
        }
    }

    @JavascriptInterface
    fun getServerUrl(): String {
        return prefs.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL) ?: DEFAULT_SERVER_URL
    }

    @JavascriptInterface
    fun setMonitoringEnabled(enabled: Boolean) {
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
    fun setKeepScreenOn(enabled: Boolean) {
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
                    vibrator.vibrate(
                        VibrationEffect.createWaveform(longArrayOf(0, 35, 45, 55), -1)
                    )
                }
                "spotlight" -> {
                    vibrator.vibrate(
                        VibrationEffect.createWaveform(longArrayOf(0, 16, 36, 24), -1)
                    )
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

    fun startMonitorServiceSafely() {
        try {
            val intent = Intent(activity, QuantumMonitorService::class.java)
            ContextCompat.startForegroundService(activity, intent)
        } catch (_: Exception) {
        }
    }
}

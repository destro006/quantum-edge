package com.quantumedge.terminal

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.getcapacitor.BridgeActivity

class MainActivity : BridgeActivity() {

    private lateinit var nativeBridge: QuantumNativeBridge

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Institutional Obsidian (#080B0F) system bars with light status/nav icons
        val obsidian = Color.parseColor("#080B0F")
        window.statusBarColor = obsidian
        window.navigationBarColor = obsidian
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }

        nativeBridge = QuantumNativeBridge(this)

        bridge?.webView?.let { wv ->
            wv.setBackgroundColor(obsidian)
            wv.settings.apply {
                javaScriptEnabled = true
                domStorageEnabled = true
                mediaPlaybackRequiresUserGesture = false
            }
            wv.addJavascriptInterface(nativeBridge, "QuantumAndroid")
        }

        requestNotificationPermissionIfNeeded()
        if (nativeBridge.isMonitoringEnabled()) {
            nativeBridge.startMonitorServiceSafely()
        }
    }

    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                ActivityCompat.requestPermissions(
                    this,
                    arrayOf(Manifest.permission.POST_NOTIFICATIONS),
                    1001
                )
            }
        }
    }
}

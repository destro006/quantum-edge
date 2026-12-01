package com.quantumedge.terminal

import android.Manifest
import android.app.DownloadManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.webkit.CookieManager
import android.webkit.URLUtil
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.widget.Toast
import android.view.View
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.getcapacitor.BridgeActivity
import com.getcapacitor.BridgeWebViewClient

class MainActivity : BridgeActivity() {

    companion object {
        const val EXTRA_DEEP_LINK = "qe_deep_link"
        private const val OFFLINE_ASSET_URL = "file:///android_asset/offline_shell.html"
    }

    private lateinit var nativeBridge: QuantumNativeBridge

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val obsidian = Color.parseColor("#080B0F")
        WindowCompat.setDecorFitsSystemWindows(window, true)
        window.statusBarColor = obsidian
        window.navigationBarColor = obsidian
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }
        hideStatusBar()

        nativeBridge = QuantumNativeBridge(this)

        val contentRoot: View? = findViewById(android.R.id.content)
        contentRoot?.setBackgroundColor(obsidian)
        if (contentRoot != null) {
            ViewCompat.setOnApplyWindowInsetsListener(contentRoot) { v, windowInsets ->
                val bars = windowInsets.getInsets(
                    WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
                )
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
                nativeBridge.updateSystemInsets(bars.top, bars.bottom, bars.left, bars.right, true)
                WindowInsetsCompat.CONSUMED
            }
            ViewCompat.requestApplyInsets(contentRoot)
        }

        bridge?.webView?.let { wv ->
            wv.setBackgroundColor(obsidian)
            wv.settings.apply {
                javaScriptEnabled = true
                domStorageEnabled = true
                cacheMode = WebSettings.LOAD_DEFAULT
                mediaPlaybackRequiresUserGesture = false
                // Keep two-finger gestures inside the chart instead of zooming the entire WebView.
                setSupportZoom(false)
                builtInZoomControls = false
                displayZoomControls = false
                if (!userAgentString.contains("QuantumEdgeAndroid")) {
                    userAgentString = "$userAgentString QuantumEdgeAndroid/2.2"
                }
            }
            wv.addJavascriptInterface(nativeBridge, "QuantumAndroid")

            // Native DownloadManager bridge for .TXT audit/profit reports, .JSON brain backups & APK updates
            wv.setDownloadListener { url, userAgent, contentDisposition, mimeType, _ ->
                if (url.isNullOrBlank()) return@setDownloadListener
                try {
                    val uri = Uri.parse(url)
                    val fileName = URLUtil.guessFileName(url, contentDisposition, mimeType)
                    val req = DownloadManager.Request(uri).apply {
                        setMimeType(mimeType)
                        addRequestHeader("User-Agent", userAgent ?: "")
                        CookieManager.getInstance().getCookie(url)?.let { cookie ->
                            if (cookie.isNotBlank()) addRequestHeader("Cookie", cookie)
                        }
                        setTitle(fileName)
                        setDescription("Quantum Edge Rapor / Yedek İndiriliyor")
                        setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
                        setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, fileName)
                    }
                    val dm = getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
                    dm.enqueue(req)
                    Toast.makeText(
                        this@MainActivity,
                        "📥 Dosya İndirilenler klasörüne kaydedildi: $fileName",
                        Toast.LENGTH_LONG
                    ).show()
                } catch (_: Exception) {
                    try {
                        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                    } catch (_: Exception) {
                        Toast.makeText(
                            this@MainActivity,
                            "⚠️ İndirme başlatılamadı. Rapor penceresinden Kopyala / Paylaş kullanabilirsiniz.",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }

            // Wrap Capacitor's BridgeWebViewClient to enforce trusted-host JS bridge guard & Offline Shield
            wv.webViewClient = object : BridgeWebViewClient(bridge) {

                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                    val urlStr = request.url?.toString() ?: return false
                    if (nativeBridge.isUrlTrusted(urlStr)) {
                        nativeBridge.hostTrusted.set(true)
                        return false
                    }
                    return try {
                        startActivity(Intent(Intent.ACTION_VIEW, request.url))
                        true
                    } catch (_: Exception) {
                        true
                    }
                }

                override fun onPageStarted(view: WebView, url: String, favicon: Bitmap?) {
                    nativeBridge.hostTrusted.set(nativeBridge.isUrlTrusted(url))
                    super.onPageStarted(view, url, favicon)
                }

                override fun onReceivedError(
                    view: WebView,
                    request: WebResourceRequest,
                    error: WebResourceError
                ) {
                    if (request.isForMainFrame) {
                        val reqUrl = request.url?.toString() ?: ""
                        if (!reqUrl.startsWith("file:///android_asset/")) {
                            val target = Uri.encode(nativeBridge.getServerUrl())
                            view.loadUrl("$OFFLINE_ASSET_URL?target=$target")
                            return
                        }
                    }
                    super.onReceivedError(view, request, error)
                }

                override fun onReceivedHttpError(
                    view: WebView,
                    request: WebResourceRequest,
                    errorResponse: WebResourceResponse
                ) {
                    if (request.isForMainFrame && errorResponse.statusCode in listOf(502, 503, 504)) {
                        val target = Uri.encode(nativeBridge.getServerUrl())
                        view.loadUrl("$OFFLINE_ASSET_URL?target=$target")
                        return
                    }
                    super.onReceivedHttpError(view, request, errorResponse)
                }
            }
        }

        // Load Live OTA server URL (honoring custom_server_url override or notification deep_link)
        val initialDeepLink = intent?.getStringExtra(EXTRA_DEEP_LINK)
        val baseServer = nativeBridge.getServerUrl()
        if (!initialDeepLink.isNullOrBlank()) {
            loadLiveTargetUrl(resolveDeepLinkUrl(baseServer, initialDeepLink))
        } else if (baseServer != QuantumNativeBridge.DEFAULT_SERVER_URL) {
            loadLiveTargetUrl(baseServer)
        }

        requestNotificationPermissionIfNeeded()
        if (nativeBridge.isMonitoringEnabled()) {
            nativeBridge.startMonitorServiceSafely()
        }
    }

    /**
     * Full-screen app: the Android status bar (clock, battery, notification icons) is hidden. A swipe down
     * from the top edge shows it briefly; it hides again on its own. Navigation buttons stay visible.
     */
    private fun hideStatusBar() {
        WindowInsetsControllerCompat(window, window.decorView).apply {
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            hide(WindowInsetsCompat.Type.statusBars())
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        // Dialogs, the notification shade and app switching can bring the bar back
        if (hasFocus) hideStatusBar()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        val deepLink = intent.getStringExtra(EXTRA_DEEP_LINK)
        if (!deepLink.isNullOrBlank()) {
            loadLiveTargetUrl(resolveDeepLinkUrl(nativeBridge.getServerUrl(), deepLink))
        }
    }

    override fun onDestroy() {
        if (::nativeBridge.isInitialized) {
            nativeBridge.unregisterReceiverSafely()
        }
        super.onDestroy()
    }

    fun loadLiveTargetUrl(targetUrl: String) {
        val wv = bridge?.webView ?: return
        nativeBridge.hostTrusted.set(nativeBridge.isUrlTrusted(targetUrl))
        wv.loadUrl(targetUrl)
    }

    private fun resolveDeepLinkUrl(baseServer: String, deepLink: String): String {
        val trimmed = deepLink.trim()
        if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
            return trimmed
        }
        val cleanBase = baseServer.trimEnd('/')
        val cleanPath = if (trimmed.startsWith("/")) trimmed else "/$trimmed"
        return "$cleanBase$cleanPath"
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

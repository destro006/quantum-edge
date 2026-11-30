/* Quantum Edge PWA & Daily 3-Mode Arena Mobile Notification Service Worker */

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("push", (event) => {
  let payload = {
    title_tr: "📊 Quantum Edge Günlük 3-Mod Karne",
    body_tr: "Günlük Keskin Nişancı · Dengeli · Aktif mod kâr/zarar raporu hazır.",
    click_url: "/test?tab=arena",
    id: "qe-daily-push",
  };
  try {
    if (event.data) {
      const parsed = event.data.json();
      if (parsed && typeof parsed === "object") {
        payload = { ...payload, ...parsed };
      }
    }
  } catch {
    try {
      payload.body_tr = event.data ? event.data.text() : payload.body_tr;
    } catch {
      // keep default body
    }
  }

  event.waitUntil(
    self.registration.showNotification(payload.title_tr || "Quantum Edge 3-Mod Arena", {
      body: payload.body_tr || "",
      icon: "/icon.svg",
      badge: "/icon.svg",
      tag: payload.id || "qe-arena-daily",
      renotify: true,
      vibrate: [180, 80, 180],
      data: { url: payload.click_url || "/test?tab=arena" },
    })
  );
});

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "SHOW_ARENA_NOTIFICATION" && msg.payload) {
    const p = msg.payload;
    event.waitUntil(
      self.registration.showNotification(
        p.title_tr || "📊 Quantum Edge Günlük 3-Mod Karne",
        {
          body: p.body_tr || "",
          icon: "/icon.svg",
          badge: "/icon.svg",
          tag: p.id || "qe-arena-daily",
          renotify: true,
          vibrate: [180, 80, 180],
          data: { url: p.click_url || "/test?tab=arena" },
        }
      )
    );
  }
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || "/test";
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clientList) => {
      for (let i = 0; i < clientList.length; i += 1) {
        const client = clientList[i];
        if (client && "focus" in client) {
          client.navigate(targetUrl).catch(() => {});
          return client.focus();
        }
      }
      if (self.clients.openWindow) {
        return self.clients.openWindow(targetUrl);
      }
      return undefined;
    })
  );
});

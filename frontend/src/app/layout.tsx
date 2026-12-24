import type { Metadata, Viewport } from "next";
import { GlobalSpecialistRoot } from "@/components/assistant/GlobalSpecialistRoot";
import { AuthProvider } from "@/components/auth/AuthProvider";
import "./globals.css";

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 5,
  viewportFit: "cover",
  themeColor: "#080B0F",
};

export const metadata: Metadata = {
  title: "QUANTUM EDGE | Çoklu Piyasa Kantitatif & İşlem Terminali",
  description:
    "Kurumsal düzeyde çoklu piyasa teknik analizi, yapay zekâ makro haber duygusu, WhatsApp uyarıları ve korumalı otomatik işlem terminali.",
  manifest: "/manifest.webmanifest",
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "Quantum Edge",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="tr">
      <body className="font-sans antialiased bg-canvas text-ink selection:bg-gold/25 selection:text-ink">
        <AuthProvider>
          {children}
          <GlobalSpecialistRoot />
        </AuthProvider>
      </body>
    </html>
  );
}

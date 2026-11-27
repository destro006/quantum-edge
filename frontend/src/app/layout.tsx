import type { Metadata } from "next";
import { GlobalSpecialistRoot } from "@/components/assistant/GlobalSpecialistRoot";
import "./globals.css";

export const metadata: Metadata = {
  title: "QUANTUM EDGE | Çoklu Piyasa Kantitatif & İşlem Terminali",
  description:
    "Kurumsal düzeyde çoklu piyasa teknik analizi, yapay zekâ makro haber duygusu, WhatsApp uyarıları ve korumalı otomatik işlem terminali.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="tr">
      <body className="font-sans antialiased bg-canvas text-ink selection:bg-gold/25 selection:text-ink">
        {children}
        <GlobalSpecialistRoot />
      </body>
    </html>
  );
}

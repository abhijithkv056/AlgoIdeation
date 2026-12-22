import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AlgoIdeation — NSE 500 Backtest Studio",
  description: "Intraday NSE 500 backtesting dashboard connected to Python FastAPI backend",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}

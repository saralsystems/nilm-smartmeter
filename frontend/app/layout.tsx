import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NILM Dashboard - Real-Time Appliance Detection",
  description: "Interactive smart meter disaggregation visualization for Indian households",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}

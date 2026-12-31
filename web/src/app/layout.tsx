import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "StreamMind — Linear-Time Mamba With Hand-Written Triton Kernels",
  description:
    "Interactive scaling explorer, parallel scan visualizer, kernel anatomy, and recall benchmarks for StreamMind.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark scroll-smooth">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}

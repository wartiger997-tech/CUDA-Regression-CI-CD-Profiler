import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CUDA CI Profiler — PyTorch Performance Regression Control",
  description:
    "Streaming torch.profiler ingestion, baseline/candidate diffing, bottleneck analysis and CI regression gates for PyTorch/CUDA.",
  applicationName: "CUDA CI Profiler",
  keywords: ["CUDA", "PyTorch", "profiler", "CI", "regression", "GPU", "performance"],
};

export const viewport: Viewport = {
  themeColor: "#05070d",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-ink-950 text-slate-200 antialiased">
        {children}
      </body>
    </html>
  );
}
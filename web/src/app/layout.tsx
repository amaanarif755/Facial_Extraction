import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FaceFind — Find Your Event Photos",
  description:
    "Drop a selfie to retrieve your Culrav fest DSLR photos in milliseconds using SCRFD-10G, ArcFace R50, and FAISS.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#03040a",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Outfit:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=Share+Tech+Mono&family=JetBrains+Mono:wght@400;500;600&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>
        <div className="aurora-backdrop" aria-hidden="true">
          <div className="aurora-orb a" />
          <div className="aurora-orb b" />
          <div className="aurora-orb c" />
        </div>
        <main className="ff-shell">{children}</main>
      </body>
    </html>
  );
}

import type { MatchItem } from "./types";

/**
 * Resize an uploaded mobile/DSLR image directly in the browser via Canvas
 * before sending it to the Python ML API (~20x smaller payload on campus 4G).
 */
export async function compressSelfieForUpload(
  file: File,
  maxSide = 1280,
  quality = 0.88
): Promise<{ blob: Blob; previewUrl: string; name: string }> {
  const safeName = file.name ? file.name.replace(/\.[^.]+$/, "") + ".jpg" : "selfie.jpg";

  try {
    let source: ImageBitmap | HTMLImageElement;
    let width = 0;
    let height = 0;

    if (typeof createImageBitmap === "function") {
      try {
        source = await createImageBitmap(file, { imageOrientation: "from-image" });
      } catch {
        source = await createImageBitmap(file);
      }
      width = source.width;
      height = source.height;
    } else {
      const objUrl = URL.createObjectURL(file);
      source = await new Promise<HTMLImageElement>((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = objUrl;
      });
      width = source.naturalWidth || source.width;
      height = source.naturalHeight || source.height;
      URL.revokeObjectURL(objUrl);
    }

    const longest = Math.max(width, height, 1);
    const scale = longest > maxSide ? maxSide / longest : 1;
    const targetW = Math.max(1, Math.round(width * scale));
    const targetH = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return { blob: file, previewUrl: URL.createObjectURL(file), name: file.name || safeName };
    }
    ctx.drawImage(source, 0, 0, targetW, targetH);

    if ("close" in source && typeof source.close === "function") {
      source.close();
    }

    const jpegBlob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", quality)
    );

    if (!jpegBlob) {
      return { blob: file, previewUrl: URL.createObjectURL(file), name: file.name || safeName };
    }

    return {
      blob: jpegBlob,
      previewUrl: URL.createObjectURL(jpegBlob),
      name: safeName,
    };
  } catch {
    return { blob: file, previewUrl: URL.createObjectURL(file), name: file.name || safeName };
  }
}

export function buildMatchesCsv(matches: MatchItem[]): string {
  const esc = (v: string | number) => `"${String(v).replaceAll('"', '""')}"`;
  const header = ["Rank", "Tier", "Event Folder", "File Name", "Match Confidence"].map(esc).join(",");
  let bestRank = 0;
  let possibleRank = 0;
  const rows = matches.map((m) => {
    const rank = m.tier === "best" ? ++bestRank : ++possibleRank;
    const tierLbl = m.tier === "best" ? "Best Match" : "Possible Match";
    return [rank, tierLbl, m.folder, m.file_name, `${m.score_percent}%`].map(esc).join(",");
  });
  return [header, ...rows].join("\n");
}

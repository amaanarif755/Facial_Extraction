"use client";

import React, { useEffect, useRef } from "react";

export interface LightboxPhoto {
  src: string;
  caption: string;
  scoreLabel: string;
  downloadName: string;
}

interface Props {
  photos: LightboxPhoto[];
  index: number | null;
  onChangeIndex: (next: number) => void;
  onClose: () => void;
}

export function LightboxModal({ photos, index, onChangeIndex, onClose }: Props) {
  const touchStart = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const isOpen = index !== null && photos.length > 0;
  const safeIdx = isOpen ? ((index % photos.length) + photos.length) % photos.length : 0;
  const current = isOpen ? photos[safeIdx] : null;

  useEffect(() => {
    if (!isOpen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
      else if (ev.key === "ArrowLeft" && photos.length > 1) onChangeIndex(safeIdx - 1);
      else if (ev.key === "ArrowRight" && photos.length > 1) onChangeIndex(safeIdx + 1);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [isOpen, safeIdx, photos.length, onChangeIndex, onClose]);

  if (!isOpen || !current) return null;

  return (
    <div
      className="ff-lightbox"
      role="dialog"
      aria-modal="true"
      aria-label="Zoomed photo preview"
      onTouchStart={(ev) => {
        if (ev.touches.length === 1) {
          touchStart.current = { x: ev.touches[0].clientX, y: ev.touches[0].clientY };
        }
      }}
      onTouchEnd={(ev) => {
        if (ev.changedTouches.length !== 1) return;
        const dx = ev.changedTouches[0].clientX - touchStart.current.x;
        const dy = ev.changedTouches[0].clientY - touchStart.current.y;
        if (dy > 70 && Math.abs(dy) > Math.abs(dx)) {
          onClose();
        } else if (photos.length > 1 && Math.abs(dx) > 55 && Math.abs(dx) > Math.abs(dy)) {
          onChangeIndex(safeIdx + (dx < 0 ? 1 : -1));
        }
      }}
    >
      <div className="ff-lb-top">
        <div className="ff-lb-info">
          <div className="ff-lb-caption">{current.caption}</div>
          <div className="ff-lb-count">
            {current.scoreLabel} · {safeIdx + 1} / {photos.length}
          </div>
        </div>
        <div className="ff-lb-actions">
          <a className="ff-lb-save" href={current.src} download={current.downloadName}>
            &#8595; Save
          </a>
          <button type="button" className="ff-lb-close" aria-label="Close zoomed photo" onClick={onClose}>
            &#10005;
          </button>
        </div>
      </div>

      <div
        className="ff-lb-stage"
        onClick={(ev) => {
          if (ev.target === ev.currentTarget) onClose();
        }}
      >
        {photos.length > 1 && (
          <button
            type="button"
            className="ff-lb-nav ff-lb-prev"
            aria-label="Previous photo"
            onClick={(ev) => {
              ev.stopPropagation();
              onChangeIndex(safeIdx - 1);
            }}
          >
            &#8249;
          </button>
        )}
        <img className="ff-lb-img" src={current.src} alt={current.caption} />
        {photos.length > 1 && (
          <button
            type="button"
            className="ff-lb-nav ff-lb-next"
            aria-label="Next photo"
            onClick={(ev) => {
              ev.stopPropagation();
              onChangeIndex(safeIdx + 1);
            }}
          >
            &#8250;
          </button>
        )}
        <div className="ff-lb-hint">Tap &#10005;, swipe down, or tap background to close</div>
      </div>
    </div>
  );
}

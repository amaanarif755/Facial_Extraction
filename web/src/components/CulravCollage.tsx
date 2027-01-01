import React from "react";

const MOSAIC_CARDS = [
  { src: "/assets/hero_mosaic/01_stage_call.jpg", label: "Natyamanch · Stage", slot: "slot-1" },
  { src: "/assets/hero_mosaic/02_crimson_act.jpg", label: "Crimson Ensemble", slot: "slot-2" },
  { src: "/assets/hero_mosaic/03_duologue.jpg", label: "Stage Duologue", slot: "slot-3" },
  { src: "/assets/hero_mosaic/04_mono_sync.jpg", label: "Monochrome Sync", slot: "slot-4" },
  { src: "/assets/hero_mosaic/05_classical.jpg", label: "Desi Sync · Grace", slot: "slot-5" },
  { src: "/assets/hero_mosaic/06_bhangra.jpg", label: "Bhangra Finale", slot: "slot-6" },
  { src: "/assets/hero_mosaic/07_dsc_0275.jpg", label: "Nukkad · Spotlight", slot: "slot-7" },
  { src: "/assets/hero_mosaic/08_silhouette.jpg", label: "Shadow Theatre", slot: "slot-8" },
  { src: "/assets/hero_mosaic/09_crimson.jpg", label: "Crimson Stage", slot: "slot-9" },
  { src: "/assets/hero_mosaic/10_dance.jpg", label: "Stage Ensemble", slot: "slot-10" },
  { src: "/assets/hero_mosaic/11_mhm_lens.jpg", label: "Behind the Lens", slot: "slot-11" },
  { src: "/assets/hero_mosaic/12_neon_split.jpg", label: "Dual-Tone Act", slot: "slot-12" },
];

export function CulravCollage() {
  return (
    <section className="ff-mosaic-wrap">
      <div className="ff-mosaic-head">
        <span className="ff-mosaic-kicker">Culrav Moments · Through the Lens</span>
        <span className="ff-mosaic-sub">Live drama, stage lights &amp; unfiltered energy</span>
      </div>
      <div className="ff-mosaic-strip">
        {MOSAIC_CARDS.map((card) => (
          <div key={card.slot} className={`ff-mosaic-card ${card.slot}`}>
            <img className="ff-mosaic-img" src={card.src} alt={card.label} loading="lazy" />
            <div className="ff-mosaic-tag">
              <span>{card.label}</span>
              <span className="ff-mosaic-dot" />
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

import React from "react";

export function Hero() {
  return (
    <section className="ff-hero-stage">
      <div className="ff-hero-top">
        <div className="ff-hero-top-left">
          <a
            className="ff-github-pill"
            href="https://github.com/amaanarif755"
            target="_blank"
            rel="noopener noreferrer"
            title="GitHub: @amaanarif755"
          >
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" />
            </svg>
            <span>amaanarif755</span>
          </a>
          <span className="ff-eyebrow">Culrav Photo Search</span>
        </div>
        <span className="ff-culrav26-callout">
          <span className="ff-culrav26-callout-dot" />
          <span className="ff-culrav26-callout-text">Upcoming · Culrav &#39;26</span>
        </span>
      </div>

      <h1 className="ff-hero-title">
        Media House of MNNIT (MHM)
        <br />
        Leftover Work <span className="ff-hero-emoji">😝</span>
      </h1>

      <p className="ff-hero-lead">
        Your fest photos, found in seconds. Drop one selfie—FaceFind scans thousands of fest frames
        so you stop looking like a background NPC.
        <span className="ff-sab-lite">Sab lite hai.</span>
      </p>

      <div className="ff-step-grid">
        <div className="ff-step-card">
          <div className="ff-step-num">Step 01</div>
          <div className="ff-step-name">Pick Your Fest</div>
          <div className="ff-step-desc">Select Culrav &#39;25 (or &#39;26 Soon)</div>
        </div>
        <div className="ff-step-card">
          <div className="ff-step-num">Step 02</div>
          <div className="ff-step-name">Upload Your Angles</div>
          <div className="ff-step-desc">Add Front, Left &amp; Right selfies</div>
        </div>
        <div className="ff-step-card">
          <div className="ff-step-num">Step 03</div>
          <div className="ff-step-name">Neural Search</div>
          <div className="ff-step-desc">Model scans thousands of stage shots</div>
        </div>
        <div className="ff-step-card">
          <div className="ff-step-num">Step 04</div>
          <div className="ff-step-name">Get Photos &amp; CSV</div>
          <div className="ff-step-desc">Download .zip previews &amp; file list</div>
        </div>
      </div>
    </section>
  );
}

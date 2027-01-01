"use client";

import React, { useState } from "react";
import { logEvent, submitFeedbackApi } from "@/lib/api";

const VERDICT_OPTIONS = [
  { label: "Found My Photos", code: "nailed_it" },
  { label: "Mixed in Someone Else", code: "missed_few" },
  { label: "Didn't Find Me", code: "missed_all" },
] as const;

const MISS_REASONS = [
  "Wrong person / look-alike matched",
  "Side angle / stage drama",
  "Dark / colored lighting",
  "Crowd / far away",
  "Blurry selfie",
];

const STAR_OPTIONS = [5, 4, 3, 2, 1];

interface Props {
  sessionId: string;
  searchId: string;
  mode: string;
  utmSource: string | null;
  folderOptions: string[];
  zeroMatch: boolean;
  lockedExtraCount: number;
  shareUrl: string;
  submittedMessage: string | null;
  onSubmitted: (msg: string) => void;
}

export function ReviewGateCard({
  sessionId,
  searchId,
  mode,
  utmSource,
  folderOptions,
  zeroMatch,
  lockedExtraCount,
  shareUrl,
  submittedMessage,
  onSubmitted,
}: Props) {
  const [verdictCode, setVerdictCode] = useState<string>(zeroMatch ? "missed_all" : "nailed_it");
  const [reasonTag, setReasonTag] = useState<string>("");
  const [eventFolder, setEventFolder] = useState<string>("");
  const [rating, setRating] = useState<number | null>(null);
  const [reviewText, setReviewText] = useState<string>("");
  const [warning, setWarning] = useState<string>("");
  const [submitting, setSubmitting] = useState(false);
  const [copied, setCopied] = useState(false);

  const promptTitle = zeroMatch
    ? "Didn't spot yourself? Tell us what happened."
    : lockedExtraCount > 0
      ? `Unlock ${lockedExtraCount} more photo(s) — rate your Top 10!`
      : "Got your photos? Drop a quick review.";

  const promptSub = zeroMatch
    ? "A 5-second note tells us which stage lights or angles to tune next."
    : lockedExtraCount > 0
      ? "Give a quick star rating below to unlock See More & Low-Light / Side-Angle matches."
      : "Your quick rating & 1-line note directly helps us tune FaceFind for Culrav '26.";

  async function handleSubmit() {
    if (rating === null) {
      setWarning("Please pick a star rating (1–5 ★) before submitting.");
      return;
    }
    setWarning("");
    setSubmitting(true);
    const res = await submitFeedbackApi({
      session_id: sessionId,
      search_id: searchId,
      mode,
      verdict: verdictCode,
      reason_tag: reasonTag || null,
      event_folder: eventFolder || null,
      rating,
      review_text: reviewText.trim() || null,
      utm_source: utmSource,
    });
    setSubmitting(false);
    onSubmitted(res.message);
  }

  async function handleCopyShare() {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(shareUrl);
      }
      setCopied(true);
      logEvent({
        session_id: sessionId,
        search_id: searchId,
        event_name: "share_clicked",
        mode,
        action_target: "student_share",
        utm_source: utmSource,
      });
      setTimeout(() => setCopied(false), 2200);
    } catch {
      // ignore clipboard restrictions
    }
  }

  return (
    <>
      <div className="ff-glass-card">
        {submittedMessage ? (
          <div className="ff-cat-card">
            <div className="ff-cat-frame">
              <img className="ff-cat-portrait" src="/assets/thankyou_cat.png" alt="Thank you cat" />
              <div className="ff-cat-caption">Thank you!</div>
            </div>
            <div>
              <h3 style={{ margin: "0 0 6px" }}>Thank you — review saved!</h3>
              <p className="bento-copy" style={{ margin: 0 }}>
                {submittedMessage}
              </p>
            </div>
          </div>
        ) : (
          <div className="ff-cat-card">
            <div className="ff-cat-frame">
              <img className="ff-cat-portrait" src="/assets/review_cat.jpg" alt="Please leave a review" />
              <div className="ff-cat-caption">5-sec review, please!</div>
            </div>
            <div>
              <h3 style={{ margin: "0 0 4px" }}>{promptTitle}</h3>
              <p className="bento-copy" style={{ margin: "0 0 12px" }}>
                {promptSub}
              </p>

              <div className="bento-kicker">How did these results do?</div>
              <div className="ff-radio-row">
                {VERDICT_OPTIONS.map((opt) => (
                  <button
                    key={opt.code}
                    type="button"
                    className={`ff-radio-chip ${verdictCode === opt.code ? "selected" : ""}`}
                    onClick={() => setVerdictCode(opt.code)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              {(verdictCode === "missed_few" || verdictCode === "missed_all") && (
                <div className="bento-grid-2" style={{ marginBottom: 10 }}>
                  <div>
                    <div className="bento-kicker">What happened? (Optional)</div>
                    <select className="ff-select" value={reasonTag} onChange={(e) => setReasonTag(e.target.value)}>
                      <option value="">(Skip)</option>
                      {MISS_REASONS.map((r) => (
                        <option key={r} value={r}>
                          {r}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <div className="bento-kicker">Which event? (Optional)</div>
                    <select className="ff-select" value={eventFolder} onChange={(e) => setEventFolder(e.target.value)}>
                      <option value="">(Any / Not sure)</option>
                      {Array.from(new Set(folderOptions))
                        .sort()
                        .map((f) => (
                          <option key={f} value={f}>
                            {f}
                          </option>
                        ))}
                    </select>
                  </div>
                </div>
              )}

              <div className="bento-kicker">Rate Your Results *</div>
              <div className="ff-radio-row">
                {STAR_OPTIONS.map((star) => (
                  <button
                    key={star}
                    type="button"
                    className={`ff-radio-chip ${rating === star ? "selected" : ""}`}
                    onClick={() => {
                      setRating(star);
                      setWarning("");
                    }}
                  >
                    {star} ★
                  </button>
                ))}
              </div>

              <div className="bento-kicker">One quick line (Optional, max 200 chars)</div>
              <textarea
                className="ff-textarea"
                rows={2}
                maxLength={200}
                value={reviewText}
                onChange={(e) => setReviewText(e.target.value)}
                placeholder="e.g., Found my Natyamanch photos cleanly (or had a look-alike in frame 4)"
              />

              {warning && <div className="ff-alert warn">{warning}</div>}

              <button type="button" className="ff-primary-btn" disabled={submitting} onClick={handleSubmit}>
                {submitting
                  ? "Submitting..."
                  : lockedExtraCount > 0
                    ? `Submit Rating & Unlock ${lockedExtraCount} More Photos`
                    : "Submit Review"}
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="ff-glass-card">
        <div className="ff-share-row">
          <div>
            <strong>Share With Your Crew</strong>
            <div className="bento-copy" style={{ fontSize: "0.78rem" }}>
              Save friends from scrolling thousands of Drive photos.
            </div>
          </div>
          <div className="ff-share-box">{shareUrl}</div>
          <button type="button" className="ff-secondary-btn" onClick={handleCopyShare}>
            {copied ? "Copied Link" : "Copy Share Link"}
          </button>
        </div>
      </div>
    </>
  );
}

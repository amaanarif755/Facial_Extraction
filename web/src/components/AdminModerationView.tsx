"use client";

import React, { useState } from "react";
import {
  adminDeleteFeedbackApi,
  adminExportCsvApi,
  adminFetchFeedbackApi,
  adminSetApprovedApi,
  adminVerifyApi,
} from "@/lib/api";
import type { AdminFeedbackRow } from "@/lib/types";

export function AdminModerationView() {
  const [pin, setPin] = useState("");
  const [unlockedPin, setUnlockedPin] = useState<string | null>(null);
  const [rows, setRows] = useState<AdminFeedbackRow[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function refreshRows(activePin: string) {
    const data = await adminFetchFeedbackApi(activePin);
    setRows(data);
  }

  async function handleUnlock(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const ok = await adminVerifyApi(pin);
      if (!ok) {
        setError("Invalid admin PIN.");
      } else {
        setUnlockedPin(pin);
        await refreshRows(pin);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not unlock admin view.");
    } finally {
      setBusy(false);
    }
  }

  async function handleToggleApprove(row: AdminFeedbackRow) {
    if (!unlockedPin) return;
    await adminSetApprovedApi(unlockedPin, row.id, !row.approved);
    await refreshRows(unlockedPin);
  }

  async function handleDelete(rowId: number) {
    if (!unlockedPin) return;
    await adminDeleteFeedbackApi(unlockedPin, rowId);
    await refreshRows(unlockedPin);
  }

  async function handleExport(table: "events" | "feedback") {
    if (!unlockedPin) return;
    const csv = await adminExportCsvApi(unlockedPin, table);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `facefind_${table}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="ff-glass-card">
      <h2 style={{ margin: "0 0 6px" }}>FaceFind Admin Moderation</h2>
      {!unlockedPin ? (
        <form onSubmit={handleUnlock} style={{ maxWidth: 360 }}>
          <p className="bento-copy">Enter ANALYTICS_PIN to moderate reviews and export telemetry CSVs.</p>
          <input
            type="password"
            className="ff-input"
            value={pin}
            onChange={(e) => setPin(e.target.value)}
            placeholder="Admin PIN"
          />
          {error && <div className="ff-alert error">{error}</div>}
          <button type="submit" className="ff-primary-btn" disabled={busy}>
            {busy ? "Verifying..." : "Unlock Admin View"}
          </button>
        </form>
      ) : (
        <div>
          <div className="ff-dl-row" style={{ marginBottom: 14 }}>
            <button type="button" className="ff-secondary-btn" onClick={() => handleExport("events")}>
              Export Events CSV
            </button>
            <button type="button" className="ff-secondary-btn" onClick={() => handleExport("feedback")}>
              Export Feedback CSV
            </button>
            <button
              type="button"
              className="ff-secondary-btn"
              onClick={() => {
                setUnlockedPin(null);
                setRows([]);
              }}
            >
              Lock Admin Session
            </button>
          </div>

          {rows.length === 0 ? (
            <div className="bento-copy">No feedback rows found yet.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {rows.map((r) => (
                <div className="bento-card" key={r.id}>
                  <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                    <div>
                      <div className="bento-kicker">
                        #{r.id} · {r.mode || "FaceFind"} · {r.verdict} {r.rating ? `· ${r.rating}★` : ""}
                        {r.approved ? " · APPROVED" : " · PENDING"}
                      </div>
                      <div className="bento-copy" style={{ color: "#f8fafc" }}>
                        {r.review_text || "(No text comment)"}
                        {r.reason_tag ? ` — Reason: ${r.reason_tag}` : ""}
                        {r.event_folder ? ` · Event: ${r.event_folder}` : ""}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      <button type="button" className="ff-secondary-btn" onClick={() => handleToggleApprove(r)}>
                        {r.approved ? "Hide" : "Approve"}
                      </button>
                      <button type="button" className="ff-secondary-btn" onClick={() => handleDelete(r.id)}>
                        Delete
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

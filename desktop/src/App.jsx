import React, { useEffect, useLayoutEffect, useRef, useState } from "react";

const ENGINE_URL = "http://127.0.0.1:8000";

// Friction thresholds for the plain-English live status.
const MODERATE_AT = 58;
const HIGH_AT = 75;

const COLORS = {
  offline: "#64748b",
  learning: "#60a5fa",
  calm: "#10b981",
  hesitant: "#f59e0b",
  tense: "#f05a28",
};

const RATING_COLORS = {
  "Smooth Call": COLORS.calm,
  "A Few Doubtful Moments": COLORS.hesitant,
  "Needs Follow-Up": COLORS.tense,
};

function getLiveStatus({ connected, calibrated, friction }) {
  if (!connected) return { label: "Offline", color: COLORS.offline };
  if (!calibrated) return { label: "Learning voice...", color: COLORS.learning };
  if (friction < MODERATE_AT) return { label: "Calm & Clear", color: COLORS.calm };
  if (friction < HIGH_AT) return { label: "Slight Hesitation", color: COLORS.hesitant };
  return { label: "High Tension", color: COLORS.tense };
}

async function postJSON(path) {
  const res = await fetch(`${ENGINE_URL}${path}`, { method: "POST" });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body;
}

export default function App() {
  const [connected, setConnected] = useState(false);
  const [mode, setMode] = useState("solo");
  const [switching, setSwitching] = useState(false);
  const [calibrated, setCalibrated] = useState(false);
  const [friction, setFriction] = useState(0);
  const [activeNudge, setActiveNudge] = useState(null);

  // Post-Call Summary drawer
  const [view, setView] = useState("live"); // "live" | "summary"
  const [debrief, setDebrief] = useState(null);
  const [debriefLoading, setDebriefLoading] = useState(false);
  const [debriefError, setDebriefError] = useState("");
  const [copied, setCopied] = useState(false);
  const [resetting, setResetting] = useState(false);

  const wrapperRef = useRef(null);
  const smoothedFriction = useRef(0);

  // ---- Live telemetry over WebSocket
  useEffect(() => {
    let ws;
    let nudgeTimer;
    let reconnectTimer;
    let disposed = false;

    function connect() {
      ws = new WebSocket(ENGINE_URL.replace("http", "ws") + "/ws");

      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        if (!disposed) reconnectTimer = setTimeout(connect, 2000);
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type !== "telemetry") return;

        setMode(data.mode || "solo");
        setCalibrated(Boolean(data.calibrated));

        // Updates arrive 5 times a second. Rise quickly so the label is timely, but never on a
        // single update, and fall slowly so it doesn't flicker.
        const raw = Number(data.friction_score) || 0;
        const previous = smoothedFriction.current;
        const weight = raw > previous ? 0.55 : 0.3;
        smoothedFriction.current = data.calibrated ? previous + (raw - previous) * weight : 0;
        setFriction(Math.round(smoothedFriction.current));

        if (data.nudge) {
          setActiveNudge(data.nudge);
          clearTimeout(nudgeTimer);
          nudgeTimer = setTimeout(() => setActiveNudge(null), 6500);
        }
      };
    }

    connect();
    return () => {
      disposed = true;
      if (ws) ws.close();
      clearTimeout(nudgeTimer);
      clearTimeout(reconnectTimer);
    };
  }, []);

  // ---- Keep the Electron window exactly as tall as the pill (compact, nudge, or drawer)
  useLayoutEffect(() => {
    const el = wrapperRef.current;
    if (!el || !window.subtell?.resizeHUD) return;
    const report = () => window.subtell.resizeHUD(el.offsetHeight);
    report();
    const observer = new ResizeObserver(report);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // ---- Actions
  async function handleModeSwitch(targetMode) {
    if (switching || targetMode === mode) return;
    setSwitching(true);
    try {
      const data = await postJSON(`/mode/${targetMode}`);
      setMode(data.mode || targetMode);
      setCalibrated(false);
      smoothedFriction.current = 0;
      setFriction(0);
      setActiveNudge(null);
    } catch (err) {
      console.error("Failed to switch mode:", err);
    } finally {
      setSwitching(false);
    }
  }

  async function loadDebrief() {
    setDebriefLoading(true);
    setDebriefError("");
    setCopied(false);
    try {
      setDebrief(await postJSON("/debrief"));
    } catch (err) {
      console.error("Failed to load summary:", err);
      setDebriefError("Couldn't reach Subtell. Is the engine running?");
    } finally {
      setDebriefLoading(false);
    }
  }

  function toggleSummary() {
    if (view === "summary") {
      setView("live");
      return;
    }
    setView("summary");
    loadDebrief();
  }

  async function copyFollowUp() {
    if (!debrief?.follow_up) return;
    try {
      if (window.subtell?.copyText) await window.subtell.copyText(debrief.follow_up);
      else await navigator.clipboard.writeText(debrief.follow_up);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error("Copy failed:", err);
    }
  }

  async function startNewCall() {
    if (resetting) return;
    setResetting(true);
    try {
      await postJSON("/reset");
      setDebrief(null);
      setDebriefError("");
      setActiveNudge(null);
      setCalibrated(false);
      smoothedFriction.current = 0;
      setFriction(0);
      setView("live");
    } catch (err) {
      console.error("Failed to reset:", err);
      setDebriefError("Couldn't start a new call. Is the engine running?");
    } finally {
      setResetting(false);
    }
  }

  // ---- Render
  const status = getLiveStatus({ connected, calibrated, friction });
  const showNudge = view === "live" && activeNudge;
  const showSummary = view === "summary";

  return (
    <div ref={wrapperRef} style={styles.wrapper}>
      <div
        style={{
          ...styles.pill,
          ...(showNudge ? styles.pillNudge : {}),
          ...(showSummary ? styles.pillSummary : {}),
        }}
      >
        {/* Top Status Bar */}
        <div style={styles.headerRow}>
          {/* Drag the pill by grabbing the SUBTELL logo on the left */}
          <div style={styles.brandGroup} title="Drag to move">
            <span style={{ ...styles.dot, backgroundColor: status.color }} />
            <span style={styles.brandText}>SUBTELL</span>
          </div>

          <span style={{ ...styles.statusText, color: status.color }}>{status.label}</span>

          {/* Clickable Mode Switcher */}
          <div style={styles.modeToggle}>
            <button
              type="button"
              onClick={() => handleModeSwitch("solo")}
              style={{ ...styles.modeBtn, ...(mode === "solo" ? styles.modeBtnActive : {}) }}
            >
              Me (Solo)
            </button>
            <button
              type="button"
              onClick={() => handleModeSwitch("call")}
              style={{ ...styles.modeBtn, ...(mode === "call" ? styles.modeBtnActive : {}) }}
            >
              Live Call
            </button>
          </div>

          <button
            type="button"
            onClick={toggleSummary}
            style={{ ...styles.summaryBtn, ...(showSummary ? styles.summaryBtnActive : {}) }}
          >
            Summary
          </button>
        </div>

        {/* Live AI Coaching Nudge */}
        {showNudge && (
          <div style={styles.section}>
            <div style={styles.topicBadge}>{activeNudge.topic || "Heads up"}</div>
            <div style={styles.nudgeTitle}>{activeNudge.nudge}</div>
            <div style={styles.bodyText}>{activeNudge.reason}</div>
          </div>
        )}

        {/* Post-Call Summary Drawer */}
        {showSummary && (
          <div style={styles.section}>
            <div style={styles.drawerTitleRow}>
              <span style={styles.drawerTitle}>Post-Call Summary</span>
              <button type="button" onClick={() => setView("live")} style={styles.closeBtn} aria-label="Close summary">
                ✕
              </button>
            </div>

            {debriefLoading && <div style={styles.mutedText}>Putting your summary together...</div>}

            {!debriefLoading && debriefError && (
              <div>
                <div style={styles.errorText}>{debriefError}</div>
                <button type="button" onClick={loadDebrief} style={styles.secondaryBtn}>
                  Try Again
                </button>
              </div>
            )}

            {!debriefLoading && !debriefError && debrief && (
              <>
                <div
                  style={{
                    ...styles.ratingChip,
                    color: RATING_COLORS[debrief.rating] || "#e2e8f0",
                    borderColor: RATING_COLORS[debrief.rating] || "rgba(255,255,255,0.3)",
                  }}
                >
                  {debrief.rating}
                </div>
                <div style={styles.takeaway}>{debrief.takeaway}</div>

                <div style={styles.subheading}>
                  {mode === "solo" ? "Moments you hesitated" : "Moments they hesitated"}
                </div>
                {debrief.moments?.length ? (
                  <ul style={styles.momentList}>
                    {debrief.moments.map((m, i) => (
                      <li key={`${m.time}-${i}`} style={styles.momentItem}>
                        <div style={styles.momentMeta}>
                          <span style={styles.momentTime}>{m.time}</span>
                          <span style={styles.momentTopic}>{m.topic}</span>
                        </div>
                        <div style={styles.bodyText}>{m.note}</div>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div style={styles.mutedText}>No hesitant moments were picked up.</div>
                )}

                <div style={styles.subheading}>Suggested follow-up</div>
                <div style={styles.followUpBox}>{debrief.follow_up}</div>

                <div style={styles.actionRow}>
                  <button type="button" onClick={copyFollowUp} style={styles.primaryBtn}>
                    {copied ? "Copied!" : "Copy Follow-Up"}
                  </button>
                  <button type="button" onClick={startNewCall} disabled={resetting} style={styles.secondaryBtn}>
                    {resetting ? "Resetting..." : "New Call"}
                  </button>
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

const noDrag = { WebkitAppRegion: "no-drag" };

const styles = {
  wrapper: {
    width: "100vw",
    boxSizing: "border-box",
    display: "flex",
    justifyContent: "center",
    padding: "0 20px 24px", // room for the pill's shadow inside the transparent window
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Inter', sans-serif",
    userSelect: "none",
  },
  pill: {
    width: "460px",
    boxSizing: "border-box",
    background: "rgba(15, 18, 25, 0.92)",
    backdropFilter: "blur(16px)",
    border: "1px solid rgba(255, 255, 255, 0.14)",
    borderRadius: "22px",
    color: "#ffffff",
    padding: "8px 10px 8px 12px",
    boxShadow: "0 8px 20px rgba(0, 0, 0, 0.45)",
    transition: "border-color 0.3s ease",
  },
  pillNudge: {
    border: "1px solid rgba(245, 158, 11, 0.55)",
  },
  pillSummary: {
    borderRadius: "18px",
    paddingBottom: "12px",
  },
  headerRow: {
    display: "flex",
    alignItems: "center",
    fontSize: "12px",
    gap: "8px",
  },
  brandGroup: {
    display: "flex",
    alignItems: "center",
    gap: "6px",
    WebkitAppRegion: "drag",
    cursor: "grab",
    padding: "4px 4px",
  },
  dot: {
    width: "8px",
    height: "8px",
    borderRadius: "50%",
    transition: "background-color 0.4s ease",
  },
  brandText: {
    fontWeight: 700,
    letterSpacing: "0.08em",
    fontSize: "11px",
    color: "#e2e8f0",
  },
  statusText: {
    flex: 1,
    fontWeight: 600,
    fontSize: "12px",
    whiteSpace: "nowrap",
    transition: "color 0.4s ease",
  },
  modeToggle: {
    ...noDrag,
    display: "flex",
    background: "rgba(255, 255, 255, 0.08)",
    borderRadius: "12px",
    padding: "2px",
  },
  modeBtn: {
    ...noDrag,
    background: "transparent",
    border: "none",
    color: "#94a3b8",
    fontSize: "11px",
    fontWeight: 600,
    padding: "4px 9px",
    borderRadius: "10px",
    cursor: "pointer",
    whiteSpace: "nowrap",
    transition: "all 0.2s",
  },
  modeBtnActive: {
    background: "#2563eb",
    color: "#ffffff",
  },
  summaryBtn: {
    ...noDrag,
    background: "rgba(255, 255, 255, 0.08)",
    border: "1px solid rgba(255, 255, 255, 0.12)",
    color: "#e2e8f0",
    fontSize: "11px",
    fontWeight: 600,
    padding: "4px 10px",
    borderRadius: "12px",
    cursor: "pointer",
  },
  summaryBtnActive: {
    background: "#e2e8f0",
    color: "#0f1219",
  },
  section: {
    marginTop: "10px",
    padding: "10px 4px 0",
    borderTop: "1px solid rgba(255, 255, 255, 0.1)",
  },
  topicBadge: {
    display: "inline-block",
    fontSize: "10px",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: "#fbbf24",
    marginBottom: "4px",
  },
  nudgeTitle: {
    fontSize: "15px",
    fontWeight: 700,
    color: "#ffffff",
    marginBottom: "3px",
  },
  bodyText: {
    fontSize: "12px",
    color: "#cbd5e1",
    lineHeight: 1.4,
  },
  mutedText: {
    fontSize: "12px",
    color: "#94a3b8",
    padding: "4px 0",
  },
  errorText: {
    fontSize: "12px",
    color: "#fca5a5",
    marginBottom: "8px",
  },
  drawerTitleRow: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    marginBottom: "8px",
  },
  drawerTitle: {
    fontSize: "13px",
    fontWeight: 700,
    color: "#f8fafc",
  },
  closeBtn: {
    ...noDrag,
    background: "transparent",
    border: "none",
    color: "#94a3b8",
    fontSize: "12px",
    cursor: "pointer",
    padding: "2px 6px",
  },
  ratingChip: {
    display: "inline-block",
    fontSize: "12px",
    fontWeight: 700,
    padding: "3px 10px",
    borderRadius: "999px",
    border: "1px solid",
    marginBottom: "6px",
  },
  takeaway: {
    fontSize: "13px",
    color: "#f1f5f9",
    lineHeight: 1.45,
    marginBottom: "10px",
  },
  subheading: {
    fontSize: "10px",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: "#94a3b8",
    margin: "8px 0 6px",
  },
  momentList: {
    listStyle: "none",
    margin: 0,
    padding: 0,
    maxHeight: "170px",
    overflowY: "auto",
  },
  momentItem: {
    padding: "6px 0",
    borderBottom: "1px solid rgba(255, 255, 255, 0.06)",
  },
  momentMeta: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    marginBottom: "2px",
  },
  momentTime: {
    fontSize: "11px",
    color: "#94a3b8",
    fontVariantNumeric: "tabular-nums",
  },
  momentTopic: {
    fontSize: "10px",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.05em",
    color: "#fbbf24",
  },
  followUpBox: {
    fontSize: "12px",
    color: "#e2e8f0",
    lineHeight: 1.45,
    background: "rgba(255, 255, 255, 0.06)",
    border: "1px solid rgba(255, 255, 255, 0.08)",
    borderRadius: "10px",
    padding: "8px 10px",
    userSelect: "text",
    cursor: "text",
  },
  actionRow: {
    display: "flex",
    gap: "8px",
    marginTop: "10px",
  },
  primaryBtn: {
    ...noDrag,
    flex: 1,
    background: "#2563eb",
    border: "none",
    color: "#ffffff",
    fontSize: "12px",
    fontWeight: 600,
    padding: "7px 10px",
    borderRadius: "10px",
    cursor: "pointer",
  },
  secondaryBtn: {
    ...noDrag,
    flex: 1,
    background: "rgba(255, 255, 255, 0.08)",
    border: "1px solid rgba(255, 255, 255, 0.14)",
    color: "#e2e8f0",
    fontSize: "12px",
    fontWeight: 600,
    padding: "7px 10px",
    borderRadius: "10px",
    cursor: "pointer",
  },
};

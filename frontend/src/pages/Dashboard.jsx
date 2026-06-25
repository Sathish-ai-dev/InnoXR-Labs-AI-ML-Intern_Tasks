import React, { useState, useEffect, useRef, useCallback } from "react";
import { Play, Square, Video, Shield, UserCheck, Upload, Camera, CameraOff } from "lucide-react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, PieChart, Pie, Cell } from "recharts";

// ─── Constants ───────────────────────────────────────────────────────────────
const WS_URL = () => {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = `${window.location.hostname || "localhost"}:8000`;
  return `${protocol}//${host}/api/v1/ws/stream`;
};
const API_DETECT = "http://localhost:8000/api/v1/detect";
const FRAME_INTERVAL_MS = 80; // ~12 FPS for webcam push

// ─── Dashboard Component ─────────────────────────────────────────────────────
function Dashboard() {
  // ── Stream states ──
  const [mode, setMode] = useState("idle"); // "idle" | "webcam" | "server"
  const [annotatedImage, setAnnotatedImage] = useState(null);
  const [activePersons, setActivePersons] = useState([]);
  const [recentDetections, setRecentDetections] = useState([]);
  const [stats, setStats] = useState({ totalCount: 0, newCount: 0, reidCount: 0 });
  const [webcamError, setWebcamError] = useState(null);

  // ── Chart states ──
  const [bodyTypeData, setBodyTypeData] = useState([
    { name: "Slim", value: 0 },
    { name: "Average", value: 0 },
    { name: "Athletic", value: 0 },
    { name: "Heavy", value: 0 }
  ]);
  const [colorData, setColorData] = useState([]);

  // ── Refs ──
  const wsRef = useRef(null);
  const fileInputRef = useRef(null);
  const videoRef = useRef(null);          // hidden <video> element for webcam
  const captureCanvasRef = useRef(null);  // off-screen canvas for frame grab
  const frameTimerRef = useRef(null);     // setInterval handle

  // ─────────────────────────────────────────────────────────────────────────
  // WebSocket helpers
  // ─────────────────────────────────────────────────────────────────────────
  const connectWS = useCallback((onOpen) => {
    const ws = new WebSocket(WS_URL());
    wsRef.current = ws;

    ws.onopen = () => onOpen && onOpen(ws);
    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.annotated_image) setAnnotatedImage(data.annotated_image);
        if (data.persons) { setActivePersons(data.persons); processMetadata(data.persons); }
      } catch (_) {}
    };
    ws.onerror = () => stopAll();
    ws.onclose = () => stopAll();
    return ws;
  }, []);

  const sendFrame = useCallback((ws, canvas, video) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const ctx = canvas.getContext("2d");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const base64 = canvas.toDataURL("image/jpeg", 0.7);
    ws.send(JSON.stringify({ image: base64 }));
  }, []);

  // ─────────────────────────────────────────────────────────────────────────
  // WEBCAM mode
  // ─────────────────────────────────────────────────────────────────────────
  const startWebcam = useCallback(async () => {
    setWebcamError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "environment" },
        audio: false
      });

      const video = videoRef.current;
      video.srcObject = stream;
      await video.play();

      // Wait until video has valid dimensions
      await new Promise((resolve) => {
        video.onloadedmetadata = resolve;
        if (video.readyState >= 2) resolve();
      });

      // Create off-screen capture canvas
      const canvas = document.createElement("canvas");
      captureCanvasRef.current = canvas;

      // Connect WS
      connectWS((ws) => {
        setMode("webcam");
        // Send frames at FRAME_INTERVAL_MS
        frameTimerRef.current = setInterval(() => sendFrame(ws, canvas, video), FRAME_INTERVAL_MS);
      });
    } catch (err) {
      setWebcamError(
        err.name === "NotAllowedError"
          ? "Camera permission denied. Please allow camera access in your browser settings."
          : `Could not access webcam: ${err.message}`
      );
    }
  }, [connectWS, sendFrame]);

  // ─────────────────────────────────────────────────────────────────────────
  // SERVER stream mode (backend captures its own webcam / video file)
  // ─────────────────────────────────────────────────────────────────────────
  const startServerStream = useCallback(() => {
    connectWS(() => setMode("server"));
  }, [connectWS]);

  // ─────────────────────────────────────────────────────────────────────────
  // Stop everything
  // ─────────────────────────────────────────────────────────────────────────
  const stopAll = useCallback(() => {
    // Stop frame timer
    if (frameTimerRef.current) { clearInterval(frameTimerRef.current); frameTimerRef.current = null; }
    // Close WebSocket
    if (wsRef.current) { wsRef.current.close(); wsRef.current = null; }
    // Release webcam stream
    const video = videoRef.current;
    if (video && video.srcObject) {
      video.srcObject.getTracks().forEach(t => t.stop());
      video.srcObject = null;
    }
    setMode("idle");
    setAnnotatedImage(null);
    setActivePersons([]);
  }, []);

  // ─────────────────────────────────────────────────────────────────────────
  // Single image upload
  // ─────────────────────────────────────────────────────────────────────────
  const handleImageUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await fetch(API_DETECT, { method: "POST", body: formData });
      const data = await res.json();
      if (data.annotated_image) setAnnotatedImage(data.annotated_image);
      if (data.persons) { setActivePersons(data.persons); processMetadata(data.persons); }
    } catch (err) { console.error("Upload error:", err); }
    // Reset input so same file can be re-uploaded
    e.target.value = "";
  };

  // ─────────────────────────────────────────────────────────────────────────
  // Metadata → charts + event log
  // ─────────────────────────────────────────────────────────────────────────
  const processMetadata = (persons) => {
    if (!persons || persons.length === 0) return;
    persons.forEach((person) => {
      setRecentDetections((prev) => {
        const idx = prev.findIndex((p) => p.person_id === person.person_id);
        const entry = { ...person, last_seen: new Date().toLocaleTimeString() };
        const updated = idx >= 0
          ? prev.map((p, i) => (i === idx ? entry : p))
          : [entry, ...prev];
        return updated.slice(0, 20);
      });
    });

    setRecentDetections((current) => {
      const counts = { Slim: 0, Average: 0, Athletic: 0, Heavy: 0 };
      const colors = {};
      let reid = 0;
      current.forEach((d) => {
        if (counts[d.body_type] !== undefined) counts[d.body_type]++;
        if (d.dress_color) colors[d.dress_color] = (colors[d.dress_color] || 0) + 1;
        if (d.is_reidentified) reid++;
      });
      setBodyTypeData([
        { name: "Slim", value: counts.Slim },
        { name: "Average", value: counts.Average },
        { name: "Athletic", value: counts.Athletic },
        { name: "Heavy", value: counts.Heavy }
      ]);
      setColorData(Object.entries(colors).map(([k, v]) => ({ name: k, count: v })));
      setStats({ totalCount: current.length, reidCount: reid, newCount: current.length - reid });
      return current;
    });
  };

  // Cleanup on unmount
  useEffect(() => () => stopAll(), [stopAll]);

  // ─────────────────────────────────────────────────────────────────────────
  // Render
  // ─────────────────────────────────────────────────────────────────────────
  const PIE_COLORS = ["#00f2fe", "#9d4edd", "#ff007f", "#fca311"];
  const isActive = mode !== "idle";

  return (
    <div>
      {/* Hidden webcam video element */}
      <video ref={videoRef} style={{ display: "none" }} muted playsInline />

      {/* ── Page Header ── */}
      <div className="header">
        <div>
          <h1 style={{ fontSize: "2rem", fontWeight: 800, letterSpacing: "-0.5px" }}>
            Real-time Analysis Feed
          </h1>
          <p style={{ color: "var(--text-secondary)", marginTop: "4px" }}>
            Detect, track, and analyse persons via webcam, server stream, or uploaded images.
          </p>
        </div>
        <div className="status-pill status-live">{isActive ? "Live" : "Standby"}</div>
      </div>

      {/* ── Main Grid ── */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 360px", gap: "24px" }}>

        {/* ── Left: Video Panel + Charts ── */}
        <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>

          {/* Stream Canvas Card */}
          <div className="glass-panel" style={{ padding: "16px" }}>

            {/* Toolbar */}
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "16px", flexWrap: "wrap", gap: "8px" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <Video size={18} className="text-glow-cyan" />
                <span style={{ fontWeight: 600 }}>Camera Monitor</span>
              </div>

              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                {/* Upload Image */}
                <button
                  onClick={() => fileInputRef.current?.click()}
                  style={{
                    display: "inline-flex", alignItems: "center", gap: "6px",
                    background: "rgba(255,255,255,0.05)", color: "var(--text-primary)",
                    border: "1px solid var(--border-color)", padding: "8px 14px",
                    borderRadius: "8px", cursor: "pointer", fontWeight: 500, fontSize: "0.85rem"
                  }}
                >
                  <Upload size={15} /> Upload Image
                </button>
                <input type="file" ref={fileInputRef} onChange={handleImageUpload}
                  style={{ display: "none" }} accept="image/*" />

                {/* Webcam button */}
                {mode !== "webcam" ? (
                  <button onClick={startWebcam} className="btn-primary" style={{ padding: "8px 14px", fontSize: "0.85rem" }}>
                    <Camera size={15} /> Use Webcam
                  </button>
                ) : (
                  <button onClick={stopAll} className="btn-primary"
                    style={{ background: "linear-gradient(135deg,#ff007f,#9d4edd)", padding: "8px 14px", fontSize: "0.85rem" }}>
                    <CameraOff size={15} /> Stop Webcam
                  </button>
                )}

                {/* Server stream button */}
                {mode !== "server" ? (
                  <button onClick={startServerStream} className="btn-primary"
                    style={{ background: "rgba(255,255,255,0.05)", color: "var(--text-primary)", border: "1px solid var(--border-color)", padding: "8px 14px", fontSize: "0.85rem" }}>
                    <Play size={15} fill="currentColor" /> Server Feed
                  </button>
                ) : (
                  <button onClick={stopAll} className="btn-primary"
                    style={{ background: "rgba(255,0,127,0.15)", color: "#ff007f", border: "1px solid rgba(255,0,127,0.3)", padding: "8px 14px", fontSize: "0.85rem" }}>
                    <Square size={15} fill="currentColor" /> Stop Feed
                  </button>
                )}
              </div>
            </div>

            {/* Webcam error banner */}
            {webcamError && (
              <div style={{
                background: "rgba(255,0,127,0.1)", border: "1px solid rgba(255,0,127,0.3)",
                borderRadius: "8px", padding: "10px 14px", marginBottom: "12px",
                fontSize: "0.85rem", color: "#ff6b9d"
              }}>
                ⚠️ {webcamError}
              </div>
            )}

            {/* Video Display */}
            <div style={{
              position: "relative", minHeight: "360px", backgroundColor: "#020205",
              borderRadius: "12px", display: "flex", alignItems: "center", justifyContent: "center",
              overflow: "hidden"
            }}>
              {annotatedImage ? (
                <img src={annotatedImage} alt="Processed Feed" className="video-canvas"
                  style={{ width: "100%", maxHeight: "500px", objectFit: "contain" }} />
              ) : (
                <div style={{ textAlign: "center", color: "var(--text-muted)", padding: "40px" }}>
                  <Shield size={64} style={{ opacity: 0.15, marginBottom: "16px", display: "block", margin: "0 auto 16px" }} />
                  <p style={{ fontSize: "1.1rem", marginBottom: "8px" }}>No active feed</p>
                  <p style={{ fontSize: "0.8rem" }}>
                    Click <strong>Use Webcam</strong> to start live detection from your browser camera,<br />
                    or <strong>Upload Image</strong> to analyse a single photo.
                  </p>
                </div>
              )}

              {/* Live badge overlay */}
              {isActive && (
                <div style={{
                  position: "absolute", top: "12px", left: "12px",
                  display: "flex", alignItems: "center", gap: "6px",
                  background: "rgba(0,0,0,0.55)", backdropFilter: "blur(6px)",
                  borderRadius: "20px", padding: "4px 12px", fontSize: "0.75rem", fontWeight: 600
                }}>
                  <span style={{
                    width: "8px", height: "8px", borderRadius: "50%",
                    backgroundColor: mode === "webcam" ? "#39ff14" : "#00f2fe",
                    boxShadow: `0 0 6px ${mode === "webcam" ? "#39ff14" : "#00f2fe"}`,
                    display: "inline-block", animation: "pulse 1.5s infinite"
                  }} />
                  {mode === "webcam" ? "WEBCAM LIVE" : "SERVER STREAM"}
                </div>
              )}
            </div>
          </div>

          {/* Charts Row */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "24px" }}>

            {/* Body Type Pie */}
            <div className="glass-panel" style={{ height: "280px" }}>
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, marginBottom: "12px" }}>Body Type Demographics</h3>
              <div style={{ display: "flex", height: "85%", alignItems: "center" }}>
                <div style={{ width: "60%", height: "100%" }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie data={bodyTypeData} cx="50%" cy="50%" innerRadius={50} outerRadius={70}
                        paddingAngle={5} dataKey="value">
                        {bodyTypeData.map((_, i) => <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />)}
                      </Pie>
                      <Tooltip contentStyle={{ backgroundColor: "var(--bg-secondary)", border: "1px solid var(--border-color)" }} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div style={{ width: "40%", display: "flex", flexDirection: "column", gap: "8px" }}>
                  {bodyTypeData.map((d, i) => (
                    <div key={d.name} style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "0.8rem" }}>
                      <div style={{ width: "10px", height: "10px", borderRadius: "2px", backgroundColor: PIE_COLORS[i], flexShrink: 0 }} />
                      <span style={{ color: "var(--text-secondary)" }}>{d.name}:</span>
                      <span style={{ fontWeight: 600 }}>{d.value}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Dress Color Bar */}
            <div className="glass-panel" style={{ height: "280px" }}>
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, marginBottom: "12px" }}>Dominant Dress Colors</h3>
              <div style={{ height: "85%" }}>
                {colorData.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={colorData}>
                      <XAxis dataKey="name" stroke="var(--text-muted)" fontSize={11} tickLine={false} />
                      <YAxis stroke="var(--text-muted)" fontSize={11} tickLine={false} allowDecimals={false} />
                      <Tooltip contentStyle={{ backgroundColor: "var(--bg-secondary)", borderColor: "var(--border-color)" }} />
                      <Bar dataKey="count" fill="var(--accent-cyan)" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div style={{ display: "flex", height: "100%", alignItems: "center", justifyContent: "center", color: "var(--text-muted)", fontSize: "0.85rem" }}>
                    No color data yet
                  </div>
                )}
              </div>
            </div>

          </div>
        </div>

        {/* ── Right: Event Log ── */}
        <div className="glass-panel" style={{ display: "flex", flexDirection: "column", height: "calc(100vh - 120px)", padding: "20px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "12px" }}>
            <UserCheck size={18} className="text-glow-cyan" />
            <h3 style={{ fontSize: "1rem", fontWeight: 700 }}>Real-Time Events</h3>
          </div>

          {/* Aggregates */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: "8px", marginBottom: "12px", fontSize: "0.78rem", textAlign: "center" }}>
            {[
              { label: "Total", value: stats.totalCount, color: "var(--accent-cyan)" },
              { label: "Re-ID", value: stats.reidCount, color: "#39ff14" },
              { label: "New", value: stats.newCount, color: "var(--accent-purple)" }
            ].map(s => (
              <div key={s.label} style={{ background: "rgba(255,255,255,0.02)", padding: "8px", borderRadius: "6px" }}>
                <div style={{ color: "var(--text-muted)" }}>{s.label}</div>
                <div style={{ fontSize: "1.1rem", fontWeight: 700, color: s.color }}>{s.value}</div>
              </div>
            ))}
          </div>

          {/* Scrolling cards */}
          <div style={{ flexGrow: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: "10px" }}>
            {recentDetections.length > 0 ? recentDetections.map((person, idx) => (
              <div key={`${person.person_id}-${idx}`} className="event-card">
                <div style={{ display: "flex", flexDirection: "column", flexGrow: 1 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontWeight: 700, fontSize: "1rem" }} className="text-glow-cyan">
                      {person.person_id}
                    </span>
                    <span className="status-pill" style={{
                      backgroundColor: person.is_reidentified ? "rgba(57,255,20,0.1)" : "rgba(157,78,221,0.1)",
                      color: person.is_reidentified ? "#39ff14" : "var(--accent-purple)",
                      border: person.is_reidentified ? "1px solid rgba(57,255,20,0.2)" : "1px solid rgba(157,78,221,0.2)"
                    }}>
                      {person.is_reidentified ? "Seen Again" : "New"}
                    </span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "6px", marginTop: "8px" }}>
                    {[
                      { title: "Color", value: person.dress_color },
                      { title: "Body Type", value: person.body_type },
                      { title: "Gender", value: person.gender === "Male" ? "♂ Male" : person.gender === "Female" ? "♀ Female" : "? Unknown" },
                      { title: "Height", value: `${person.height_cm} cm` },
                      { title: "Last Seen", value: person.last_seen }
                    ].map(attr => (
                      <div key={attr.title} className="attribute-card" style={{ padding: "6px" }}>
                        <span className="attribute-title" style={{ fontSize: "0.6rem" }}>{attr.title}</span>
                        <span className="attribute-value" style={{
                          fontSize: "0.82rem",
                          color: attr.title === "Gender"
                            ? (attr.value.includes("Male") ? "#4fc3f7" : attr.value.includes("Female") ? "#f48fb1" : "var(--text-secondary)")
                            : undefined
                        }}>{attr.value}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )) : (
              <div style={{ textAlign: "center", color: "var(--text-muted)", marginTop: "40px", fontSize: "0.85rem" }}>
                <Camera size={36} style={{ opacity: 0.12, display: "block", margin: "0 auto 10px" }} />
                No tracking events yet.<br />Start webcam or upload an image.
              </div>
            )}
          </div>
        </div>

      </div>
    </div>
  );
}

export default Dashboard;

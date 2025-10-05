// src/App.jsx
import { useState, useRef, useEffect } from "react";
import axios from "axios";

function Message({ m }) {
  const me = m.role === "user";
  return (
    <div style={{ display: "flex", justifyContent: me ? "flex-end" : "flex-start" }}>
      <div
        style={{
          maxWidth: "75ch",
          padding: "10px 12px",
          borderRadius: 10,
          background: me ? "#eef2ff" : "#f8fafc",
          border: "1px solid #e5e7eb",
          whiteSpace: "pre-wrap",
          lineHeight: 1.6,
        }}
      >
        <div style={{ fontWeight: 600, marginBottom: 6 }}>{me ? "You" : "Bot"}</div>
        <div>{m.content}</div>
        {m.sources?.length ? (
          <ul style={{ color: "#555", fontSize: 13, marginTop: 6 }}>
            {m.sources.map((s, i) => (
              <li key={i}>
                [{i + 1}] {s.filename ?? s.source} p.{s.page}{" "}
                {s.score != null ? `(score=${Number(s.score).toFixed(3)})` : ""}
              </li>
            ))}
          </ul>
        ) : null}
      </div>
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [q, setQ] = useState("");
  const [loading, setLoading] = useState(false);
  const inputRef = useRef(null);
  const listRef = useRef(null);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, loading]);

  async function send() {
    const text = q.trim();
    if (!text || loading) return;
    setQ("");
    setMessages((m) => [...m, { role: "user", content: text }]);
    setLoading(true);
    try {
      const { data } = await axios.post("/api/ask", { question: text });
      setMessages((m) => [
        ...m,
        { role: "assistant", content: data.answer ?? "(no answer)", sources: data.sources ?? [] },
      ]);
    } catch {
      setMessages((m) => [...m, { role: "assistant", content: "Oops — request failed." }]);
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  }

  return (
    <div
      style={{
        /* wider container: up to 1200px, but responsive */
        width: "min(1200px, 92vw)",
        margin: "32px auto",
        fontFamily: "Inter, system-ui, sans-serif",
        display: "flex",
        flexDirection: "column",
        gap: 12,
        minHeight: "100vh",
      }}
    >
      <header style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
        <h1 style={{ margin: 0 }}>OHS Bot</h1>
        <span style={{ color: "#64748b" }}>Ask about your PDFs</span>
      </header>

      <div
        ref={listRef}
        style={{
          flex: 1,
          border: "1px solid #e5e7eb",
          borderRadius: 12,
          padding: 18,
          overflowY: "auto",
          background: "#fff",
          /* taller chat area for desktop */
          minHeight: "60vh",
        }}
      >
        {messages.length === 0 && (
          <div style={{ color: "#666" }}>Try: “What must supplier labels include under WHMIS?”</div>
        )}
        <div style={{ display: "grid", gap: 14 }}>
          {messages.map((m, i) => (
            <Message key={i} m={m} />
          ))}
          {loading && <div style={{ color: "#666" }}>Thinking…</div>}
        </div>
      </div>

      <div
        style={{
          display: "flex",
          gap: 10,
          position: "sticky",
          bottom: 0,
          background: "transparent",
          paddingTop: 4,
        }}
      >
        <input
          ref={inputRef}
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder="Type your question…"
          style={{
            flex: 1,
            padding: "14px 16px",
            borderRadius: 10,
            border: "1px solid #cbd5e1",
            outline: "none",
            fontSize: 16,
          }}
        />
        <button
          onClick={send}
          disabled={loading}
          style={{
            padding: "12px 18px",
            borderRadius: 10,
            border: "1px solid #e5e7eb",
            background: "#111827",
            color: "white",
            fontWeight: 600,
          }}
        >
          Send
        </button>
      </div>
    </div>
  );
}

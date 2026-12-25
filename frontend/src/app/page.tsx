"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import Answer, { Check, CitationCheck, Source } from "./Answer";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
type Doc = { document_id: string; filename: string; chunks_count: number; file_size_bytes?: number | null };
type Message = { role: "user" | "assistant"; text: string; intent?: string; sources?: Source[]; semantic?: Check; citations?: CitationCheck };
type Progress = { status: string; stage: string | null; completed: number; total: number; error?: string };
type Connection = "checking" | "ready" | "setup" | "starting" | "offline";

function Progress({ value }: { value: Progress }) {
  const done = value.status === "completed";
  const percent = done ? 100 : value.total ? Math.round((value.completed / value.total) * 100) : 0;
  const label = done ? (value.stage === "cached" ? "Completed (saved summary)" : "Completed")
    : value.status === "failed" ? "Failed" : `Stage: ${value.stage ?? "starting"}`;
  return <div style={{ marginTop: 10 }} aria-live="polite">
    <div className="status">{label}{!done && value.total > 0 ? ` · batch ${value.completed} of ${value.total}` : ""} · {percent}%{!done && value.total > 0 ? " of this stage" : ""}</div>
    <progress className="bar" max={100} value={percent} />
    {value.error && <div className="error">{value.error}</div>}
  </div>;
}

export default function Home() {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [selected, setSelected] = useState("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [summary, setSummary] = useState("");
  const [summaryProgress, setSummaryProgress] = useState<Progress | null>(null);
  const [busy, setBusy] = useState(false);
  const [connection, setConnection] = useState<Connection>("checking");

  const refresh = useCallback(async () => {
    try {
      const [healthResponse, documentsResponse] = await Promise.all([fetch(`${API}/health`), fetch(`${API}/documents`)]);
      if (!healthResponse.ok) throw new Error("API is unavailable");
      const health = await healthResponse.json();
      setConnection(health.ready ? (health.services?.groq_configured ? "ready" : "setup") : "starting");
      if (!documentsResponse.ok) throw new Error("Document service is unavailable");
      const d = await documentsResponse.json(); setDocs(d.documents ?? []);
    }
    catch { setConnection("offline"); }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);
  // The API loads its models on startup, so keep checking until it is ready.
  useEffect(() => {
    if (connection === "ready") return;
    const timer = setInterval(() => void refresh(), 5000);
    return () => clearInterval(timer);
  }, [connection, refresh]);

  async function upload(file?: File) {
    if (!file) return;
    setBusy(true); setError("");
    const body = new FormData(); body.append("file", file);
    try { const r = await fetch(`${API}/upload`, { method: "POST", body }); const d = await r.json(); if (!r.ok) throw new Error(d.detail ?? "Upload failed"); await refresh(); setSelected(d.document_id); setSummary(""); }
    catch (e) { setError(e instanceof Error ? e.message : "Upload failed"); }
    finally { setBusy(false); }
  }

  async function ask(e: FormEvent) {
    e.preventDefault(); if (!question.trim() || !selected) return;
    const q = question.trim(); setMessages((m) => [...m, { role: "user", text: q }]); setQuestion(""); setLoading(true); setError("");
    try { const r = await fetch(`${API}/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q, document_id: selected }) }); const d = await r.json(); if (!r.ok) throw new Error(d.detail ?? "Chat request failed"); setMessages((m) => [...m, { role: "assistant", text: d.answer, intent: d.intent, sources: d.sources, semantic: d.semantic_validation, citations: d.citation_validation }]); }
    catch (e) { setError(e instanceof Error ? e.message : "Chat request failed"); }
    finally { setLoading(false); }
  }

  async function summarize() {
    if (!selected) return; setBusy(true); setError(""); setSummary("");
    setSummaryProgress({ status: "processing", stage: "starting", completed: 0, total: 0 });
    let finished = false;
    const task = fetch(`${API}/summarize/${selected}`, { method: "POST" })
      .then(async (r) => { const d = await r.json(); if (!r.ok) throw new Error(d.detail ?? "Summary failed"); return d; })
      .finally(() => { finished = true; });
    try {
      while (!finished) {
        // A cached summary resolves at once, so it skips the wait.
        await Promise.race([task, new Promise((resolve) => setTimeout(resolve, 1000))]);
        if (finished) break;
        try { const p = await (await fetch(`${API}/summarize/${selected}/status`)).json(); if (p.status === "processing") setSummaryProgress(p); } catch { /* keep current progress */ }
      }
      const d = await task; setSummary(d.summary);
      setSummaryProgress({ status: "completed", stage: d.cached ? "cached" : "completed", completed: 1, total: 1 });
    }
    catch (e) {
      const message = e instanceof Error ? e.message : "Summary failed";
      setSummaryProgress((p) => ({ status: "failed", stage: p?.stage ?? null, completed: p?.completed ?? 0, total: p?.total ?? 0, error: message }));
    }
    finally { setBusy(false); }
  }

  async function removeDocument(id: string) {
    if (!window.confirm("Delete this document and its indexed chunks?")) return;
    setBusy(true); setError("");
    try { const r = await fetch(`${API}/documents/${id}`, { method: "DELETE" }); const d = await r.json(); if (!r.ok) throw new Error(d.detail ?? "Delete failed"); if (selected === id) { setSelected(""); setMessages([]); setSummary(""); } await refresh(); }
    catch (e) { setError(e instanceof Error ? e.message : "Delete failed"); }
    finally { setBusy(false); }
  }

  const current = docs.find((d) => d.document_id === selected);
  return <div className="shell">
    <aside className="sidebar"><a className="brand" href="#overview"><div className="brandmark">✳</div><span>hybrid<span style={{ color: "#9cddb7" }}>rag</span></span></a>
      <nav aria-label="Workspace navigation"><div className="navlabel">Workspace</div><a className="navitem active" href="#overview"><span>⌂</span>Overview</a><a className="navitem" href="#knowledge"><span>▤</span>Knowledge base</a><a className="navitem" href="#summary"><span>◷</span>Summary</a><a className="navitem" href="#chat"><span>◌</span>Research chat</a></nav>
      <div className="sidefoot"><div className="sidefoot-status"><i /> Private workspace</div><div>Hybrid retrieval · grounded answers</div><a href={`${API}/docs`} target="_blank" rel="noreferrer">API documentation ↗</a></div>
    </aside>
    <main id="overview" className="main"><header className="topbar"><div><div className="eyebrow">PRIVATE DOCUMENT WORKSPACE</div><h1>Your knowledge, in context.</h1><p className="subtitle">Search across your documents, extract questions, and get cited answers from the source.</p></div><span className={`connection ${connection}`} aria-live="polite"><i />{connection === "checking" ? "Checking API" : connection === "ready" ? "AI ready" : connection === "setup" ? "Add Groq API key" : connection === "starting" ? "API starting" : "API offline"}</span></header>
      {connection === "setup" && <div className="notice">The API is connected. Add <code>GROQ_API_KEY</code> to your local <code>.env</code> file, then restart the stack to enable answers and summaries.</div>}
      {connection === "offline" && <div className="notice">Start the backend and Qdrant, then refresh this page. The API should be available at <code>{API}</code>.</div>}
      <div className="grid"><section id="knowledge" className="card"><div className="cardhead"><div><h2>Knowledge base</h2><div className="hint">{docs.length} indexed {docs.length === 1 ? "document" : "documents"} · {busy ? "Indexing in progress" : "Ready for your next file"}</div></div><span className="status">{busy ? "Processing…" : connection === "ready" ? "● Ready" : "● Waiting"}</span></div>
          <label className="upload"><div className="upload-copy"><span className="upload-symbol">↑</span><div><strong>Upload a document</strong><div className="hint">PDF, Word, PowerPoint, Excel, TXT, Markdown, CSV, HTML, RTF, or JSON · up to 20 MB</div></div></div><><input aria-label="Choose a document to upload" type="file" accept=".pdf,.docx,.pptx,.xlsx,.txt,.md,.csv,.html,.htm,.rtf,.json" hidden disabled={busy} onChange={(e) => { void upload(e.target.files?.[0]); e.currentTarget.value = ""; }} /><span className="btn">Choose file ↗</span></></label>
          <div style={{ marginTop: 16 }}>{docs.length ? docs.map((d) => <div className="docrow" key={d.document_id}><div className="fileicon">{d.filename.split(".").pop()?.toUpperCase()}</div><div className="docmain"><div className="docname">{d.filename}</div><div className="docmeta">{d.chunks_count} chunks · {d.file_size_bytes != null ? `${(d.file_size_bytes / 1024).toFixed(0)} KB · ` : ""}indexed</div></div><button className="btn secondary" disabled={busy} onClick={() => { setSelected(d.document_id); setMessages([]); setSummary(""); setSummaryProgress(null); }}>Open</button><button aria-label={`Delete ${d.filename}`} className="btn secondary" disabled={busy} onClick={() => void removeDocument(d.document_id)}>×</button></div>) : <div className="empty">Your documents will appear here after upload.</div>}</div>
        </section>
        <section id="summary" className="card"><div className="cardhead"><div><h2>Document summary</h2><div className="hint">Map-reduce summary with saved checkpoints.</div></div></div><select className="select" value={selected} onChange={(e) => { setSelected(e.target.value); setSummary(""); setSummaryProgress(null); }}><option value="">Select a document</option>{docs.map((d) => <option key={d.document_id} value={d.document_id}>{d.filename}</option>)}</select><button className="btn secondary" disabled={!selected || busy} onClick={() => void summarize()}>{busy ? "Working…" : "Generate summary"}</button>{summaryProgress && <Progress value={summaryProgress} />}{summary && <div className="summary markdown" style={{ marginTop: 15 }}><Markdown remarkPlugins={[remarkGfm]}>{summary}</Markdown></div>}{!summary && <div className="empty">Summaries are cached after generation.</div>}</section>
        <section id="chat" className="card chat-card"><div className="cardhead"><div><h2>Ask your documents</h2><div className="hint">Ask for an answer, extract questions, or create practice questions with source evidence.</div></div><span className="status">{current ? current.filename : "Choose a source"}</span></div>
          <select className="select" value={selected} onChange={(e) => { setSelected(e.target.value); setMessages([]); setSummary(""); setSummaryProgress(null); }}><option value="">Select a document to chat with</option>{docs.map((d) => <option key={d.document_id} value={d.document_id}>{d.filename}</option>)}</select>
          <div className="chatbox">{messages.length ? messages.map((m, i) => <div className={`bubble ${m.role}`} key={i}>{m.role === "assistant" ? <Answer id={i} text={m.text} intent={m.intent} sources={m.sources} semantic={m.semantic} citations={m.citations} /> : m.text}</div>) : <div className="empty">Ask a question to search, rerank, and cite relevant passages.</div>}{loading && <div className="status">Searching your document…</div>}</div>
          <div className="task-shortcuts" aria-label="Suggested document tasks">
            <button type="button" disabled={!selected || loading} onClick={() => setQuestion("Extract the questions from this document in order. Preserve every option exactly as printed and identify any incomplete question.")}>Extract questions</button>
            <button type="button" disabled={!selected || loading} onClick={() => setQuestion("Generate 5 practice multiple-choice questions using only evidence in this document. Include supported answers, explanations, and citations; say when evidence is insufficient.")}>Generate practice questions</button>
          </div>
          <form className="composer" onSubmit={ask}><input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder={selected ? "Ask a question about this document…" : "Select a document first"} disabled={!selected || loading}/><button className="btn" disabled={!selected || loading || !question.trim()}>Ask ↗</button></form>
          {error && <div className="error">{error}</div>}
        </section>
      </div>
    </main>
  </div>;
}

"use client";

import { useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

export type Source = { citation_id: string; source: string; page: number | null; evidence?: string };
export type Check = {
  verification_status?: string;
  results?: { claim: string; verdict: string; explanation?: string; evidence?: string; citations?: string[] }[];
};
export type CitationCheck = {
  citation_valid?: boolean; citation_format_valid?: boolean; invalid_citations?: string[];
  invalid_source_ids?: unknown[]; duplicate_source_ids?: string[]; unused_citations?: string[];
  uncited_paragraphs?: string[]; unverified_options?: string[];
};

export function normalizeCitationText(text: string) {
  return text
    .replace(/【\s*(S\d+)[^】]*】/gi, (_, id: string) => `[${id.toUpperCase()}]`)
    .replace(/\[\s*(S\d+(?:\s*,\s*S\d+)+)\s*\]/gi, (_, ids: string) =>
      ids.split(/\s*,\s*/).map((id) => `[${id.toUpperCase()}]`).join(""))
    .replace(/\[(S\d+)\](?:[ \t]*,?[ \t]*\[\s*\1\s*\])+/gi, (_, id: string) => `[${id.toUpperCase()}]`);
}

export default function Answer({ id, text, intent, sources = [], semantic, citations }: {
  id: number; text: string; intent?: string; sources?: Source[]; semantic?: Check; citations?: CitationCheck;
}) {
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const anchor = (citation: string) => `cite-${id}-${citation}`;
  const linked = normalizeCitationText(text).replace(/\[(S\d+)\]/g, (_, c) => `[\\[${c}\\]](#${anchor(c)})`);
  const show = (citation: string) => {
    setOpen((o) => ({ ...o, [citation]: true }));
    document.getElementById(anchor(citation))?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };
  const status = semantic?.verification_status;

  return <>
    {intent && <div className="intent-label">{intent === "extract" ? "Question extraction" : intent === "generate" ? "Practice questions" : "Document answer"}</div>}
    <div className="markdown">
      <Markdown remarkPlugins={[remarkGfm]} components={{
        a: ({ href, children }) => href?.startsWith("#cite-")
          ? <button type="button" className="cite" onClick={() => show(href.split("-").pop()!)}>{children}</button>
          : <a href={href} target="_blank" rel="noreferrer">{children}</a>,
      }}>{linked}</Markdown>
    </div>
    {!!citations?.invalid_citations?.length && <div className="error">Unknown citations: {citations.invalid_citations.join(", ")}</div>}
    {!!citations?.invalid_source_ids?.length && <div className="error">Some source records have invalid citation IDs.</div>}
    {!!citations?.duplicate_source_ids?.length && <div className="error">Duplicate source IDs: {citations.duplicate_source_ids.join(", ")}</div>}
    {!!citations?.uncited_paragraphs?.length && <div className="error">Uncited claims need review: {citations.uncited_paragraphs.join(" · ")}</div>}
    {!!citations?.unverified_options?.length && <div className="error">Check these options against the PDF, their wording was not found: {citations.unverified_options.join("; ")}</div>}
    {sources.length > 0 && <div className="sources"><div className="source-title">Sources and evidence</div>{sources.map((s) =>
      <details key={s.citation_id} id={anchor(s.citation_id)} open={!!open[s.citation_id]}
        onToggle={(e) => { const value = e.currentTarget.open; setOpen((o) => ({ ...o, [s.citation_id]: value })); }}>
        <summary>[{s.citation_id}] {s.source}{s.page ? ` · page ${s.page}` : ""}</summary>
        <div className="evidence">{s.evidence || "No source text returned."}</div>
      </details>)}
    </div>}
    {(status || citations) && <details className="validation">
      <summary>Evidence check: {status?.replaceAll("_", " ").toLowerCase() ?? "not run"} · structural citations {citations?.citation_valid ? "passed" : "need review"} · format {citations?.citation_format_valid === false ? "normalized" : "valid"}</summary>
      {!!semantic?.results?.length && <ul>{semantic.results.map((r, i) => <li key={i} className={`claim ${r.verdict.toLowerCase()}`}>
        <strong>{r.verdict.replaceAll("_", " ").toLowerCase()}</strong>: {r.claim}
        {r.explanation && <div className="claim-detail">{r.explanation}</div>}
        {r.evidence && <blockquote className="claim-evidence">“{r.evidence}”</blockquote>}
        {!!r.citations?.length && <div className="claim-citations">Sources: {r.citations.map((c) => <button key={c} type="button" className="cite" onClick={() => show(c)}>[{c}]</button>)}</div>}
      </li>)}</ul>}
      {citations?.citation_format_valid === false && <div className="claim-detail">Citation markup was normalized for display. Review the raw answer formatting.</div>}
    </details>}
  </>;
}

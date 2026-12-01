import React, { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../lib/api";
import { Button, Card, StatusPill } from "../components/ui";
import { ModelSelector, loadPref } from "../components/ModelSelector";
import { Plus, Send, Copy, RefreshCcw, ThumbsUp, ThumbsDown, Quote, X } from "lucide-react";
import type { Conversation, Citation, Document, Message } from "../lib/types";

interface ChatMsg {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  sources?: Citation[];
  evidence_sufficient?: boolean;
  id?: string;
  generation_mode?: string;
  generation_model?: string;
  generation_notice?: string;
}

export default function Chat() {
  const qc = useQueryClient();
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [streamNotice, setStreamNotice] = useState("");
  const [docFilter, setDocFilter] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<Record<string, string>>({});
  const [modelPref, setModelPref] = useState(loadPref());
  const endRef = useRef<HTMLDivElement>(null);

  const convs = useQuery({ queryKey: ["conversations"], queryFn: () => api.get<Conversation[]>("/api/v1/conversations") });
  const docs = useQuery({
    queryKey: ["documents", "indexed"],
    queryFn: () => api.get<{ items: Document[]; total: number }>("/api/v1/documents?status=indexed&limit=100"),
  });

  // A scope document that was deleted (or failed re-indexing) is dropped back
  // to "all documents" rather than silently querying an empty scope.
  useEffect(() => {
    if (!docFilter) return;
    const items = docs.data?.items;
    if (items && !items.some((d) => d.id === docFilter)) setDocFilter(null);
  }, [docs.data, docFilter]);

  const loadConv = async (id: string) => {
    setConversationId(id);
    const msgs = await api.get<Message[]>(`/api/v1/conversations/${id}/messages`);
    setMessages(msgs.map((m) => ({
      role: m.role, content: m.content, citations: m.citations, evidence_sufficient: m.evidence_sufficient, id: m.id,
      generation_mode: (m.retrieval_meta?.generation_mode as string) ?? undefined,
      generation_model: (m.retrieval_meta?.generation_model as string) ?? undefined,
      generation_notice: (m.retrieval_meta?.generation_notice as string) ?? undefined,
    })));
  };

  const ask = async (question: string) => {
    if (!question.trim() || busy) return;
    setBusy(true); setInput("");
    setMessages((m) => [...m, { role: "user", content: question }]);
    const body: Record<string, unknown> = { question, conversation_id: conversationId, collection_ids: [], document_ids: docFilter ? [docFilter] : [], model: modelPref };
    try {
      if (conversationId) body.conversation_id = conversationId;
      const useStream = true;
      if (useStream) {
        setStreamNotice("Streaming…");
        const res = await fetch("/api/v1/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${localStorage.getItem("documind.token")}` },
          body: JSON.stringify({ ...body, stream: true }),
        });
        if (!res.ok || !res.body) throw new Error("Streaming failed");
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let meta: { conversation_id: string; sources: Citation[] } | null = null;
        let answer = "";
        let citations: Citation[] = [];
        let sufficient = true;
        let genNotice = "";
        let genMode: string | undefined;
        let genModel: string | undefined;
        let messageId: string | undefined;
        let buffer = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const events = buffer.split("\n\n");
          buffer = events.pop() ?? "";
          for (const ev of events) {
            const dataLine = ev.split("\n").find((l) => l.startsWith("data:"));
            if (!dataLine) continue;
            const data = JSON.parse(dataLine.slice(5));
            if (ev.includes("event: metadata")) meta = data;
            if (ev.includes("event: notice")) genNotice = data.text;
            if (ev.includes("event: delta")) { answer += data.text; setMessages((m) => (m[m.length - 1]?.role === "assistant" ? [...m.slice(0, -1), { role: "assistant", content: answer }] : [...m, { role: "assistant", content: answer }])); }
            if (ev.includes("event: done")) { citations = data.citations ?? []; sufficient = data.evidence_sufficient ?? true; genMode = data.generation_mode; genModel = data.generation_model; messageId = data.message_id; }
            if (ev.includes("event: error")) { answer = "Generation failed: " + (data.detail ?? "unknown error"); }
          }
        }
        if (!conversationId && meta?.conversation_id) setConversationId(meta.conversation_id);
        setMessages((m) => (m[m.length - 1]?.role === "assistant" ? [...m.slice(0, -1), { role: "assistant", content: answer, citations, sources: meta?.sources, evidence_sufficient: sufficient, generation_mode: genMode, generation_model: genModel, generation_notice: genNotice, id: messageId }] : [...m, { role: "assistant", content: answer, citations, sources: meta?.sources, evidence_sufficient: sufficient, generation_mode: genMode, generation_model: genModel, generation_notice: genNotice, id: messageId }]));
        qc.invalidateQueries({ queryKey: ["conversations"] });
      } else {
        const res = await api.post<Message & { conversation_id: string }>("/api/v1/chat", body);
        if (!conversationId) setConversationId(res.conversation_id);
        const meta = (res.retrieval_meta ?? {}) as { generation_mode?: string; generation_model?: string; generation_notice?: string };
        setMessages((m) => [...m, { role: "assistant", content: res.content, citations: res.citations, evidence_sufficient: res.evidence_sufficient, generation_mode: meta.generation_mode, generation_model: meta.generation_model, generation_notice: meta.generation_notice }]);
      }
    } catch (e: any) {
      setMessages((m) => [...m, { role: "assistant", content: e?.message ?? "Something went wrong.", evidence_sufficient: false }]);
    } finally {
      setBusy(false);
      setStreamNotice("");
      endRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  };

  const newChat = () => { setConversationId(null); setMessages([]); };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="border-b border-ink-200 bg-white px-6 py-3">
        <div className="mx-auto flex max-w-4xl flex-wrap items-center justify-between gap-3">
          <div className="flex gap-2 overflow-x-auto">
            <button onClick={newChat} className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-ink-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-ink-800">
              <Plus className="h-3.5 w-3.5" /> New chat
            </button>
            {(convs.data ?? []).slice(0, 6).map((c) => (
              <button
                key={c.id}
                onClick={() => loadConv(c.id)}
                className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium ${c.id === conversationId ? "bg-brand-50 text-brand-700" : "text-ink-500 hover:bg-ink-100"}`}
              >
                {c.title.slice(0, 24)}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <select
              aria-label="Document scope"
              value={docFilter ?? ""}
              onChange={(e) => setDocFilter(e.target.value || null)}
              className="max-w-[200px] truncate rounded-lg border border-ink-200 bg-white px-2 py-1.5 text-xs text-ink-700 focus:border-brand-500 focus:outline-none"
            >
              <option value="">All indexed documents</option>
              {(docs.data?.items ?? []).map((d) => (
                <option key={d.id} value={d.id}>{d.original_filename}</option>
              ))}
            </select>
            <ModelSelector pref={modelPref} setPref={setModelPref} />
          </div>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto bg-ink-50 px-6 py-6">
        <div className="mx-auto max-w-4xl space-y-6">
          {messages.length === 0 && (
            <div className="rounded-xl border border-dashed border-ink-200 bg-white p-10 text-center">
              <p className="font-medium text-ink-800">Ask a question about your documents</p>
              <p className="mt-1 text-sm text-ink-500">Answers are grounded in retrieved passages and cite their sources. Upload documents first.</p>
            </div>
          )}
          {messages.map((m, i) =>
            m.role === "user" ? (
              <div key={i} className="flex justify-end">
                <div className="max-w-[80%] rounded-2xl rounded-br-md bg-brand-600 px-4 py-2.5 text-sm text-white">{m.content}</div>
              </div>
            ) : (
              <div key={i} className="flex gap-3">
                <div className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-brand-600 text-xs font-bold text-white">D</div>
                <div className="min-w-0 max-w-[85%] flex-1">
                  {!m.evidence_sufficient && m.role === "assistant" && (
                    <div className="mb-2 inline-flex items-center gap-2 rounded-lg bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-700">
                      <X className="h-3.5 w-3.5" /> The documents don't contain enough evidence for this question.
                    </div>
                  )}
                  <div className="rounded-2xl rounded-bl-md border border-ink-200 bg-white px-4 py-3 text-sm leading-6 shadow-card">{m.content}</div>
                  {m.generation_mode === "fallback" && (
                    <div className="mt-2 rounded-lg bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-700" role="status">
                      Deterministic extraction used — AI model {m.generation_model ? `"${m.generation_model}" ` : ""}was unavailable. {m.generation_notice}
                    </div>
                  )}
                  {m.generation_mode === "ai" && m.generation_model && (
                    <div className="mt-2 text-[11px] text-ink-400">AI answer via {m.generation_model}</div>
                  )}
                  {(m.citations?.length || m.sources?.length) ? (
                    <div className="mt-2 space-y-1.5">
                      {(m.citations?.length ? m.citations : m.sources!).map((c, j) => (
                        <CitationCard key={(c.chunk_id ?? "") + j} c={c} />
                      ))}
                    </div>
                  ) : null}
                  {m.id && (
                    <div className="mt-1.5 flex gap-1 text-ink-400">
                      <button aria-label="Good answer" onClick={() => setFeedback((f) => ({ ...f, [m.id!]: "up" }))}
                        className={`rounded-lg p-1.5 hover:bg-ink-100 ${feedback[m.id!] === "up" ? "text-emerald-600" : ""}`}><ThumbsUp className="h-3.5 w-3.5" /></button>
                      <button aria-label="Bad answer" onClick={() => setFeedback((f) => ({ ...f, [m.id!]: "down" }))}
                        className={`rounded-lg p-1.5 hover:bg-ink-100 ${feedback[m.id!] === "down" ? "text-red-600" : ""}`}><ThumbsDown className="h-3.5 w-3.5" /></button>
                      <button aria-label="Copy answer" onClick={() => navigator.clipboard.writeText(m.content)} className="rounded-lg p-1.5 hover:bg-ink-100"><Copy className="h-3.5 w-3.5" /></button>
                      <button aria-label="Retry" disabled={busy} onClick={() => ask(messages[i - 1]?.content ?? "")} className="rounded-lg p-1.5 hover:bg-ink-100 disabled:opacity-40"><RefreshCcw className="h-3.5 w-3.5" /></button>
                    </div>
                  )}
                </div>
              </div>
            )
          )}
          {busy && <p className="inline-flex items-center gap-2 text-sm text-ink-400">{streamNotice || "Thinking…"} <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-ink-200 border-t-brand-600" /></p>}
          <div ref={endRef} />
        </div>
      </div>

      <div className="border-t border-ink-200 bg-white px-6 py-4">
        <form
          className="mx-auto flex max-w-4xl items-end gap-2"
          onSubmit={(e) => { e.preventDefault(); ask(input); }}
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about your documents…"
            aria-label="Question"
            className="min-w-0 flex-1 rounded-xl border border-ink-200 px-4 py-2.5 text-sm focus:border-brand-500 focus:outline-none"
          />
          <Button type="submit" disabled={busy || !input.trim()} aria-label="Send"><Send className="h-4 w-4" /></Button>
        </form>
      </div>
    </div>
  );
}

function CitationCard({ c }: { c: Citation }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-ink-200 bg-white">
      <button onClick={() => setOpen((o) => !o)} className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs" aria-expanded={open}>
        <Quote className="h-3.5 w-3.5 shrink-0 text-brand-600" />
        <span className="font-medium text-ink-700">{c.document_name}</span>
        {c.page_number != null && <span className="text-ink-400">· page {c.page_number}</span>}
        {c.section && <span className="truncate text-ink-400">· {c.section}</span>}
        <span className="ml-auto rounded bg-ink-100 px-1.5 py-0.5 font-mono text-[10px] text-ink-500">src {c.src_index}</span>
      </button>
      {open && (
        <div className="border-t border-ink-100 bg-ink-50 px-3 py-2 text-xs leading-5 text-ink-600">{c.excerpt}</div>
      )}
    </div>
  );
}

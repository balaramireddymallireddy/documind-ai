import React, { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../lib/api";
import { Button, Card, EmptyState, PageHeader, Spinner, StatusPill } from "../components/ui";
import {
  Upload,
  FileText,
  Trash2,
  RotateCcw,
  RefreshCw,
  X,
  AlertTriangle,
  CheckCircle2,
} from "lucide-react";
import type { Document as Doc, Collection, EmbeddingStatus, ReindexStarted } from "../lib/types";

function fmtSize(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** Health states the owner has to act on (or wait for); "current" needs nothing. */
const ATTENTION_STATES = new Set(["stale", "queued", "reindexing", "missing", "failed"]);

export default function Documents() {
  const qc = useQueryClient();
  const [dragover, setDragover] = useState(false);
  const [q, setStatus] = useState<{ q: string; status: string; index: string; collection: string }>({ q: "", status: "", index: "", collection: "" });
  const [uploading, setUploading] = useState(0);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  const docs = useQuery({
    queryKey: ["documents", q],
    queryFn: () => api.get<{ items: Doc[]; total: number }>(
      `/api/v1/documents?q=${encodeURIComponent(q.q)}&status=${q.status}` +
      (q.index ? `&index_state=${q.index}` : "") +
      (q.collection ? `&collection_id=${q.collection}` : "")
    ),
    refetchInterval: 3000,
  });
  const cols = useQuery({ queryKey: ["collections"], queryFn: () => api.get<Collection[]>("/api/v1/collections") });
  const embeddings = useQuery({
    queryKey: ["embeddings-status"],
    queryFn: () => api.get<EmbeddingStatus>("/api/v1/embeddings/status"),
    refetchInterval: 10000,
  });

  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["documents"] });
    qc.invalidateQueries({ queryKey: ["embeddings-status"] });
  };

  const upload = useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append("file", file);
      return api.postForm<Doc>("/api/v1/documents", form);
    },
    onSuccess: () => { setError(""); refresh(); },
    onError: (e: any) => setError(e.message),
  });

  const onFiles = (files: FileList) => {
    setUploading(files.length);
    Array.from(files).forEach((f, i) =>
      upload.mutate(f, { onSettled: () => i === files.length - 1 && setUploading(0) })
    );
  };

  const del = useMutation({
    mutationFn: (id: string) => api.del(`/api/v1/documents/${id}`),
    onSuccess: () => refresh(),
  });
  const reproc = useMutation({
    mutationFn: (id: string) => api.post<Doc>(`/api/v1/documents/${id}/reprocess`),
    onSuccess: () => {
      setNotice("Reprocess queued — the document is re-ingested from the original file.");
      setError("");
      refresh();
    },
    onError: (e: any) => setError(e.message),
  });
  const reindex = useMutation({
    mutationFn: (id: string) => api.post<ReindexStarted>(`/api/v1/documents/${id}/reindex`),
    onSuccess: (started) => {
      setNotice(
        `Re-index queued (job ${started.job_id.slice(0, 8)}). It runs in the background; the previous ` +
          "index stays in place until the new vectors are written."
      );
      setError("");
      refresh();
    },
    onError: (e: any) => {
      setNotice("");
      setError(e.message);
    },
  });

  const [confirmDel, setConfirmDel] = useState<Doc | null>(null);
  const [confirmReindex, setConfirmReindex] = useState<Doc | null>(null);

  const activeSignature = embeddings.data?.identity;
  const needingWork =
    (embeddings.data?.corpus.documents_needing_reindex ?? 0) +
    (embeddings.data?.corpus.documents_missing ?? 0);

  return (
    <div className="p-6">
      <PageHeader title="Documents" subtitle="Upload and manage your private document workspace." />

      <div
        onDragOver={(e) => { e.preventDefault(); setDragover(true); }}
        onDragLeave={() => setDragover(false)}
        onDrop={(e) => { e.preventDefault(); setDragover(false); onFiles(e.dataTransfer.files); }}
        className={`rounded-xl border-2 border-dashed p-8 text-center transition-colors ${dragover ? "border-brand-400 bg-brand-50" : "border-ink-200 bg-white"}`}
      >
        <Upload className="mx-auto h-7 w-7 text-ink-400" aria-hidden />
        <p className="mt-2 text-sm font-medium text-ink-700">Drag &amp; drop documents here</p>
        <p className="mt-1 text-xs text-ink-400">PDF, TXT, Markdown or DOCX · up to 25 MB</p>
        <Button variant="secondary" className="mt-4" onClick={() => inputRef.current?.click()}>
          <FileText className="h-4 w-4" /> Choose files
        </Button>
        <input ref={inputRef} type="file" className="hidden" multiple accept=".pdf,.txt,.md,.docx" onChange={(e) => e.target.files && onFiles(e.target.files)} />
        {uploading > 0 && (
          <p className="mt-3 inline-flex items-center gap-2 text-sm text-ink-500"><Spinner /> Uploading {uploading}…</p>
        )}
      </div>
      {error && <p role="alert" className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</p>}
      {notice && !error && (
        <p role="status" className="mt-3 flex items-start gap-2 rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-800">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <span>{notice}</span>
        </p>
      )}
      {embeddings.data && needingWork > 0 && (
        <div role="status" className="mt-3 flex items-start gap-2 rounded-lg bg-orange-50 px-3 py-2 text-sm text-orange-800">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <span>
            {embeddings.data.corpus.documents_needing_reindex > 0 && (
              <>{embeddings.data.corpus.documents_needing_reindex} document(s) are indexed with a different
              embedding model and cannot be searched with the active one. </>
            )}
            {embeddings.data.corpus.documents_missing > 0 && (
              <>{embeddings.data.corpus.documents_missing} document(s) have no stored vectors. </>
            )}
            Active model: <span className="font-medium">{activeSignature?.label}</span>. Re-index or reprocess the affected documents.
          </span>
        </div>
      )}

      <div className="mt-6 flex flex-wrap items-center gap-3">
        <input
          placeholder="Search by name…" value={q.q}
          onChange={(e) => setStatus((s) => ({ ...s, q: e.target.value }))}
          className="w-64 rounded-lg border border-ink-200 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
        />
        <select
          aria-label="Filter by status" value={q.status}
          onChange={(e) => setStatus((s) => ({ ...s, status: e.target.value }))}
          className="rounded-lg border border-ink-200 bg-white px-3 py-2 text-sm"
        >
          <option value="">All statuses</option>
          <option value="indexed">Indexed</option>
          <option value="uploaded">Queued</option>
          <option value="processing">Processing</option>
          <option value="failed">Failed</option>
        </select>
        <select
          aria-label="Filter by index state" value={q.index}
          onChange={(e) => setStatus((s) => ({ ...s, index: e.target.value }))}
          className="rounded-lg border border-ink-200 bg-white px-3 py-2 text-sm"
        >
          <option value="">All index states</option>
          <option value="stale">Stale index</option>
          <option value="current">Up to date</option>
          <option value="missing">Missing vectors</option>
          <option value="reindexing">Re-indexing</option>
        </select>
        <select
          aria-label="Filter by collection" value={q.collection}
          onChange={(e) => setStatus((s) => ({ ...s, collection: e.target.value }))}
          className="rounded-lg border border-ink-200 bg-white px-3 py-2 text-sm"
        >
          <option value="">All collections</option>
          {(cols.data ?? []).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>
      </div>

      <div className="mt-4">
        {docs.isLoading ? <Spinner /> :
          docs.data && docs.data.items.length > 0 ? (
            <Card>
              <ul className="divide-y divide-ink-100">
                {docs.data.items.map((doc) => {
                  const health = doc.embedding;
                  const job = health?.job;
                  const busy = job?.status === "queued" || job?.status === "running";
                  return (
                    <li key={doc.id} className="flex flex-wrap items-center gap-3 px-5 py-4">
                      <FileText className="h-5 w-5 shrink-0 text-ink-400" aria-hidden />
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium text-ink-800">{doc.original_filename}</p>
                        <p className="text-xs text-ink-400">
                          {fmtSize(doc.file_size)} · {doc.chunk_count} chunks{doc.page_count ? ` · ${doc.page_count} pages` : ""}
                        </p>
                        {health && ATTENTION_STATES.has(health.state) && (
                          <p className={health.state === "failed" || health.state === "missing" ? "mt-1 text-xs text-red-700" : "mt-1 text-xs text-orange-700"}>
                            {health.reason}
                            {health.recommended_action === "reindex" && " Re-index to make it searchable again."}
                            {health.recommended_action === "reprocess" && " Reprocess it from the original file."}
                          </p>
                        )}
                        {job?.status === "failed" && job.error && (
                          <p role="alert" className="mt-1 rounded bg-red-50 px-2 py-1 text-xs text-red-700">
                            Last job failed: {job.error}
                          </p>
                        )}
                        {busy && (
                          <p className="mt-1 text-xs text-ink-500">
                            {job?.status === "queued" ? "Re-index queued…" : "Re-indexing — the previous index stays in place until the swap commits."}
                          </p>
                        )}
                      </div>
                      <StatusPill status={doc.status} />
                      {health && health.state !== "current" && <StatusPill status={health.state} />}
                      <div className="flex gap-1">
                        {health?.recommended_action === "reindex" && (
                          <button
                            aria-label="Re-index"
                            title="Re-index with the active embedding model"
                            disabled={busy || reindex.isPending}
                            onClick={() => setConfirmReindex(doc)}
                            className="rounded-lg p-2 text-orange-600 hover:bg-orange-50 disabled:opacity-40"
                          >
                            <RefreshCw className="h-4 w-4" />
                          </button>
                        )}
                        {health?.recommended_action === "reprocess" && (
                          <button
                            aria-label="Reprocess"
                            title="Reprocess from the original file"
                            disabled={busy}
                            onClick={() => reproc.mutate(doc.id)}
                            className="rounded-lg p-2 text-ink-500 hover:bg-ink-100 disabled:opacity-40"
                          >
                            <RotateCcw className="h-4 w-4" />
                          </button>
                        )}
                        <button aria-label="Delete" title="Delete" onClick={() => setConfirmDel(doc)} className="rounded-lg p-2 text-ink-500 hover:bg-ink-100"><Trash2 className="h-4 w-4" /></button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </Card>
          ) : (
            <EmptyState icon={<FileText className="h-5 w-5" />} title="No documents yet" body="Upload PDF, TXT, Markdown or DOCX files to start asking questions about them." />
          )}
      </div>

      {confirmReindex && (
        <div role="dialog" aria-modal className="fixed inset-0 z-40 grid place-items-center bg-ink-900/40 px-4">
          <Card className="w-full max-w-md p-6">
            <h2 className="font-semibold">Re-index this document?</h2>
            <p className="mt-2 text-sm text-ink-500">
              {confirmReindex.original_filename} will be re-embedded with{" "}
              <span className="font-medium text-ink-700">
                {confirmReindex.embedding?.active.label ?? activeSignature?.label}
              </span>
              . Existing vectors are only replaced once the new ones are ready, and a failure keeps the
              previous index.
            </p>
            {confirmReindex.embedding?.stored && (
              <p className="mt-2 text-xs text-ink-500">
                Current index: {confirmReindex.embedding.stored.label}
              </p>
            )}
            <p className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
              Depending on the embedding provider, re-indexing can incur API costs. It is queued, not
              started twice, and runs in the background.
            </p>
            <div className="mt-5 flex justify-end gap-2">
              <Button variant="secondary" onClick={() => setConfirmReindex(null)}><X className="h-4 w-4" /> Cancel</Button>
              <Button
                onClick={() => {
                  reindex.mutate(confirmReindex.id);
                  setConfirmReindex(null);
                }}
              >
                <RefreshCw className="h-4 w-4" /> Re-index
              </Button>
            </div>
          </Card>
        </div>
      )}

      {confirmDel && (
        <div role="dialog" aria-modal className="fixed inset-0 z-40 grid place-items-center bg-ink-900/40 px-4">
          <Card className="w-full max-w-sm p-6">
            <h2 className="font-semibold">Delete document?</h2>
            <p className="mt-2 text-sm text-ink-500">
              {confirmDel.original_filename} and its indexed data will be permanently removed. This cannot be undone.
            </p>
            <div className="mt-5 flex justify-end gap-2">
              <Button variant="secondary" onClick={() => setConfirmDel(null)}><X className="h-4 w-4" /> Cancel</Button>
              <Button variant="danger" onClick={() => { del.mutate(confirmDel.id); setConfirmDel(null); }}><Trash2 className="h-4 w-4" /> Delete</Button>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}

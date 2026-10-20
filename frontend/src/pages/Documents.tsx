import React, { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../lib/api";
import { Button, Card, EmptyState, PageHeader, Spinner, StatusPill } from "../components/ui";
import { Upload, FileText, Trash2, RotateCcw, FolderOpen, X } from "lucide-react";
import type { Document as Doc, Collection } from "../lib/types";

function fmtSize(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export default function Documents() {
  const qc = useQueryClient();
  const [dragover, setDragover] = useState(false);
  const [q, setStatus] = useState<{ q: string; status: string; collection: string }>({ q: "", status: "", collection: "" });
  const [uploading, setUploading] = useState(0);
  const [error, setError] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  const docs = useQuery({
    queryKey: ["documents", q],
    queryFn: () => api.get<{ items: Doc[]; total: number }>(
      `/api/v1/documents?q=${encodeURIComponent(q.q)}&status=${q.status}` + (q.collection ? `&collection_id=${q.collection}` : "")
    ),
    refetchInterval: 3000,
  });
  const cols = useQuery({ queryKey: ["collections"], queryFn: () => api.get<Collection[]>("/api/v1/collections") });

  const upload = useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append("file", file);
      return api.postForm<Doc>("/api/v1/documents", form);
    },
    onSuccess: () => { setError(""); qc.invalidateQueries({ queryKey: ["documents"] }); },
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
    onSuccess: () => qc.invalidateQueries({ queryKey: ["documents"] }),
  });
  const reproc = useMutation({
    mutationFn: (id: string) => api.post<Doc>(`/api/v1/documents/${id}/reprocess`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["documents"] }),
  });

  const [confirmDel, setConfirmDel] = useState<Doc | null>(null);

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
          <option value="processing">Processing</option>
          <option value="failed">Failed</option>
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
                {docs.data.items.map((doc) => (
                  <li key={doc.id} className="flex flex-wrap items-center gap-3 px-5 py-4">
                    <FileText className="h-5 w-5 shrink-0 text-ink-400" aria-hidden />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium text-ink-800">{doc.original_filename}</p>
                      <p className="text-xs text-ink-400">
                        {fmtSize(doc.file_size)} · {doc.chunk_count} chunks{doc.page_count ? ` · ${doc.page_count} pages` : ""}
                      </p>
                      {doc.status === "failed" && doc.error_message && (
                        <p className="mt-1 rounded bg-red-50 px-2 py-1 text-xs text-red-700">{doc.error_message}</p>
                      )}
                    </div>
                    <StatusPill status={doc.status} />
                    <div className="flex gap-1">
                      <button aria-label="Reprocess" title="Reprocess" onClick={() => reproc.mutate(doc.id)} className="rounded-lg p-2 text-ink-500 hover:bg-ink-100"><RotateCcw className="h-4 w-4" /></button>
                      <button aria-label="Delete" title="Delete" onClick={() => setConfirmDel(doc)} className="rounded-lg p-2 text-ink-500 hover:bg-ink-100"><Trash2 className="h-4 w-4" /></button>
                    </div>
                  </li>
                ))}
              </ul>
            </Card>
          ) : (
            <EmptyState icon={<FileText className="h-5 w-5" />} title="No documents yet" body="Upload PDF, TXT, Markdown or DOCX files to start asking questions about them." />
          )}
      </div>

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

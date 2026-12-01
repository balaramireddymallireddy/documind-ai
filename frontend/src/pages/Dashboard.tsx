import { useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";
import { Card, PageHeader, StatusPill, EmptyState } from "../components/ui";
import { FileText, MessagesSquare, Database, AlertTriangle, Clock } from "lucide-react";
import type { DashboardPayload } from "../lib/types";

function Stat({ icon: Icon, label, value, tone = "text-ink-600" }: any) {
  return (
    <Card className="p-5">
      <div className="flex items-center gap-3">
        <div className={`grid h-10 w-10 place-items-center rounded-lg bg-ink-100 ${tone}`}><Icon className="h-5 w-5" /></div>
        <div><p className="text-2xl font-semibold tracking-tight">{value}</p><p className="text-sm text-ink-500">{label}</p></div>
      </div>
    </Card>
  );
}

export default function Dashboard() {
  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["dashboard"],
    queryFn: () => api.get<DashboardPayload>("/api/v1/dashboard"),
    refetchInterval: 8000,
  });

  if (isLoading) return <div className="p-6"><div className="h-40 animate-pulse rounded-xl bg-ink-100" /></div>;
  if (isError) return <p className="p-6 text-sm text-red-700">{(error as Error).message}</p>;
  const d = data!;

  return (
    <div className="p-6">
      <PageHeader title="Dashboard" subtitle="Live statistics from your workspace." />
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat icon={FileText} label="Total documents" value={d.documents.total} />
        <Stat icon={Database} label="Indexed chunks" value={d.documents.chunks_indexed} tone="text-emerald-600" />
        <Stat icon={MessagesSquare} label="Conversations" value={d.conversations.total} tone="text-brand-600" />
        <Stat icon={AlertTriangle} label="Failed / pending" value={`${d.documents.failed} / ${d.documents.pending}`} tone="text-amber-600" />
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card className="p-5">
          <h2 className="font-semibold">Recent documents</h2>
          {d.recent_documents.length === 0 ? (
            <p className="mt-3 text-sm text-ink-500">No documents yet — upload one from the Documents page.</p>
          ) : (
            <ul className="mt-3 divide-y divide-ink-100">
              {d.recent_documents.map((r) => (
                <li key={r.id} className="flex items-center justify-between py-2.5 text-sm">
                  <span className="truncate pr-2 font-medium text-ink-800">{r.name}</span>
                  <StatusPill status={r.status} />
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card className="p-5">
          <h2 className="font-semibold">Recent conversations</h2>
          {d.recent_conversations.length === 0 ? (
            <p className="mt-3 text-sm text-ink-500">No conversations yet.</p>
          ) : (
            <ul className="mt-3 divide-y divide-ink-100">
              {d.recent_conversations.map((c) => (
                <li key={c.id} className="flex items-center gap-2 py-2.5 text-sm">
                  <Clock className="h-4 w-4 text-ink-400" />
                  <span className="truncate font-medium text-ink-800">{c.title}</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <div className="mt-6">
        <Card className="p-5">
          <h2 className="font-semibold">Model configuration</h2>
          <div className="mt-3 grid gap-3 text-sm md:grid-cols-3">
            <div className="rounded-lg bg-ink-50 p-3"><span className="font-medium">LLM:</span> {d.models.llm.mode}</div>
            <div className="rounded-lg bg-ink-50 p-3"><span className="font-medium">Embeddings:</span> {d.models.embedding.mode} ({d.models.embedding.dimensions}d)</div>
            <div className="rounded-lg bg-ink-50 p-3">
              <span className="font-medium">Index:</span>{" "}
              {d.embeddings
                ? `${d.embeddings.corpus.documents_current} current / ${d.embeddings.corpus.documents_needing_reindex} need re-index / ${d.embeddings.corpus.documents_missing} missing vectors`
                : "unknown"}
            </div>
          </div>
          {d.embeddings && (
            <p className="mt-3 break-words text-xs text-ink-400">
              <span className="font-medium">Active vector space:</span>{" "}
              <span className="font-mono">{d.embeddings.identity.label}</span>
            </p>
          )}
        </Card>
      </div>

      {d.embeddings && !d.embeddings.ready && (
        <div role="status" className="mt-4 flex items-start gap-2 rounded-lg bg-orange-50 px-3 py-2 text-sm text-orange-800">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <span>{d.embeddings.reasons.join(" ")}</span>
        </div>
      )}
    </div>
  );
}

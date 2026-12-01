import { useQuery } from "@tanstack/react-query";
import { api, getToken } from "../lib/api";
import { Card, PageHeader } from "../components/ui";
import type { ModelStatus } from "../lib/types";

export default function Settings() {
  // Separate key from the ModelSelector's ["models"]: that cache holds the
  // OpenCode catalogue, while this is the dashboard provider-status payload.
  const { data: models } = useQuery({ queryKey: ["dashboard", "model-status"], queryFn: () => api.get<{ models: ModelStatus }>("/api/v1/dashboard").then((d) => d.models) });
  const { data: me } = useQuery({ queryKey: ["me"], queryFn: () => api.get<{ id: string; email: string; display_name: string }>("/api/v1/auth/me") });

  return (
    <div className="p-6">
      <PageHeader title="Settings" subtitle="Your account and system configuration." />
      <div className="grid gap-6 md:grid-cols-2">
        <Card className="p-5">
          <h2 className="font-semibold">Profile</h2>
          <p className="mt-2 text-sm text-ink-500">Email</p>
          <p className="font-medium">{me?.email}</p>
          <p className="mt-3 text-sm text-ink-500">Display name</p>
          <p className="font-medium">{me?.display_name || "—"}</p>
        </Card>
        {models && (
          <Card className="p-5">
            <h2 className="font-semibold">Model configuration</h2>
            <ul className="mt-3 space-y-2 text-sm">
              <li><span className="font-medium">LLM:</span> {models.llm.provider} · {models.llm.mode}</li>
              <li><span className="font-medium">Embeddings:</span> {models.embedding.provider} · {models.embedding.dimensions} dims · {models.embedding.mode}</li>
              <li><span className="font-medium">Reranking:</span> {models.reranking.provider}</li>
              <li><span className="font-medium">Upload limits:</span> {models.limits.max_upload_mb} MB · {models.limits.allowed_extensions.join(", ")}</li>
            </ul>
            <p className="mt-3 text-xs text-ink-400">Providers are configured server-side via environment variables. No secrets are exposed here.</p>
          </Card>
        )}
        <Card className="p-5">
          <h2 className="font-semibold">Data &amp; privacy</h2>
          <p className="mt-2 text-sm text-ink-500">
            Your documents, conversation history and indexed chunks are stored per-user and isolated by ownership checks on every request.
            Deleting a document removes its file and indexed data. Session tokens expire after 24 hours.
          </p>
        </Card>
      </div>
    </div>
  );
}

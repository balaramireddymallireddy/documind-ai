import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../lib/api";
import { Button, Card, EmptyState, PageHeader, Spinner } from "../components/ui";
import { Gauge, Play } from "lucide-react";
import type { EvalRun } from "../lib/types";

function Metric({ label, value, hint }: { label: string; value: number | null; hint?: string }) {
  const pct = value === null ? "—" : `${Math.round(value * 100)}%`;
  return (
    <Card className="p-5">
      <p className="text-sm text-ink-500">{label}</p>
      <p className="mt-1 text-2xl font-semibold tracking-tight">{pct}</p>
      {hint && <p className="mt-1 text-xs text-ink-400">{hint}</p>}
    </Card>
  );
}

export default function Evaluation() {
  const qc = useQueryClient();
  const runs = useQuery({ queryKey: ["eval-runs"], queryFn: () => api.get<EvalRun[]>("/api/v1/evaluation/runs") });
  const ds = useQuery({ queryKey: ["eval-dataset"], queryFn: () => api.get<{ documents: number; cases: number; answerable_cases: number; unanswerable_cases: number }>("/api/v1/evaluation/dataset") });
  const run = useMutation({
    mutationFn: () => api.post<EvalRun>("/api/v1/evaluation/runs"),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["eval-runs"] }),
  });
  const runError = run.isError ? ((run.error as Error)?.message ?? "Evaluation failed") : "";

  const latest = runs.data?.[0];

  return (
    <div className="p-6">
      <PageHeader
        title="Evaluation"
        subtitle="Retrieval and answer quality measured by actual runs over an authored test set."
        action={
          <Button onClick={() => run.mutate()} disabled={run.isPending}>
            <Play className="h-4 w-4" /> {run.isPending ? "Running…" : "Run evaluation"}
          </Button>
        }
      />

      {runError && <p role="alert" className="mb-4 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{runError}</p>}
      {runs.isLoading && <Spinner />}
      {!latest && !runs.isLoading && (
        <EmptyState
          icon={<Gauge className="h-5 w-5" />}
          title="No evaluation runs yet"
          body={`Run the evaluation to measure retrieval quality and grounding on a curated dataset (${ds.data?.cases ?? "?"} cases: ${ds.data?.answerable_cases ?? "?"} answerable, ${ds.data?.unanswerable_cases ?? "?"} unanswerable).`}
        />
      )}

      {latest && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Metric label="Recall@k" value={latest.results.retrieval.recall_at_k} hint={`k = ${latest.results.retrieval.top_k}, document-level`} />
            <Metric label="Expected-fact hit rate" value={latest.results.answer.expected_fact_hit_rate} hint="Deterministic string match signal" />
            <Metric label="Citation validity" value={latest.results.answer.citation_validity_rate} />
            <Metric label="Unanswerable refusal" value={latest.results.answer.unanswerable_refusal_rate} hint="Proportion correctly refused" />
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            <Card className="p-5">
              <h3 className="font-semibold">Run details</h3>
              <dl className="mt-3 space-y-1 text-sm text-ink-600">
                <div className="flex justify-between"><dt>Embedder</dt><dd className="font-medium">{latest.embedder}</dd></div>
                <div className="flex justify-between"><dt>Retriever</dt><dd className="font-medium">{latest.retriever_mode}</dd></div>
                <div className="flex justify-between"><dt>Cases</dt><dd className="font-medium">{latest.cases_total}</dd></div>
                <div className="flex justify-between"><dt>Avg latency</dt><dd className="font-medium">{Math.round(latest.latency_ms_avg)} ms</dd></div>
                <div className="flex justify-between"><dt>Run at</dt><dd className="font-medium">{latest.created_at?.slice(0, 19).replace("T", " ") ?? "—"}</dd></div>
              </dl>
            </Card>
            <Card className="p-5">
              <h3 className="font-semibold">Per-case results</h3>
              <ul className="mt-3 max-h-64 space-y-2 overflow-y-auto text-sm">
                {latest.results.cases.map((c, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${c.evidence_sufficient ? "bg-emerald-500" : "bg-amber-500"}`} />
                    <span className="min-w-0"><span className="text-ink-500">{c.question}</span><br />
                      <span className="text-xs text-ink-400">{c.answer.slice(0, 90)}… · {c.total_ms} ms</span></span>
                  </li>
                ))}
              </ul>
            </Card>
          </div>
          <p className="mt-4 text-xs text-ink-400">
            These numbers are produced by real runs of the pipeline against the authored dataset with the currently configured providers.
            Fact hit rate is a string-match signal, not proof of factual correctness.
          </p>
        </>
      )}

      {(runs.data?.length ?? 0) > 1 && (
        <div className="mt-4">
          <Card>
            <h3 className="px-5 pt-4 font-semibold">Run history</h3>
            <ul className="mt-2 divide-y divide-ink-100">
              {runs.data!.map((r) => (
                <li key={r.id} className="flex items-center justify-between px-5 py-2 text-sm text-ink-600">
                  <span className="font-mono text-xs">{r.id.slice(0, 8)}</span>
                  <span>{r.created_at?.slice(0, 16).replace("T", " ")}</span>
                  <span>fact {Math.round(r.results.answer.expected_fact_hit_rate * 100)}% · recall {Math.round(r.results.retrieval.recall_at_k * 100)}%</span>
                </li>
              ))}
            </ul>
          </Card>
        </div>
      )}
    </div>
  );
}

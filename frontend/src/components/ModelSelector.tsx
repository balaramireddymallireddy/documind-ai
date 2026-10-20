import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Cpu } from "lucide-react";
import { api } from "../lib/api";
import type { OpenCodeModel, ModelsPayload } from "../lib/opencode";

export type ModelPref = string; // "auto" | "deterministic" | model id
const PREF_KEY = "documind.model_pref";

export const loadPref = (): ModelPref => localStorage.getItem(PREF_KEY) ?? "auto";

export function ModelSelector({ pref, setPref }: { pref: ModelPref; setPref: (p: ModelPref) => void }) {
  const models = useQuery<ModelsPayload>({
    queryKey: ["models"],
    queryFn: () => api.get<ModelsPayload>("/api/v1/models"),
    staleTime: 60_000,
  });

  // Drop a stored model id that has since vanished from the catalogue.
  useEffect(() => {
    const data = models.data;
    if (!models.isSuccess || !data) return;
    const stored = loadPref();
    const known = ["auto", "deterministic", ...(data.models ?? []).map((m: OpenCodeModel) => m.id)];
    if (!known.includes(stored)) {
      localStorage.setItem(PREF_KEY, "auto");
      setPref("auto");
    }
  }, [models.isSuccess, models.data, setPref]);

  const set = (value: string) => {
    localStorage.setItem(PREF_KEY, value);
    setPref(value);
  };

  const grouped = models.data?.models ?? [];
  const free = grouped.filter((m) => m.pricing === "free");
  const others = grouped.filter((m) => m.pricing !== "free");
  const selectedName =
    pref === "auto" ? "Auto (free AI)" : pref === "deterministic" ? "Deterministic" :
    models.data?.models.find((m) => m.id === pref)?.name ?? "Unknown model";

  const state =
    models.isLoading ? { label: "Loading models…", cls: "text-ink-400" } :
    models.isError ? { label: "Models unavailable", cls: "text-amber-600" } :
    !models.data?.available ? { label: "AI unavailable — deterministic answers", cls: "text-amber-600" } :
    grouped.length === 0 ? { label: "No models offered by OpenCode", cls: "text-ink-400" } :
    { label: selectedName, cls: "text-ink-700" };

  const badge = (m: OpenCodeModel) =>
    m.pricing === "free" ? "free" : m.pricing === "paid" ? "paid" : "unknown price";

  return (
    <div className="flex items-center gap-1.5" title="Answer generation model">
      <Cpu aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-ink-400" />
      <select
        aria-label="Answer generation model"
        value={pref}
        onChange={(e) => set(e.target.value)}
        className={`max-w-[190px] truncate rounded-lg border border-ink-200 bg-white px-2 py-1.5 text-xs focus:border-brand-500 focus:outline-none ${state.cls}`}
      >
        <option value="auto">Automatic{models.data?.available ? " (free AI)" : ""}</option>
        <option value="deterministic">Deterministic mode (no AI)</option>
        {free.length > 0 && (
          <optgroup label="Verified free — OpenCode">
            {free.map((m) => (
              <option key={m.id} value={m.id}>{m.name} — verified {badge(m)}</option>
            ))}
          </optgroup>
        )}
        {others.length > 0 && (
          <optgroup label="Other OpenCode models">
            {others.map((m) => (
              <option key={m.id} value={m.id}>{m.name} — {badge(m)}</option>
            ))}
          </optgroup>
        )}
      </select>
      <span aria-live="polite" className={`hidden text-[11px] sm:inline ${state.cls}`}>{models.isLoading ? "…" : ""}</span>
    </div>
  );
}

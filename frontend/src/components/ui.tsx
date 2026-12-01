import React from "react";

export const Card = ({ className = "", children }: { className?: string; children: React.ReactNode }) => (
  <div className={`rounded-xl border border-ink-200 bg-white shadow-card ${className}`}>{children}</div>
);

type BtnProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "ghost" | "danger";
};
export const Button = ({ variant = "primary", className = "", ...props }: BtnProps) => {
  const styles = {
    primary: "bg-brand-600 text-white hover:bg-brand-700 disabled:opacity-50",
    secondary: "border border-ink-200 bg-white text-ink-800 hover:bg-ink-50 disabled:opacity-50",
    ghost: "text-ink-600 hover:bg-ink-100 disabled:opacity-50",
    danger: "bg-red-600 text-white hover:bg-red-700 disabled:opacity-50",
  }[variant];
  return (
    <button
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors ${styles} ${className}`}
      {...props}
    />
  );
};

export const Spinner = ({ className = "" }: { className?: string }) => (
  <span className={`inline-block h-4 w-4 animate-spin rounded-full border-2 border-ink-200 border-t-brand-600 ${className}`} />
);

export const StatusPill = ({ status }: { status: string }) => {
  const map: Record<string, string> = {
    indexed: "bg-emerald-50 text-emerald-700",
    processing: "bg-amber-50 text-amber-700",
    uploaded: "bg-sky-50 text-sky-700",
    failed: "bg-red-50 text-red-700",
    // "stale": indexed with a different embedding model - needs a re-index.
    stale: "bg-orange-50 text-orange-700",
    queued: "bg-sky-50 text-sky-700",
    reindexing: "bg-violet-50 text-violet-700",
    // "missing": marked indexed, but no vectors are stored (needs reprocess).
    missing: "bg-red-50 text-red-700",
    current: "bg-emerald-50 text-emerald-700",
  };
  return <span className={`rounded-full px-2.5 py-1 text-xs font-medium ${map[status] ?? "bg-ink-100 text-ink-600"}`}>{status}</span>;
};

export const EmptyState = ({ icon, title, body }: { icon: React.ReactNode; title: string; body: string }) => (
  <div className="grid place-items-center rounded-xl border border-dashed border-ink-200 bg-ink-50/50 px-6 py-16 text-center">
    <div className="mb-3 grid h-12 w-12 place-items-center rounded-full bg-ink-100 text-ink-400">{icon}</div>
    <p className="font-medium text-ink-800">{title}</p>
    <p className="mt-1 max-w-md text-sm text-ink-500">{body}</p>
  </div>
);

export const PageHeader = ({ title, subtitle, action }: { title: string; subtitle: string; action?: React.ReactNode }) => (
  <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
    <div>
      <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
      <p className="mt-1 text-sm text-ink-500">{subtitle}</p>
    </div>
    {action}
  </div>
);

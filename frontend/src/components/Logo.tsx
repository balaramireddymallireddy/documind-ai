import { Link } from "react-router-dom";

export function LogoMark({ size = 32 }: { size?: number }) {
  return (
    <img
      src="/documind-mark.svg"
      alt=""
      width={size}
      height={size}
      className="rounded-lg"
    />
  );
}

export function Logo({ to, size = 32, dark = false }: { to?: string; size?: number; dark?: boolean }) {
  const mark = <LogoMark size={size} />;
  const word = (
    <span
      className={`font-semibold tracking-tight ${dark ? "text-white" : "text-ink-900"}`}
      style={{ fontSize: Math.max(14, size * 0.5) }}
    >
      DocuMind AI
    </span>
  );
  if (to) {
    return (
      <Link to={to} aria-label="DocuMind AI — back to home page" className="inline-flex items-center gap-2 rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-brand-500 focus-visible:ring-offset-2">
        {mark}
        {word}
      </Link>
    );
  }
  return (
    <span className="inline-flex items-center gap-2">
      {mark}
      {word}
    </span>
  );
}

import { Link } from "react-router-dom";
import { AuthShell, useAuthForm, AuthFields } from "./Auth";
import { Button } from "../components/ui";

export default function Login({ onAuthed }: { onAuthed: () => void }) {
  const f = useAuthForm("login", onAuthed);
  return (
    <AuthShell title="Sign in" subtitle="Welcome back to your document workspace.">
      <form onSubmit={f.submit}>
        <AuthFields {...f} />
        {f.error && <p role="alert" className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{f.error}</p>}
        <Button type="submit" disabled={f.busy} className="mt-5 w-full">{f.busy ? "Signing in…" : "Sign in"}</Button>
      </form>
      <p className="mt-4 text-center text-sm text-ink-500">
        No account? <Link to="/register" className="font-medium text-brand-600 hover:underline">Register</Link>
      </p>
    </AuthShell>
  );
}

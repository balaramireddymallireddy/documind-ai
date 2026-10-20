import { Link } from "react-router-dom";
import { AuthShell, useAuthForm, AuthFields } from "./Auth";
import { Button } from "../components/ui";

export default function Register({ onAuthed }: { onAuthed: () => void }) {
  const f = useAuthForm("register", onAuthed);
  return (
    <AuthShell title="Create your account" subtitle="Start asking your documents questions in minutes.">
      <form onSubmit={f.submit}>
        <AuthFields {...f} />
        {f.error && <p role="alert" className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{f.error}</p>}
        <Button type="submit" disabled={f.busy} className="mt-5 w-full">{f.busy ? "Creating…" : "Create account"}</Button>
      </form>
      <p className="mt-4 text-center text-sm text-ink-500">
        Already registered? <Link to="/login" className="font-medium text-brand-600 hover:underline">Sign in</Link>
      </p>
    </AuthShell>
  );
}

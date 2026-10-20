import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, setToken } from "../lib/api";
import { LogoMark } from "../components/Logo";

export function AuthShell({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <div className="grid min-h-screen place-items-center bg-ink-50 px-4">
      <div className="w-full max-w-sm">
        <Link to="/" className="mx-auto mb-8 flex items-center justify-center gap-2" aria-label="DocuMind AI — back to home page">
          <LogoMark size={36} />
          <span className="font-semibold tracking-tight">DocuMind AI</span>
        </Link>
        <div className="rounded-xl border border-ink-200 bg-white p-6 shadow-card">
          <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
          <p className="mt-1 text-sm text-ink-500">{subtitle}</p>
          <div className="mt-5">{children}</div>
        </div>
      </div>
    </div>
  );
}

export function useAuthForm(mode: "login" | "register", onAuthed: () => void) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(""); setBusy(true);
    try {
      const path = mode === "register" ? "/api/v1/auth/register" : "/api/v1/auth/login";
      const res = await api.post<{ access_token: string; user: { email: string } }>(path, { email, password });
      setToken(res.access_token);
      onAuthed();
      navigate("/app");
    } catch (err: any) {
      setError(err?.message ?? "Something went wrong");
    } finally {
      setBusy(false);
    }
  };
  return { email, setEmail, password, setPassword, error, busy, submit };
}

export function AuthFields(props: { email: string; setEmail: (v: string) => void; password: string; setPassword: (v: string) => void }) {
  return (
    <>
      <label className="mt-4 block text-sm font-medium text-ink-700" htmlFor="email">Email</label>
      <input
        id="email" name="email" type="email" autoComplete="email" required value={props.email}
        onChange={(e) => props.setEmail(e.target.value)}
        className="mt-1 w-full rounded-lg border border-ink-200 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
      />
      <label className="mt-4 block text-sm font-medium text-ink-700" htmlFor="password">Password</label>
      <input
        id="password" name="password" type="password" autoComplete="current-password" required minLength={10} value={props.password}
        onChange={(e) => props.setPassword(e.target.value)}
        className="mt-1 w-full rounded-lg border border-ink-200 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
      />
      <p className="mt-1 text-xs text-ink-400">At least 10 characters with letters and digits.</p>
    </>
  );
}

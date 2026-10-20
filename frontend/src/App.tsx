import React, { useEffect, useState } from "react";
import { Route, Routes, Navigate } from "react-router-dom";
import { getToken, clearToken, setToken, api } from "./lib/api";
import Landing from "./pages/Landing";
import Login from "./pages/Login";
import Register from "./pages/Register";
import Dashboard from "./pages/Dashboard";
import Documents from "./pages/Documents";
import Chat from "./pages/Chat";
import Evaluation from "./pages/Evaluation";
import Settings from "./pages/Settings";
import NotFound from "./pages/NotFound";
import { AppLayout } from "./components/AppLayout";

type AuthCheck = { needsAuth: boolean };

export default function App() {
  const [state, setState] = useState<AuthCheck | null>(null);

  const refresh = () => {
    const token = getToken();
    if (token) {
      fetch("/api/v1/auth/me", { headers: { Authorization: `Bearer ${token}` } })
        .then((r) => setState({ needsAuth: !r.ok }))
        .catch(() => setState({ needsAuth: true }));
      return;
    }
    // Dev-only bypass: when the backend is started with AUTH_BYPASS_ENABLED,
    // fetch a synthetic-identity session instead of forcing the login page.
    api.post<{ access_token: string }>("/api/v1/auth/bypass-token")
      .then((t) => { setToken(t.access_token); setState({ needsAuth: false }); })
      .catch(() => setState({ needsAuth: true }));
  };
  useEffect(refresh, []);

  const logout = () => { clearToken(); setState({ needsAuth: true }); };

  if (!state) return <div className="grid h-screen place-items-center text-ink-500">Loading…</div>;

  const RequireAuth = ({ children }: { children: React.ReactNode }) =>
    state.needsAuth ? <Navigate to="/login" replace /> : <AppLayout onLogout={logout}>{children}</AppLayout>;

  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/login" element={<Login onAuthed={refresh} />} />
      <Route path="/register" element={<Register onAuthed={refresh} />} />
      <Route path="/app" element={<RequireAuth><Dashboard /></RequireAuth>} />
      <Route path="/app/documents" element={<RequireAuth><Documents /></RequireAuth>} />
      <Route path="/app/chat" element={<RequireAuth><Chat /></RequireAuth>} />
      <Route path="/app/evaluation" element={<RequireAuth><Evaluation /></RequireAuth>} />
      <Route path="/app/settings" element={<RequireAuth><Settings /></RequireAuth>} />
      <Route path="/index.html" element={<Navigate to="/" replace />} />
      <Route path="*" element={<NotFound />} />
    </Routes>
  );
}

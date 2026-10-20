import React, { useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { LayoutDashboard, FileText, FolderOpen, MessagesSquare, Gauge, Settings as Cog, Menu } from "lucide-react";
import { Logo } from "./Logo";

const NAV = [
  { to: "/app", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/app/documents", label: "Documents", icon: FileText },
  { to: "/app/chat", label: "Chat", icon: MessagesSquare },
  { to: "/app/evaluation", label: "Evaluation", icon: Gauge },
  { to: "/app/settings", label: "Settings", icon: Cog },
];

export function AppLayout({ children, onLogout }: { children: React.ReactNode; onLogout: () => void }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="flex h-screen bg-ink-50">
      <aside
        className={`fixed inset-y-0 left-0 z-30 w-64 shrink-0 border-r border-ink-200 bg-white transition-transform md:static md:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-16 items-center gap-2 border-b border-ink-100 px-5">
          <Logo to="/" size={32} />
        </div>
        <nav className="flex flex-col gap-1 p-3" aria-label="Main">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium ${
                  isActive ? "bg-brand-50 text-brand-700" : "text-ink-600 hover:bg-ink-100"
                }`
              }
            >
              <Icon className="h-4 w-4" aria-hidden />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="absolute bottom-0 w-full border-t border-ink-100 p-3">
          <button onClick={onLogout} className="w-full rounded-lg px-3 py-2 text-left text-sm font-medium text-ink-600 hover:bg-ink-100">
            Log out
          </button>
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center gap-3 border-b border-ink-200 bg-white px-4 md:hidden">
          <button onClick={() => setOpen((o) => !o)} aria-label="Toggle menu" className="rounded-lg p-2 hover:bg-ink-100">
            <Menu className="h-5 w-5" />
          </button>
          <span className="flex items-center gap-2">
            <Logo to="/" size={28} />
          </span>
        </header>
        <main className="min-h-0 flex-1 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
}

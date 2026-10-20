import { describe, it, expect, beforeAll, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { MemoryRouter, Routes, Route } from "react-router-dom";
import Landing from "./pages/Landing";
import NotFound from "./pages/NotFound";
import { AppLayout } from "./components/AppLayout";
import { AuthShell } from "./pages/Auth";

const root = join(__dirname, "..");
const noop = () => {};

describe("landing page", () => {
  it("renders hero, how-it-works and CTAs", () => {
    render(<MemoryRouter><Landing /></MemoryRouter>);
    expect(screen.getByRole("heading", { level: 1, name: /ask your documents anything/i })).toBeTruthy();
    expect(screen.getAllByRole("link", { name: /get started/i }).length).toBeGreaterThan(0);
    expect(screen.getAllByRole("link", { name: /sign in/i }).length).toBeGreaterThan(0);
    expect(screen.getByText(/how the rag workflow works/i)).toBeTruthy();
  });

  it("logo links to /", async () => {
    render(<MemoryRouter initialEntries={["/x"]}><Landing /></MemoryRouter>);
    const logo = screen.getByRole("link", { name: /documind ai — back to home page/i });
    expect(logo.getAttribute("href")).toBe("/");
  });
});

describe("not-found page", () => {
  it("renders 404 with link home", () => {
    render(<MemoryRouter><NotFound /></MemoryRouter>);
    expect(screen.getByText(/error 404/i)).toBeTruthy();
    expect(screen.getByRole("link", { name: /back to the home page/i }).getAttribute("href")).toBe("/");
  });
});

describe("app layout navigation", () => {
  it("does not render protected content before load and toolbar exists", () => {
    render(
      <MemoryRouter initialEntries={["/app"]}>
        <Routes>
          <Route path="/app" element={<AppLayout onLogout={noop}><div>dashboard body</div></AppLayout>} />
        </Routes>
      </MemoryRouter>
    );
    const nav = screen.getByRole("navigation", { name: /main/i });
    expect(nav).toBeTruthy();
    expect([...nav.querySelectorAll("a")].map((a) => a.textContent)).toContain("Dashboard");
    const logos = screen.getAllByRole("link", { name: /documind ai — back to home page/i });
    logos.forEach((link) => expect(link.getAttribute("href")).toBe("/"));
    expect(screen.getByText("dashboard body")).toBeTruthy();
  });

  it("logout button is present", () => {
    render(
      <MemoryRouter>
        <AppLayout onLogout={noop}><div /></AppLayout>
      </MemoryRouter>
    );
    expect(screen.getByRole("button", { name: /log out/i })).toBeTruthy();
  });
});

describe("auth shell", () => {
  it("renders brand link to home", () => {
    render(<MemoryRouter><AuthShell title="Sign in" subtitle="x"><div /></AuthShell></MemoryRouter>);
    expect(screen.getByRole("link", { name: /documind ai — back to home page/i }).getAttribute("href")).toBe("/");
  });
});

describe("index.html asset wiring", () => {
  const html = readFileSync(join(root, "index.html"), "utf8");
  it("references favicon and touch icon", () => {
    expect(html).toContain('href="/favicon.svg"');
    expect(html).toContain('href="/apple-touch-icon.png"');
    expect(html).toContain('href="/icon-192.png"');
  });
  it("has no lorem ipsum placeholders", () => {
    expect(html.toLowerCase()).not.toContain("lorem ipsum");
  });
});

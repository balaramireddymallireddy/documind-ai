import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import Chat from "./Chat";

const DOC = {
  id: "doc-1",
  original_filename: "handbook.pdf",
  file_ext: "pdf",
  file_size: 1024,
  page_count: 3,
  status: "indexed",
  error_message: "",
  chunk_count: 4,
  collection_ids: [],
  created_at: null,
};

function jsonResponse(payload: unknown) {
  return {
    status: 200,
    ok: true,
    json: async () => payload,
  } as Response;
}

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/v1/documents")) return jsonResponse({ items: [DOC], total: 1 });
      if (url.includes("/api/v1/conversations")) return jsonResponse([]);
      if (url.includes("/api/v1/models")) {
        return jsonResponse({
          generation_provider: "mock",
          available: false,
          models: [],
          free_models: [],
          error: "AI generation is not enabled for this deployment.",
          default_model: "auto",
        });
      }
      return jsonResponse({});
    })
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function renderChat() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <Chat />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("chat document scope", () => {
  it("lists indexed documents and keeps the selected scope", async () => {
    renderChat();
    const select = (await screen.findByLabelText("Document scope")) as HTMLSelectElement;
    expect(await screen.findByRole("option", { name: "handbook.pdf" })).toBeTruthy();
    expect(select.value).toBe("");

    await userEvent.selectOptions(select, "doc-1");
    expect(select.value).toBe("doc-1");
  });
});

function sseResponse(events: string) {
  const payload = new TextEncoder().encode(events);
  let sent = false;
  const reader = {
    read: async () => {
      if (sent) return { done: true, value: undefined };
      sent = true;
      return { done: false, value: payload };
    },
  };
  return { status: 200, ok: true, body: { getReader: () => reader } } as unknown as Response;
}

function stubChat(stream: string) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/v1/documents")) return jsonResponse({ items: [DOC], total: 1 });
      if (url.includes("/api/v1/conversations")) return jsonResponse([]);
      if (url.includes("/api/v1/models")) {
        return jsonResponse({
          generation_provider: "opencode",
          available: true,
          models: [{ id: "beam-free", provider_id: "opencode", name: "Beam", pricing: "free" }],
          free_models: ["beam-free"],
          error: "",
          default_model: "auto",
        });
      }
      if (url.includes("/api/v1/chat")) return sseResponse(stream);
      return jsonResponse({});
    })
  );
}

const CITATION = {
  src_index: 1,
  chunk_id: "c1",
  document_id: "doc-1",
  document_name: "handbook.pdf",
  page_number: 2,
  section: "Vacation",
  excerpt: "Full-time employees receive 25 vacation days per year.",
  similarity: 0.9,
};

async function askQuestion(text: string) {
  renderChat();
  const input = await screen.findByLabelText("Question");
  await userEvent.type(input, text);
  await userEvent.click(screen.getByLabelText("Send"));
}

describe("chat generation mode notices", () => {
  it("shows the fallback notice and preserves citations", async () => {
    stubChat(
      [
        `event: metadata\ndata: ${JSON.stringify({ conversation_id: "conv-1", sources: [CITATION], sufficient: true })}\n\n`,
        `event: notice\ndata: ${JSON.stringify({ text: "AI model was unavailable; used deterministic extraction." })}\n\n`,
        `event: delta\ndata: ${JSON.stringify({ text: "25 vacation days per year. " })}\n\n`,
        `event: done\ndata: ${JSON.stringify({
          evidence_sufficient: true,
          answer: "25 vacation days per year.",
          citations: [CITATION],
          generation_mode: "fallback",
          generation_model: "beam-free",
          generation_notice: "AI model was unavailable; used deterministic extraction.",
          message_id: "m1",
        })}\n\n`,
      ].join("")
    );
    await askQuestion("How many vacation days?");

    const status = await screen.findByRole("status");
    expect(status.textContent).toContain("Deterministic extraction used");
    expect(status.textContent).toContain('"beam-free"');
    expect(status.textContent).toContain("AI model was unavailable");
    expect(screen.queryByText(/AI answer via/)).toBeNull();

    const cite = await screen.findByRole("button", { name: /handbook.pdf/ });
    expect(cite.textContent).toContain("src 1");
    expect(screen.queryByText(CITATION.excerpt)).toBeNull();
    await userEvent.click(cite);
    expect(await screen.findByText(CITATION.excerpt)).toBeTruthy();
  });

  it("does not claim an AI answer when deterministic mode was used", async () => {
    stubChat(
      [
        `event: metadata\ndata: ${JSON.stringify({ conversation_id: "conv-2", sources: [CITATION], sufficient: true })}\n\n`,
        `event: delta\ndata: ${JSON.stringify({ text: "25 vacation days per year. " })}\n\n`,
        `event: done\ndata: ${JSON.stringify({
          evidence_sufficient: true,
          answer: "25 vacation days per year.",
          citations: [CITATION],
          generation_mode: "deterministic",
          generation_model: "",
          generation_notice: "",
          message_id: "m2",
        })}\n\n`,
      ].join("")
    );
    await askQuestion("How many vacation days?");

    expect(await screen.findByText("25 vacation days per year.")).toBeTruthy();
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.queryByText(/AI answer via/)).toBeNull();
  });
});

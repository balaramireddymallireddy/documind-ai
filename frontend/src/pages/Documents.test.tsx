import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import Documents from "./Documents";

const ACTIVE_SPACE = {
  provider: "sentence_transformers",
  model: "sentence-transformers/all-MiniLM-L6-v2",
  dimensions: 384,
  label: "sentence_transformers / sentence-transformers/all-MiniLM-L6-v2 (384 dims)",
  fingerprint: "b1e6f4c9a2d3",
  endpoint_fingerprint: "",
};

const STORED_SPACE = {
  provider: "mock",
  model: "mock-embed-1",
  dimensions: 256,
  label: "mock / mock-embed-1 (256 dims)",
  fingerprint: "0a1b2c3d4e5f",
  endpoint_fingerprint: "",
};

function staleDoc(overrides: Record<string, unknown> = {}) {
  return {
    id: "doc-stale",
    original_filename: "handbook.pdf",
    file_ext: "pdf",
    file_size: 1024,
    page_count: 3,
    status: "indexed",
    error_message: "",
    chunk_count: 4,
    collection_ids: [],
    created_at: null,
    index_state: "stale",
    embedding: {
      state: "stale",
      compatible: false,
      ready_for_retrieval: false,
      reason:
        "Indexed with mock / mock-embed-1 (256 dims), but the active embedder is " +
        "sentence_transformers / sentence-transformers/all-MiniLM-L6-v2 (384 dims).",
      recommended_action: "reindex",
      active: ACTIVE_SPACE,
      stored: STORED_SPACE,
      job: null,
    },
    ...overrides,
  };
}

const EMBEDDING_STATUS = {
  ready: false,
  reasons: ["1 document(s) are indexed in a different vector space and must be re-indexed"],
  identity: {
    provider: "sentence_transformers",
    model: "sentence-transformers/all-MiniLM-L6-v2",
    dimensions: 384,
    label: ACTIVE_SPACE.label,
    fingerprint: ACTIVE_SPACE.fingerprint,
    model_available: true,
    model_detail: "weights found in the local Hugging Face cache",
    is_mock: false,
  },
  corpus: {
    documents_total: 1,
    documents_current: 0,
    documents_stale: 1,
    documents_missing: 0,
    documents_pending: 0,
    documents_processing: 0,
    documents_failed: 0,
    documents_other: 0,
    documents_needing_reindex: 1,
    stored_signatures: { "mock / mock-embed-1 (256 dims)": 1 },
  },
  stale_documents: [
    {
      id: "doc-stale",
      name: "handbook.pdf",
      status: "indexed",
      chunk_count: 4,
      stored_label: "mock / mock-embed-1 (256 dims)",
      stored_fingerprint: STORED_SPACE.fingerprint,
    },
  ],
};

const REINDEX_STARTED = {
  document_id: "doc-stale",
  job_id: "0f8a1b2c3d4e5f60718293a4b5c6d7e8",
  job_status: "queued",
  embedding: {
    ...staleDoc().embedding,
    state: "queued",
    recommended_action: "wait",
    job: {
      id: "0f8a1b2c3d4e5f60718293a4b5c6d7e8",
      status: "queued",
      attempt: 2,
      error: "",
      duration_ms: 0,
      created_at: null,
    },
  },
};

function jsonResponse(payload: unknown, status = 200) {
  return { status, ok: status < 400, json: async () => payload } as Response;
}

let documentsPayload: { items: unknown[]; total: number };
let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  documentsPayload = { items: [staleDoc()], total: 1 };
  fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "POST" && url.includes("/reindex")) return jsonResponse(REINDEX_STARTED, 202);
    if (url.includes("/api/v1/embeddings/status")) return jsonResponse(EMBEDDING_STATUS);
    if (url.includes("/api/v1/documents")) return jsonResponse(documentsPayload);
    if (url.includes("/api/v1/collections")) return jsonResponse([]);
    return jsonResponse({});
  });
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function renderDocuments() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <Documents />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("documents embedding health", () => {
  it("marks documents indexed with a different embedding model", async () => {
    renderDocuments();

    expect(await screen.findByText("handbook.pdf")).toBeTruthy();

    const banner = await screen.findByRole("status");
    expect(banner.textContent).toContain("1 document(s) are indexed with a different embedding");
    // The active model is described by its safe label, never its raw signature.
    expect(banner.textContent).toContain("sentence_transformers / sentence-transformers/all-MiniLM-L6-v2");
    expect(banner.textContent).toContain("Re-index or reprocess");

    expect(await screen.findByText("stale")).toBeTruthy();
    expect(screen.getByText(/Indexed with mock \/ mock-embed-1 \(256 dims\)/)).toBeTruthy();
  });

  it("confirms the cost and queues a re-index for a stale document", async () => {
    renderDocuments();
    await screen.findByText("handbook.pdf");

    fireEvent.click(screen.getByRole("button", { name: "Re-index" }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/Re-index this document\?/)).toBeTruthy();
    expect(dialog.textContent).toContain("can incur API costs");
    expect(dialog.textContent).toContain("Current index: mock / mock-embed-1 (256 dims)");

    fireEvent.click(within(dialog).getByRole("button", { name: /Re-index/ }));

    expect(await screen.findByText(/Re-index queued/)).toBeTruthy();

    const reindexCall = fetchMock.mock.calls.find(
      ([url, init]) => String(url).includes("/api/v1/documents/doc-stale/reindex") && init?.method === "POST"
    );
    expect(reindexCall).toBeTruthy();
    expect(String(reindexCall![0])).toContain("/api/v1/documents/doc-stale/reindex");
  });

  it("does not offer a re-index for a healthy document", async () => {
    documentsPayload = {
      items: [
        staleDoc({
          id: "doc-ok",
          original_filename: "healthy.md",
          index_state: "current",
          embedding: {
            state: "current",
            compatible: true,
            ready_for_retrieval: true,
            reason: "Indexed in the active vector space and ready for retrieval.",
            recommended_action: "none",
            active: ACTIVE_SPACE,
            stored: ACTIVE_SPACE,
            job: null,
          },
        }),
      ],
      total: 1,
    };

    renderDocuments();
    await screen.findByText("healthy.md");

    expect(screen.queryByRole("button", { name: "Re-index" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Reprocess" })).toBeNull();
  });

  it("offers reprocessing when the vectors are missing", async () => {
    documentsPayload = {
      items: [
        staleDoc({
          id: "doc-missing",
          original_filename: "empty.pdf",
          index_state: "missing",
          embedding: {
            state: "missing",
            compatible: true,
            ready_for_retrieval: false,
            reason: "No vectors are stored for this document, so it cannot be searched.",
            recommended_action: "reprocess",
            active: ACTIVE_SPACE,
            stored: STORED_SPACE,
            job: null,
          },
        }),
      ],
      total: 1,
    };

    renderDocuments();
    await screen.findByText("empty.pdf");

    expect(screen.getByText(/No vectors are stored/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Reprocess" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Re-index" })).toBeNull();
  });

  it("shows a queued re-index as progress instead of an action", async () => {
    documentsPayload = {
      items: [
        staleDoc({
          index_state: "queued",
          embedding: {
            ...staleDoc().embedding,
            state: "queued",
            recommended_action: "wait",
            job: { id: "job-1", status: "queued", attempt: 2, error: "", duration_ms: 0, created_at: null },
          },
        }),
      ],
      total: 1,
    };

    renderDocuments();
    await screen.findByText("handbook.pdf");

    expect(screen.getByText(/Re-index queued/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Re-index" })).toBeNull();
  });

  it("surfaces a failed job error", async () => {
    documentsPayload = {
      items: [
        staleDoc({
          embedding: {
            ...staleDoc().embedding,
            job: {
              id: "job-2",
              status: "failed",
              attempt: 2,
              error: "simulated provider outage",
              duration_ms: 12,
              created_at: null,
            },
          },
        }),
      ],
      total: 1,
    };

    renderDocuments();
    await screen.findByText("handbook.pdf");

    expect(screen.getByText(/Last job failed: simulated provider outage/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Re-index" })).toBeTruthy();
  });
});

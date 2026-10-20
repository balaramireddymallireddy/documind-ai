import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ModelSelector } from "./ModelSelector";

function qcWrapper(ui: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

const catalogue = {
  generation_provider: "opencode", available: true,
  models: [
    { id: "glm-5.3-flash-free", provider_id: "opencode", name: "GLM 5.3 Flash (Free)", pricing: "free" },
    { id: "big-pickle", provider_id: "opencode", name: "Big Pickle", pricing: "unknown" },
  ],
  free_models: ["glm-5.3-flash-free"], error: "", default_model: "auto",
};

describe("ModelSelector", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it("shows unavailable state when the endpoint errors, and never crashes", async () => {
    vi.spyOn(global, "fetch").mockRejectedValueOnce(new Error("network down"));
    const setPref = vi.fn();
    qcWrapper(<ModelSelector pref="auto" setPref={setPref} />);
    await waitFor(() => {
      const box = screen.getByRole("combobox") as HTMLSelectElement;
      expect(box).not.toBeNull();
      expect(box.options.length).toBeGreaterThanOrEqual(2);
    });
    expect((screen.getByRole("combobox") as HTMLSelectElement).value).toBe("auto");
  });

  it("lists discovered models grouped with verified status, and switches models", async () => {
    vi.spyOn(global, "fetch").mockResolvedValueOnce(new Response(JSON.stringify(catalogue), { status: 200 }));
    const setPref = vi.fn();
    qcWrapper(<ModelSelector pref="auto" setPref={setPref} />);
    const box = await screen.findByRole("combobox");
    const labels = () => Array.from((box as HTMLSelectElement).options).map((o) => (o as HTMLOptionElement).textContent!.toLowerCase());
    await waitFor(() => expect(labels().length).toBe(4));
    expect(labels()[2]).toContain("glm");
    expect(labels()[2]).toContain("free");
    expect(labels()[3]).toContain("unknown price");
    await userEvent.selectOptions(box, "deterministic");
    expect(setPref).toHaveBeenCalledWith("deterministic");
    expect(localStorage.getItem("documind.model_pref")).toBe("deterministic");
  });

  it("falls back to auto when the stored model vanished from the catalogue", async () => {
    localStorage.setItem("documind.model_pref", "deleted-model-9");
    vi.spyOn(global, "fetch").mockResolvedValueOnce(new Response(JSON.stringify(catalogue), { status: 200 }));
    const setPref = vi.fn();
    qcWrapper(<ModelSelector pref="deleted-model-9" setPref={setPref} />);
    await waitFor(() => {
      expect(setPref).toHaveBeenCalledWith("auto");
      expect(localStorage.getItem("documind.model_pref")).toBe("auto");
    });
  });
});

export interface OpenCodeModel {
  id: string; provider_id: string; name: string; pricing: "free" | "paid" | "unknown";
}
export interface ModelsPayload {
  generation_provider: string; available: boolean; models: OpenCodeModel[];
  free_models: string[]; error: string; default_model: string;
}

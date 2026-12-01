export interface User { id: string; email: string; display_name: string }
export type IndexState =
  | "current" | "stale" | "pending" | "queued" | "processing"
  | "reindexing" | "missing" | "failed";
export type RecommendedAction = "none" | "wait" | "reindex" | "reprocess";
/** A vector space, described without credentials or endpoint URLs. */
export interface EmbeddingSpace {
  provider: string | null; model: string | null; dimensions: number | null;
  label: string; fingerprint: string; endpoint_fingerprint: string;
}
export interface EmbeddingJob {
  id: string; status: "queued" | "running" | "done" | "failed";
  attempt: number; error: string; duration_ms: number; created_at: string | null;
}
/** Per-document embedding health: state, reason and the next action. */
export interface DocumentEmbeddingHealth {
  state: IndexState; compatible: boolean; ready_for_retrieval: boolean;
  reason: string; recommended_action: RecommendedAction;
  active: EmbeddingSpace; stored: EmbeddingSpace | null; job: EmbeddingJob | null;
}
export interface Document {
  id: string; original_filename: string; file_ext: string; file_size: number;
  page_count: number | null; status: "uploaded" | "processing" | "indexed" | "failed";
  error_message: string; chunk_count: number; collection_ids: string[]; created_at: string | null;
  embedding: DocumentEmbeddingHealth;
  // "stale" means the document is indexed with a different embedding model and
  // cannot be searched until it is re-indexed.
  index_state?: IndexState;
}
export interface Collection { id: string; name: string; description: string; document_count: number }
export interface Citation {
  src_index: number; chunk_id: string; document_id: string; document_name: string;
  page_number: number | null; section: string; excerpt: string; similarity: number;
}
export interface Message {
  id: string; role: "user" | "assistant"; content: string; citations: Citation[];
  retrieval_meta: Record<string, unknown>; evidence_sufficient: boolean; created_at: string | null;
}
export interface Conversation { id: string; title: string; collection_id: string | null; created_at: string | null; updated_at: string | null }
export interface DashboardPayload {
  documents: { total: number; indexed: number; failed: number; pending: number; chunks_indexed: number };
  conversations: { total: number };
  recent_documents: { id: string; name: string; status: string; chunk_count: number; created_at: string }[];
  recent_conversations: { id: string; title: string; updated_at: string }[];
  recent_answers: { conversation_id: string; created_at: string; snippet: string; evidence_sufficient: boolean }[];
  models: ModelStatus;
  embeddings: EmbeddingStatus;
}
export interface EmbeddingIdentity {
  provider: string; model: string; dimensions: number;
  // Safe summary + opaque digest: the raw signature (which can contain the
  // provider endpoint) is never sent to the browser.
  label: string; fingerprint: string;
  model_available: boolean; model_detail: string; is_mock: boolean;
}
export interface EmbeddingCorpus {
  documents_total: number; documents_current: number; documents_stale: number;
  documents_missing: number; documents_pending: number; documents_processing: number;
  documents_failed: number; documents_other: number; documents_needing_reindex: number;
  stored_signatures: Record<string, number>;
}
export interface EmbeddingStatus {
  ready: boolean; reasons: string[];
  identity: EmbeddingIdentity;
  corpus: EmbeddingCorpus;
  stale_documents: { id: string; name: string; status: string; chunk_count: number;
    stored_label: string; stored_fingerprint: string }[];
}
export interface ReindexStarted {
  document_id: string; job_id: string; job_status: string;
  embedding: DocumentEmbeddingHealth;
}
export interface ModelStatus {
  llm: { model: string; provider: string; configured: boolean; mode: string };
  embedding: { model: string; dimensions: number; provider: string; configured: boolean; mode: string };
  reranking: { provider: string; configured: boolean };
  limits: { max_upload_mb: number; allowed_extensions: string[] };
}
export interface EvalRun {
  id: string; created_at: string | null; dataset_id: string; embedder: string; retriever_mode: string;
  cases_total: number; latency_ms_avg: number;
  results: {
    retrieval: { recall_at_k: number; mrr: number; top_k: number; avg_chunks_retrieved: number };
    answer: { expected_fact_hit_rate: number; unanswerable_refusal_rate: number | null; citation_validity_rate: number; note: string };
    cases: { question: string; answer: string; evidence_sufficient: boolean; retrieval_time_ms: number; total_ms: number }[];
  };
}

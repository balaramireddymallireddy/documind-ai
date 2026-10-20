export interface User { id: string; email: string; display_name: string }
export interface Document {
  id: string; original_filename: string; file_ext: string; file_size: number;
  page_count: number | null; status: "uploaded" | "processing" | "indexed" | "failed";
  error_message: string; chunk_count: number; collection_ids: string[]; created_at: string | null;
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

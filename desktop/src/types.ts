export type AppView = "chat" | "images";

export interface ProviderInfo {
  id: string;
  label: string;
  kind: "cli" | "api";
  available: boolean;
  unavailable_reason: string;
  default_model: string;
  models: string[];
  executable: string | null;
}

export interface ProvidersResponse {
  active_provider: string;
  providers: ProviderInfo[];
}

export interface ChatSettings {
  active_provider: string;
  cli_models: Record<string, string>;
  openai_base_url: string;
  openai_model: string;
  openai_api_key: string;
  rag_top_k: number;
  rag_dynamic: boolean;
  rag_min_score: number;
  rag_for_cli: boolean;
  strict_rag: boolean;
  compare_bilge_tokens: boolean;
  local_thinking_enabled: boolean;
  model_paths?: Record<string, string>;
}

export type ModelId = "bilge" | "siglip" | "gozcu";
export type ModelSourceKind = "custom" | "cache" | "missing";

export interface ModelStatusItem {
  id: ModelId;
  name: string;
  repo_id: string;
  required: boolean;
  category: string;
  description: string;
  estimated_size_mb: number;
  estimated_size_label: string;
  gated: boolean;
  installed: boolean;
  source: ModelSourceKind;
  path: string;
}

export interface ModelsStatusResponse {
  models: ModelStatusItem[];
  required_ready: boolean;
  vision_ready: boolean;
  missing_required: ModelId[];
}

export interface ModelDownloadProgress {
  model: ModelId;
  percent: number;
  downloaded_mb: number;
  total_mb: number;
  status: string;
}

export interface SourceFolderItem {
  path: string;
  name: string;
  kind: "dir" | "file" | "missing";
  exists: boolean;
}

export interface SourcesResponse {
  folders: SourceFolderItem[];
  file_count: number;
  chunk_count: number;
  image_count: number;
  config_path: string;
  db_path: string;
  added?: boolean;
  removed?: boolean;
}

export type ImageMatchSource = "görsel" | "metin" | "hibrit";

export interface ImageSearchResultItem {
  path: string;
  filename: string;
  score: number;
  similarity_pct: number;
  width: number;
  height: number;
  size: number;
  mtime: number;
  ocr_snippet?: string;
  match_source?: ImageMatchSource;
  source_pdf?: string | null;
  page_number?: number | null;
}

export interface ImageSearchResponse {
  query: string;
  total_indexed: number;
  results: ImageSearchResultItem[];
}

export interface SourceReference {
  path: string;
  filename: string;
  location_label: string;
  start_line: number;
  end_line: number;
  tur: string;
  score: number;
  snippet: string;
}

export interface TokenUsage {
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
}

export interface MessageTokenMetrics {
  with_bilge: TokenUsage | null;
  without_bilge: TokenUsage | null;
  compare_enabled: boolean;
}

export interface ChatSession {
  id: number;
  title: string;
  provider_id: string;
  model: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageItem {
  id: number;
  session_id: number;
  role: "user" | "assistant" | "system";
  content: string;
  sources: SourceReference[];
  usage: MessageTokenMetrics | null;
  usage_display: string;
  created_at: string;
  streaming?: boolean;
  status_hint?: string;
  error?: string;
}

export interface ReindexProgress {
  active: boolean;
  current: number;
  total: number;
  filename: string;
  status: string;
}

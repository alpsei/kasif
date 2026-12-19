import { invoke } from "@tauri-apps/api/core";
import type {
  ChatMessageItem,
  ChatSession,
  ChatSettings,
  ImageSearchResponse,
  ModelDownloadProgress,
  ModelId,
  ModelsStatusResponse,
  ProvidersResponse,
  SourceReference,
  SourcesResponse,
} from "@/types";

let cachedBaseUrl: string | null = null;

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function getBackendUrl(): Promise<string> {
  if (cachedBaseUrl) {
    return cachedBaseUrl;
  }
  if (isTauriRuntime()) {
    try {
      const url = await invoke<string>("get_backend_url");
      if (url) {
        cachedBaseUrl = url.replace(/\/+$/, "");
        return cachedBaseUrl;
      }
    } catch {
      // Geliştirme ortamı yedeğine düş
    }
  }
  const envUrl = import.meta.env.VITE_API_URL as string | undefined;
  cachedBaseUrl = (envUrl || "http://127.0.0.1:8765").replace(/\/+$/, "");
  return cachedBaseUrl;
}

export async function waitForBackendReady(timeoutMs = 20000): Promise<boolean> {
  const baseUrl = await getBackendUrl();
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    try {
      const res = await fetch(`${baseUrl}/api/health`);
      if (res.ok) return true;
    } catch {
      // Python arka ucu henüz ayağa kalkıyor
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  return false;
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const baseUrl = await getBackendUrl();
  const res = await fetch(`${baseUrl}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `İstek başarısız oldu (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // JSON değilse varsayılan mesajı koru
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchProviders(): Promise<ProvidersResponse> {
  return apiJson<ProvidersResponse>("/api/providers");
}

export async function fetchSettings(): Promise<ChatSettings> {
  return apiJson<ChatSettings>("/api/settings");
}

export async function updateSettings(
  patch: Partial<ChatSettings>
): Promise<ChatSettings> {
  return apiJson<ChatSettings>("/api/settings", {
    method: "PUT",
    body: JSON.stringify(patch),
  });
}

export async function testOpenAIModels(
  base_url: string,
  api_key: string
): Promise<{ ok: boolean; models: string[] }> {
  return apiJson<{ ok: boolean; models: string[] }>("/api/settings/test-models", {
    method: "POST",
    body: JSON.stringify({ base_url, api_key }),
  });
}

export async function fetchSources(): Promise<SourcesResponse> {
  return apiJson<SourcesResponse>("/api/sources");
}

export async function addSourcePath(path: string): Promise<SourcesResponse> {
  return apiJson<SourcesResponse>("/api/sources", {
    method: "POST",
    body: JSON.stringify({ path }),
  });
}

export async function removeSourcePath(path: string): Promise<SourcesResponse> {
  return apiJson<SourcesResponse>("/api/sources", {
    method: "DELETE",
    body: JSON.stringify({ path }),
  });
}

export async function fetchChats(): Promise<ChatSession[]> {
  const data = await apiJson<{ chats: ChatSession[] }>("/api/chats");
  return data.chats;
}

export async function createChat(params?: {
  title?: string;
  provider_id?: string;
  model?: string;
}): Promise<ChatSession> {
  return apiJson<ChatSession>("/api/chats", {
    method: "POST",
    body: JSON.stringify(params ?? {}),
  });
}

export async function fetchChatDetail(
  chatId: number
): Promise<{ chat: ChatSession; messages: ChatMessageItem[] }> {
  return apiJson<{ chat: ChatSession; messages: ChatMessageItem[] }>(
    `/api/chats/${chatId}`
  );
}

export async function deleteChat(chatId: number): Promise<void> {
  await apiJson(`/api/chats/${chatId}`, { method: "DELETE" });
}

export async function stopChatGeneration(chatId: number): Promise<void> {
  await apiJson(`/api/chats/${chatId}/stop`, { method: "POST" });
}

export async function openLocalFile(path: string): Promise<void> {
  await apiJson("/api/open-file", {
    method: "POST",
    body: JSON.stringify({ path }),
  });
}

export async function searchImages(
  query: string,
  k = 12
): Promise<ImageSearchResponse> {
  return apiJson<ImageSearchResponse>("/api/search/images", {
    method: "POST",
    body: JSON.stringify({ query, k }),
  });
}

export async function fetchModelsStatus(): Promise<ModelsStatusResponse> {
  return apiJson<ModelsStatusResponse>("/api/models/status");
}

export async function setModelLocalPath(
  model: ModelId,
  path: string
): Promise<{
  saved: boolean;
  model: ModelId;
  path: string;
  status: ModelsStatusResponse;
}> {
  return apiJson("/api/models/path", {
    method: "POST",
    body: JSON.stringify({ model, path }),
  });
}

export async function streamModelDownload(
  models: ModelId[],
  handlers: {
    onProgress?: (progress: ModelDownloadProgress) => void;
    onModelDone?: (model: ModelId, path: string) => void;
    onDone?: (status: ModelsStatusResponse) => void;
    onError?: (detail: string, model?: string) => void;
  }
): Promise<void> {
  const baseUrl = await getBackendUrl();
  const res = await fetch(`${baseUrl}/api/models/download`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ models }),
  });

  if (!res.ok) {
    let detail = `Model indirme başlatılamadı (${res.status})`;
    try {
      const b = (await res.json()) as { detail?: string };
      if (b.detail) detail = b.detail;
    } catch {
      // ignore
    }
    handlers.onError?.(detail);
    return;
  }

  await consumeSseStream(res, ({ event, data }) => {
    if (event === "progress") {
      handlers.onProgress?.({
        model: String(data.model ?? "") as ModelId,
        percent: Number(data.percent ?? 0),
        downloaded_mb: Number(data.downloaded_mb ?? 0),
        total_mb: Number(data.total_mb ?? 0),
        status: String(data.status ?? "İndiriliyor…"),
      });
    } else if (event === "model_done") {
      handlers.onModelDone?.(
        String(data.model ?? "") as ModelId,
        String(data.path ?? "")
      );
    } else if (event === "done") {
      handlers.onDone?.(data as unknown as ModelsStatusResponse);
    } else if (event === "error") {
      handlers.onError?.(
        String(data.detail ?? "Model indirilemedi."),
        typeof data.model === "string" ? data.model : undefined
      );
    }
  });
}

export function buildImageThumbnailUrl(
  baseUrl: string,
  imagePath: string,
  size = 480
): string {
  const params = new URLSearchParams({
    path: imagePath,
    size: String(size),
  });
  return `${baseUrl}/api/image-thumbnail?${params.toString()}`;
}

interface SseEvent {
  event: string;
  data: Record<string, unknown>;
}

async function consumeSseStream(
  response: Response,
  onEvent: (ev: SseEvent) => void
): Promise<void> {
  if (!response.body) return;
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processBlock = (block: string) => {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    try {
      const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
      onEvent({ event: eventName, data: parsed });
    } catch {
      // Bozuk JSON satırını sessizce atla
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      if (block.trim()) processBlock(block);
    }
  }
  if (buffer.trim()) processBlock(buffer);
}

export async function streamReindex(handlers: {
  onStatus?: (text: string) => void;
  onProgress?: (current: number, total: number, filename: string) => void;
  onDone?: (payload: {
    summary: string;
    file_count: number;
    chunk_count: number;
    image_count: number;
    warnings: string[];
  }) => void;
  onError?: (detail: string) => void;
}): Promise<void> {
  const baseUrl = await getBackendUrl();
  const res = await fetch(`${baseUrl}/api/reindex`, { method: "POST" });
  if (!res.ok) {
    let detail = `İndeksleme başlatılamadı (${res.status})`;
    try {
      const b = (await res.json()) as { detail?: string };
      if (b.detail) detail = b.detail;
    } catch {
      // ignore
    }
    handlers.onError?.(detail);
    return;
  }

  await consumeSseStream(res, ({ event, data }) => {
    if (event === "status" && typeof data.text === "string") {
      handlers.onStatus?.(data.text);
    } else if (event === "progress") {
      handlers.onProgress?.(
        Number(data.current ?? 0),
        Number(data.total ?? 1),
        String(data.filename ?? "")
      );
    } else if (event === "done") {
      const stats = (data.stats as { warnings?: string[] } | undefined) ?? {};
      handlers.onDone?.({
        summary: String(data.summary ?? "Tamamlandı."),
        file_count: Number(data.file_count ?? 0),
        chunk_count: Number(data.chunk_count ?? 0),
        image_count: Number(data.image_count ?? 0),
        warnings: Array.isArray(stats.warnings) ? stats.warnings : [],
      });
    } else if (event === "error") {
      handlers.onError?.(String(data.detail ?? "İndeksleme hatası."));
    }
  });
}

export async function streamChatMessage(
  chatId: number,
  body: {
    content: string;
    provider_id: string;
    model: string;
    use_rag: boolean;
    compare_bilge: boolean;
  },
  handlers: {
    signal?: AbortSignal;
    onSessionUpdate?: (id: number, title: string) => void;
    onStatus?: (text: string) => void;
    onSources?: (sources: SourceReference[]) => void;
    onDelta?: (text: string) => void;
    onDone?: (message: ChatMessageItem) => void;
    onCancelled?: () => void;
    onError?: (detail: string) => void;
  }
): Promise<void> {
  const baseUrl = await getBackendUrl();
  const res = await fetch(`${baseUrl}/api/chats/${chatId}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: handlers.signal,
  });

  if (!res.ok) {
    let detail = `Mesaj gönderilemedi (${res.status})`;
    try {
      const b = (await res.json()) as { detail?: string };
      if (b.detail) detail = b.detail;
    } catch {
      // ignore
    }
    handlers.onError?.(detail);
    return;
  }

  await consumeSseStream(res, ({ event, data }) => {
    if (event === "session") {
      handlers.onSessionUpdate?.(Number(data.id), String(data.title ?? ""));
    } else if (event === "status" && typeof data.text === "string") {
      handlers.onStatus?.(data.text);
    } else if (event === "sources" && Array.isArray(data.sources)) {
      handlers.onSources?.(data.sources as SourceReference[]);
    } else if (event === "delta" && typeof data.text === "string") {
      handlers.onDelta?.(data.text);
    } else if (event === "done") {
      handlers.onDone?.(data as unknown as ChatMessageItem);
    } else if (event === "cancelled") {
      handlers.onCancelled?.();
    } else if (event === "error") {
      handlers.onError?.(String(data.detail ?? "Yanıt alınamadı."));
    }
  });
}

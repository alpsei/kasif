import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { ChatArea } from "@/components/ChatArea";
import { ImageSearchView } from "@/components/ImageSearchView";
import { ModelSetupModal } from "@/components/ModelSetupModal";
import { SettingsModal } from "@/components/SettingsModal";
import { Sidebar } from "@/components/Sidebar";
import { TopBar } from "@/components/TopBar";
import {
  addSourcePath,
  createChat,
  deleteChat,
  fetchChatDetail,
  fetchChats,
  fetchModelsStatus,
  fetchProviders,
  fetchSettings,
  fetchSources,
  removeSourcePath,
  stopChatGeneration,
  streamChatMessage,
  streamReindex,
  updateSettings,
  waitForBackendReady,
} from "@/lib/api";
import type {
  AppView,
  ChatMessageItem,
  ChatSession,
  ChatSettings,
  ModelsStatusResponse,
  ProviderInfo,
  ReindexProgress,
  SourceFolderItem,
} from "@/types";

const DEFAULT_SETTINGS: ChatSettings = {
  active_provider: "claude",
  cli_models: {},
  openai_base_url: "http://localhost:11434/v1",
  openai_model: "llama3.2",
  openai_api_key: "",
  rag_top_k: 8,
  rag_dynamic: true,
  rag_min_score: 0.45,
  rag_for_cli: true,
  strict_rag: false,
  compare_bilge_tokens: false,
  local_thinking_enabled: false,
};

export default function App() {
  const [booting, setBooting] = useState(true);
  const [bootError, setBootError] = useState("");

  const [activeView, setActiveView] = useState<AppView>("chat");
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [settings, setSettings] = useState<ChatSettings>(DEFAULT_SETTINGS);
  const [sources, setSources] = useState<SourceFolderItem[]>([]);
  const [fileCount, setFileCount] = useState(0);
  const [chunkCount, setChunkCount] = useState(0);
  const [imageCount, setImageCount] = useState(0);
  const [configPath, setConfigPath] = useState("");
  const [dbPath, setDbPath] = useState("");
  const [sidebarStatus, setSidebarStatus] = useState("Hazır");

  const [chats, setChats] = useState<ChatSession[]>([]);
  const [activeChatId, setActiveChatId] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [modelSetupOpen, setModelSetupOpen] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [statusHint, setStatusHint] = useState("");
  const [reindex, setReindex] = useState<ReindexProgress>({
    active: false,
    current: 0,
    total: 0,
    filename: "",
    status: "",
  });

  const abortRef = useRef<AbortController | null>(null);
  const streamingChatIdRef = useRef<number | null>(null);

  const loadInitialState = useCallback(async () => {
    setBooting(true);
    setBootError("");
    const ready = await waitForBackendReady();
    if (!ready) {
      setBootError(
        "Kâşif yerel Python arka ucuna bağlanılamadı. Python ortamının ve `kasif` paketinin kurulu olduğundan emin olun."
      );
      setBooting(false);
      return;
    }

    try {
      const [provData, settingsData, sourceData, chatList, modelData] =
        await Promise.all([
          fetchProviders(),
          fetchSettings(),
          fetchSources(),
          fetchChats(),
          fetchModelsStatus(),
        ]);
      setProviders(provData.providers);
      setSettings({
        ...settingsData,
        active_provider: provData.active_provider || settingsData.active_provider,
      });
      setSources(sourceData.folders);
      setFileCount(sourceData.file_count);
      setChunkCount(sourceData.chunk_count);
      setImageCount(sourceData.image_count ?? 0);
      setConfigPath(sourceData.config_path);
      setDbPath(sourceData.db_path);
      setSidebarStatus(`${sourceData.folders.length} kaynak yapılandırıldı`);
      setChats(chatList);
      setModelsStatus(modelData);
      if (!modelData.required_ready) {
        setModelSetupOpen(true);
      }
    } catch (err) {
      setBootError(
        err instanceof Error ? err.message : "Başlangıç verileri yüklenemedi."
      );
    } finally {
      setBooting(false);
    }
  }, []);

  useEffect(() => {
    void loadInitialState();
  }, [loadInitialState]);

  const activeProvider = providers.find((p) => p.id === settings.active_provider);

  const applySettingsPatch = async (patch: Partial<ChatSettings>) => {
    const updated = await updateSettings(patch);
    setSettings(updated);
  };

  const handleSelectProvider = (providerId: string) => {
    void applySettingsPatch({ active_provider: providerId });
  };

  const handleChangeModel = (model: string) => {
    if (settings.active_provider === "openai_compat") {
      setSettings((prev) => ({ ...prev, openai_model: model }));
      void updateSettings({ openai_model: model });
    } else {
      const nextCliModels = {
        ...settings.cli_models,
        [settings.active_provider]: model,
      };
      setSettings((prev) => ({ ...prev, cli_models: nextCliModels }));
      void updateSettings({ cli_models: nextCliModels });
    }
  };

  const handleToggleCompare = (checked: boolean) => {
    setSettings((prev) => ({ ...prev, compare_bilge_tokens: checked }));
    void updateSettings({ compare_bilge_tokens: checked });
  };

  const handleToggleRagForCli = () => {
    const next = !settings.rag_for_cli;
    setSettings((prev) => ({ ...prev, rag_for_cli: next }));
    void updateSettings({ rag_for_cli: next });
  };

  const handleAddSource = async (path: string) => {
    try {
      const res = await addSourcePath(path);
      setSources(res.folders);
      setFileCount(res.file_count);
      setChunkCount(res.chunk_count);
      setImageCount(res.image_count ?? 0);
      setSidebarStatus(res.added ? "Kaynak eklendi" : "Kaynak zaten listede");
    } catch (err) {
      setSidebarStatus(err instanceof Error ? err.message : "Kaynak eklenemedi");
    }
  };

  const handleRemoveSource = async (path: string) => {
    try {
      const res = await removeSourcePath(path);
      setSources(res.folders);
      setFileCount(res.file_count);
      setChunkCount(res.chunk_count);
      setImageCount(res.image_count ?? 0);
      setSidebarStatus("Kaynak kaldırıldı. Temizlemek için Yeniden indeksle'ye basın.");
    } catch (err) {
      setSidebarStatus(err instanceof Error ? err.message : "Kaynak kaldırılamadı");
    }
  };

  const handleStartReindex = () => {
    if (reindex.active) return;
    setReindex({
      active: true,
      current: 0,
      total: 0,
      filename: "",
      status: "Başlatılıyor…",
    });

    void streamReindex({
      onStatus: (text) =>
        setReindex((prev) => ({ ...prev, status: text })),
      onProgress: (current, total, filename) =>
        setReindex({ active: true, current, total, filename, status: "" }),
      onDone: (payload) => {
        setFileCount(payload.file_count);
        setChunkCount(payload.chunk_count);
        setImageCount(payload.image_count ?? 0);
        setSidebarStatus(payload.summary);
        setReindex({ active: false, current: 0, total: 0, filename: "", status: "" });
      },
      onError: (detail) => {
        setSidebarStatus(`Hata: ${detail}`);
        setReindex({ active: false, current: 0, total: 0, filename: "", status: "" });
      },
    });
  };

  const handleStop = () => {
    setStatusHint("Durduruluyor…");
    abortRef.current?.abort();
    const cid = streamingChatIdRef.current;
    if (cid !== null) {
      void stopChatGeneration(cid).catch(() => {});
    }
  };

  const handleNewChat = () => {
    if (isGenerating) handleStop();
    setActiveView("chat");
    setActiveChatId(null);
    setMessages([]);
    setStatusHint("");
  };

  const handleSelectChat = async (id: number) => {
    if (isGenerating) handleStop();
    setActiveView("chat");
    try {
      const detail = await fetchChatDetail(id);
      setActiveChatId(detail.chat.id);
      setMessages(detail.messages);
      setStatusHint("");
    } catch {
      // ignore
    }
  };

  const handleDeleteChat = async (id: number) => {
    await deleteChat(id);
    setChats((prev) => prev.filter((c) => c.id !== id));
    if (activeChatId === id) {
      setActiveChatId(null);
      setMessages([]);
    }
  };

  const handleSendMessage = async (text: string) => {
    if (isGenerating) return;
    const providerId = settings.active_provider;
    const modelName =
      providerId === "openai_compat"
        ? settings.openai_model
        : settings.cli_models[providerId] || activeProvider?.default_model || "";

    let chatId = activeChatId;
    if (chatId === null) {
      const created = await createChat({
        title: "Yeni sohbet",
        provider_id: providerId,
        model: modelName,
      });
      chatId = created.id;
      setActiveChatId(chatId);
      setChats((prev) => [created, ...prev]);
    }

    const tempUserId = -Date.now();
    const tempAssistantId = tempUserId - 1;
    const nowIso = new Date().toISOString();

    setMessages((prev) => [
      ...prev,
      {
        id: tempUserId,
        session_id: chatId!,
        role: "user",
        content: text,
        sources: [],
        usage: null,
        usage_display: "",
        created_at: nowIso,
      },
      {
        id: tempAssistantId,
        session_id: chatId!,
        role: "assistant",
        content: "",
        sources: [],
        usage: null,
        usage_display: "",
        created_at: nowIso,
        streaming: true,
        status_hint: "Hazırlanıyor…",
      },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;
    streamingChatIdRef.current = chatId;
    setIsGenerating(true);
    setStatusHint("Hazırlanıyor…");

    const useRag = activeProvider?.kind === "api" ? true : settings.rag_for_cli;

    try {
      await streamChatMessage(
        chatId,
        {
          content: text,
          provider_id: providerId,
          model: modelName,
          use_rag: useRag,
          compare_bilge: settings.compare_bilge_tokens,
        },
        {
          signal: controller.signal,
          onSessionUpdate: (id, title) => {
            setChats((prev) =>
              prev.map((c) => (c.id === id ? { ...c, title } : c))
            );
          },
          onStatus: (hint) => {
            setStatusHint(hint);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId ? { ...m, status_hint: hint } : m
              )
            );
          },
          onSources: (srcs) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId ? { ...m, sources: srcs } : m
              )
            );
          },
          onDelta: (delta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, content: m.content + delta }
                  : m
              )
            );
          },
          onDone: (savedMsg) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...savedMsg, streaming: false, status_hint: undefined }
                  : m
              )
            );
            void fetchChats().then(setChats).catch(() => {});
          },
          onCancelled: () => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      streaming: false,
                      content: m.content || "*Yanıt durduruldu.*",
                      status_hint: undefined,
                    }
                  : m
              )
            );
          },
          onError: (detail) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, streaming: false, error: detail, status_hint: undefined }
                  : m
              )
            );
          },
        }
      );
    } catch (err) {
      const aborted = err instanceof DOMException && err.name === "AbortError";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === tempAssistantId
            ? {
                ...m,
                streaming: false,
                status_hint: undefined,
                content: aborted
                  ? m.content || "*Yanıt durduruldu.*"
                  : m.content,
                error: aborted
                  ? undefined
                  : err instanceof Error
                    ? err.message
                    : "Bağlantı hatası",
              }
            : m
        )
      );
    } finally {
      abortRef.current = null;
      streamingChatIdRef.current = null;
      setIsGenerating(false);
      setStatusHint("");
    }
  };

  if (booting) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 bg-white text-slate-600">
        <img src="/kasif_icon.png" alt="Kâşif" className="h-12 w-12 rounded-xl" />
        <div className="flex items-center gap-2 text-sm">
          <Loader2 className="h-4 w-4 animate-spin text-[#255E8A]" />
          Kâşif yerel servisi başlatılıyor…
        </div>
      </div>
    );
  }

  if (bootError) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 bg-white px-6 text-center">
        <img src="/kasif_icon.png" alt="Kâşif" className="h-12 w-12 rounded-xl" />
        <div className="max-w-md space-y-1.5">
          <h2 className="text-base font-semibold text-slate-900">
            Yerel arka uca bağlanılamadı
          </h2>
          <p className="text-sm text-slate-600">{bootError}</p>
        </div>
        <button
          type="button"
          onClick={() => void loadInitialState()}
          className="rounded-lg bg-[#255E8A] px-4 py-2 text-sm font-medium text-white hover:bg-[#1D4C70] cursor-pointer"
        >
          Tekrar dene
        </button>
      </div>
    );
  }

  return (
    <div className="flex h-full w-full overflow-hidden bg-white text-slate-900">
      <Sidebar
        activeView={activeView}
        onChangeView={setActiveView}
        imageCount={imageCount}
        chats={chats}
        activeChatId={activeChatId}
        sources={sources}
        reindex={reindex}
        sidebarStatus={sidebarStatus}
        onNewChat={handleNewChat}
        onSelectChat={(id) => void handleSelectChat(id)}
        onDeleteChat={(id) => void handleDeleteChat(id)}
        onAddSource={handleAddSource}
        onRemoveSource={handleRemoveSource}
        onStartReindex={handleStartReindex}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        <TopBar
          activeView={activeView}
          providers={providers}
          settings={settings}
          fileCount={fileCount}
          chunkCount={chunkCount}
          imageCount={imageCount}
          disabled={isGenerating}
          onSelectProvider={handleSelectProvider}
          onChangeModel={handleChangeModel}
          onToggleCompare={handleToggleCompare}
          onOpenSettings={() => setSettingsOpen(true)}
        />

        {activeView === "images" ? (
          <ImageSearchView imageCount={imageCount} />
        ) : (
          <ChatArea
            messages={messages}
            fileCount={fileCount}
            chunkCount={chunkCount}
            imageCount={imageCount}
            settings={settings}
            activeProvider={activeProvider}
            isGenerating={isGenerating}
            statusHint={statusHint}
            onSend={(text) => void handleSendMessage(text)}
            onStop={handleStop}
            onToggleRagForCli={handleToggleRagForCli}
          />
        )}
      </main>

      <ModelSetupModal
        open={modelSetupOpen}
        onOpenChange={setModelSetupOpen}
        status={modelsStatus}
        onStatusChange={setModelsStatus}
      />

      <SettingsModal
        open={settingsOpen}
        onOpenChange={setSettingsOpen}
        settings={settings}
        providers={providers}
        modelsStatus={modelsStatus}
        onModelsStatusChange={setModelsStatus}
        configPath={configPath}
        dbPath={dbPath}
        onSave={applySettingsPatch}
      />
    </div>
  );
}

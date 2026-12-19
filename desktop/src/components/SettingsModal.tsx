import { useEffect, useState } from "react";
import { CheckCircle2, Eye, EyeOff, Loader2, XCircle } from "lucide-react";
import { ModelManagerPanel } from "@/components/ModelSetupModal";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { testOpenAIModels } from "@/lib/api";
import { cn } from "@/lib/utils";
import type {
  ChatSettings,
  ModelsStatusResponse,
  ProviderInfo,
} from "@/types";

interface SettingsModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  settings: ChatSettings;
  providers: ProviderInfo[];
  modelsStatus: ModelsStatusResponse | null;
  onModelsStatusChange: (next: ModelsStatusResponse) => void;
  configPath: string;
  dbPath: string;
  onSave: (patch: Partial<ChatSettings>) => Promise<void>;
}

export function SettingsModal({
  open,
  onOpenChange,
  settings,
  providers,
  modelsStatus,
  onModelsStatusChange,
  configPath,
  dbPath,
  onSave,
}: SettingsModalProps) {
  const [activeTab, setActiveTab] = useState<"general" | "models">("general");
  const [modelsBusy, setModelsBusy] = useState(false);

  const [baseUrl, setBaseUrl] = useState(settings.openai_base_url);
  const [modelName, setModelName] = useState(settings.openai_model);
  const [apiKey, setApiKey] = useState(settings.openai_api_key);
  const [showKey, setShowKey] = useState(false);

  const [ragDynamic, setRagDynamic] = useState(settings.rag_dynamic);
  const [ragTopK, setRagTopK] = useState(settings.rag_top_k);
  const [ragMinScore, setRagMinScore] = useState(settings.rag_min_score);
  const [ragForCli, setRagForCli] = useState(settings.rag_for_cli);
  const [strictRag, setStrictRag] = useState(settings.strict_rag);
  const [localThinkingEnabled, setLocalThinkingEnabled] = useState(
    Boolean(settings.local_thinking_enabled)
  );

  const [probing, setProbing] = useState(false);
  const [probeModels, setProbeModels] = useState<string[]>([]);
  const [probeMsg, setProbeMsg] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    setBaseUrl(settings.openai_base_url);
    setModelName(settings.openai_model);
    setApiKey(settings.openai_api_key);
    setRagDynamic(settings.rag_dynamic);
    setRagTopK(settings.rag_top_k);
    setRagMinScore(settings.rag_min_score);
    setRagForCli(settings.rag_for_cli);
    setStrictRag(settings.strict_rag);
    setLocalThinkingEnabled(Boolean(settings.local_thinking_enabled));
    setProbeMsg("");
    setProbeModels([]);
  }, [open, settings]);

  const handleTestModels = async () => {
    setProbing(true);
    setProbeMsg("Sunucuya bağlanılıyor…");
    try {
      const res = await testOpenAIModels(baseUrl.trim(), apiKey.trim());
      setProbeModels(res.models);
      if (res.models.length > 0) {
        setProbeMsg(`${res.models.length} model bulundu.`);
        if (!modelName.trim()) setModelName(res.models[0]);
      } else {
        setProbeMsg("Bağlantı başarılı ancak model listesi boş döndü.");
      }
    } catch (err) {
      setProbeMsg(err instanceof Error ? err.message : "Bağlantı hatası.");
    } finally {
      setProbing(false);
    }
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave({
        openai_base_url: baseUrl.trim() || "http://localhost:11434/v1",
        openai_model: modelName.trim() || "llama3.2",
        openai_api_key: apiKey.trim(),
        rag_dynamic: ragDynamic,
        rag_top_k: Math.max(1, Math.min(20, Number(ragTopK) || 8)),
        rag_min_score: Math.max(
          0.1,
          Math.min(0.95, Number(ragMinScore) || 0.45)
        ),
        rag_for_cli: ragForCli,
        strict_rag: strictRag,
        local_thinking_enabled: localThinkingEnabled,
      });
      onOpenChange(false);
    } finally {
      setSaving(false);
    }
  };

  const cliProviders = providers.filter((p) => p.kind === "cli");
  const missingCount = (modelsStatus?.models ?? []).filter(
    (m) => !m.installed
  ).length;

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (modelsBusy) return;
        onOpenChange(nextOpen);
      }}
    >
      <DialogContent className="flex max-h-[90vh] w-[calc(100vw-2rem)] max-w-[640px] flex-col overflow-x-hidden overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Kâşif Ayarları</DialogTitle>
          <DialogDescription>
            Yerel / OpenAI uyumlu API bağlantısı, RAG eşiği, CLI durumları ve yerel modelleri yönetin.
          </DialogDescription>
        </DialogHeader>

        {/* Sekme Geçişi: Genel & RAG / Modeller */}
        <div className="grid grid-cols-2 gap-1 rounded-lg border border-slate-200 bg-slate-100/80 p-1">
          <button
            type="button"
            disabled={modelsBusy}
            onClick={() => setActiveTab("general")}
            className={cn(
              "rounded-md px-3 py-1.5 text-[12.5px] font-medium transition-all cursor-pointer",
              activeTab === "general"
                ? "bg-white text-[#1D4C70] shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            )}
          >
            Genel & RAG
          </button>
          <button
            type="button"
            disabled={modelsBusy}
            onClick={() => setActiveTab("models")}
            className={cn(
              "flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-[12.5px] font-medium transition-all cursor-pointer",
              activeTab === "models"
                ? "bg-white text-[#1D4C70] shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            )}
          >
            Modeller
            {missingCount > 0 && (
              <span className="rounded-full bg-amber-100 px-1.5 text-[10.5px] font-semibold text-amber-800">
                {missingCount} eksik
              </span>
            )}
          </button>
        </div>

        {activeTab === "models" ? (
          <>
            <ModelManagerPanel
              status={modelsStatus}
              onStatusChange={onModelsStatusChange}
              onBusyChange={setModelsBusy}
            />
            <DialogFooter>
              <Button
                type="button"
                variant="outline"
                disabled={modelsBusy}
                onClick={() => onOpenChange(false)}
              >
                Kapat
              </Button>
            </DialogFooter>
          </>
        ) : (
          <>
            <div className="space-y-4">
          {/* 1. Yerel / OpenAI Uyumlu API */}
          <section className="space-y-3 rounded-xl border border-slate-200 bg-[#FAFBFD] p-4">
            <h3 className="text-[13px] font-semibold text-[#255E8A]">
              Yerel / OpenAI Uyumlu API (Ollama, LM Studio, Uzak Sunucu)
            </h3>

            <div className="grid gap-2.5">
              <div className="grid grid-cols-[96px_1fr] items-center gap-3">
                <label className="text-[12.5px] font-medium text-slate-700">
                  Base URL
                </label>
                <Input
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="http://localhost:11434/v1"
                />
              </div>

              <div className="grid grid-cols-[96px_1fr] items-center gap-3">
                <label className="text-[12.5px] font-medium text-slate-700">
                  Model Adı
                </label>
                <div className="flex gap-2">
                  <Input
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    placeholder="llama3.2"
                  />
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => void handleTestModels()}
                    disabled={probing}
                    className="shrink-0"
                  >
                    {probing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    Modelleri Getir
                  </Button>
                </div>
              </div>

              {probeModels.length > 0 && (
                <div className="grid grid-cols-[96px_1fr] items-start gap-3">
                  <span />
                  <div className="flex flex-wrap gap-1.5">
                    {probeModels.slice(0, 8).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setModelName(m)}
                        className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11.5px] text-slate-700 transition-colors hover:border-[#255E8A] hover:text-[#255E8A] cursor-pointer"
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-[96px_1fr] items-center gap-3">
                <label className="text-[12.5px] font-medium text-slate-700">
                  API Key
                </label>
                <div className="flex gap-2">
                  <Input
                    type={showKey ? "text" : "password"}
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder="Yerel sunucular için boş bırakabilirsiniz"
                  />
                  <Button
                    type="button"
                    variant="outline"
                    size="icon"
                    onClick={() => setShowKey((v) => !v)}
                    title={showKey ? "Gizle" : "Göster"}
                    className="h-9 w-9 shrink-0"
                  >
                    {showKey ? (
                      <EyeOff className="h-4 w-4 text-slate-500" />
                    ) : (
                      <Eye className="h-4 w-4 text-slate-500" />
                    )}
                  </Button>
                </div>
              </div>

              {probeMsg && (
                <p className="pl-[108px] text-[12px] text-slate-600">{probeMsg}</p>
              )}

              <div className="flex items-start justify-between gap-3 rounded-lg border border-slate-200/80 bg-white px-3 py-2.5">
                <div className="min-w-0 space-y-0.5">
                  <div className="text-[12.5px] font-medium text-slate-800">
                    Yerel Model Düşünme Modu (Thinking)
                  </div>
                  <p className="text-[11.5px] leading-snug text-slate-500">
                    Qwen gibi yerel modellerde kapalı tutmak yanıtı hızlandırır ve boş yanıtları önler.
                  </p>
                </div>
                <Switch
                  checked={localThinkingEnabled}
                  onCheckedChange={setLocalThinkingEnabled}
                  className="mt-0.5 shrink-0"
                />
              </div>
            </div>
          </section>

          {/* 2. Yerel Belge Bağlamı (RAG) */}
          <section className="space-y-3 rounded-xl border border-slate-200 bg-[#FAFBFD] p-4">
            <h3 className="text-[13px] font-semibold text-[#255E8A]">
              Yerel Belge Bağlamı (RAG)
            </h3>

            <div className="grid grid-cols-[110px_1fr] items-center gap-3">
              <label className="text-[12.5px] font-medium text-slate-700">
                Bağlam seçimi
              </label>
              <Select
                value={ragDynamic ? "dynamic" : "fixed"}
                onValueChange={(val) => setRagDynamic(val === "dynamic")}
              >
                <SelectTrigger className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="dynamic">
                    Dinamik (Otomatik — eşik üstü)
                  </SelectItem>
                  <SelectItem value="fixed">Sabit parça sayısı</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-slate-700">
                  {ragDynamic ? "Üst sınır (aday)" : "Parça sayısı"}
                </label>
                <Input
                  type="number"
                  min={1}
                  max={20}
                  value={ragTopK}
                  onChange={(e) => setRagTopK(Number(e.target.value))}
                />
              </div>

              <div className="space-y-1">
                <label
                  className={
                    ragDynamic
                      ? "text-[12px] font-medium text-slate-700"
                      : "text-[12px] font-medium text-slate-400"
                  }
                >
                  Benzerlik eşiği
                </label>
                <Input
                  type="number"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  disabled={!ragDynamic}
                  value={ragMinScore}
                  onChange={(e) => setRagMinScore(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="space-y-2.5 pt-1">
              <label className="flex items-center gap-2.5 text-[13px] text-slate-800 cursor-pointer">
                <Checkbox
                  checked={ragForCli}
                  onCheckedChange={(v) => setRagForCli(v === true)}
                />
                <span>CLI sağlayıcılarına yerel belge bağlamı ekle</span>
              </label>

              <label className="flex items-center gap-2.5 text-[13px] text-slate-800 cursor-pointer">
                <Checkbox
                  checked={strictRag}
                  onCheckedChange={(v) => setStrictRag(v === true)}
                />
                <span>Sadece belgelerden yanıtla (Katı RAG)</span>
              </label>
            </div>
          </section>

          {/* 3. CLI Sağlayıcı Durumu */}
          <section className="space-y-2 rounded-xl border border-slate-200 bg-[#FAFBFD] p-4">
            <h3 className="text-[13px] font-semibold text-[#255E8A]">
              CLI Sağlayıcı Durumu (Abonelik Tabanlı, MCP'siz Vanilla)
            </h3>
            <div className="space-y-1.5">
              {cliProviders.map((cli) => (
                <div
                  key={cli.id}
                  className="flex items-center gap-2 text-[12.5px]"
                >
                  {cli.available ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                  ) : (
                    <XCircle className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                  )}
                  <span className="font-medium text-slate-800">{cli.label}:</span>
                  <span
                    className={
                      cli.available
                        ? "truncate text-emerald-700"
                        : "text-slate-500"
                    }
                    title={cli.executable || cli.unavailable_reason}
                  >
                    {cli.available ? `Kurulu (${cli.executable})` : "Kurulu değil"}
                  </span>
                </div>
              ))}
            </div>
          </section>

          {/* 4. Aktif Yapılandırma */}
          <div className="space-y-0.5 px-1 text-[11.5px] text-slate-500">
            <div className="truncate" title={configPath}>
              Yapılandırma: {configPath}
            </div>
            <div className="truncate" title={dbPath}>
              İndeks veritabanı: {dbPath}
            </div>
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            İptal
          </Button>
          <Button onClick={() => void handleSave()} disabled={saving}>
            {saving ? "Kaydediliyor…" : "Kaydet"}
          </Button>
        </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}

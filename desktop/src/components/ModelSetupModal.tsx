import { useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FolderOpen,
  HardDrive,
  Loader2,
  RefreshCw,
} from "lucide-react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Progress } from "@/components/ui/progress";
import {
  fetchModelsStatus,
  isTauriRuntime,
  setModelLocalPath,
  streamModelDownload,
} from "@/lib/api";
import { cn } from "@/lib/utils";
import type {
  ModelDownloadProgress,
  ModelId,
  ModelsStatusResponse,
  ModelStatusItem,
} from "@/types";

function formatSizeMb(mb: number): string {
  if (!Number.isFinite(mb) || mb <= 0) return "0 MB";
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(2).replace(".", ",")} GB`;
  }
  return `${Math.round(mb)} MB`;
}

interface ModelManagerPanelProps {
  status: ModelsStatusResponse | null;
  onStatusChange: (next: ModelsStatusResponse) => void;
  onBusyChange?: (busy: boolean) => void;
}

export function ModelManagerPanel({
  status,
  onStatusChange,
  onBusyChange,
}: ModelManagerPanelProps) {
  const [downloadingModel, setDownloadingModel] = useState<ModelId | null>(null);
  const [progressByModel, setProgressByModel] = useState<
    Partial<Record<ModelId, ModelDownloadProgress>>
  >({});
  const [errorByModel, setErrorByModel] = useState<
    Partial<Record<ModelId, string>>
  >({});
  const [globalError, setGlobalError] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const isBusy = downloadingModel !== null;

  const setBusy = (model: ModelId | null) => {
    setDownloadingModel(model);
    onBusyChange?.(model !== null);
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    setGlobalError("");
    try {
      const fresh = await fetchModelsStatus();
      onStatusChange(fresh);
    } catch (err) {
      setGlobalError(
        err instanceof Error ? err.message : "Model durumu kontrol edilemedi."
      );
    } finally {
      setRefreshing(false);
    }
  };

  const handlePickFolder = async (model: ModelStatusItem) => {
    setErrorByModel((prev) => ({ ...prev, [model.id]: undefined }));
    setGlobalError("");

    let selectedPath = "";
    if (isTauriRuntime()) {
      const selected = await openDialog({
        directory: true,
        multiple: false,
        title: `${model.name} yerel klasörünü seç`,
      });
      if (typeof selected === "string" && selected) {
        selectedPath = selected;
      }
    } else {
      const manual = window.prompt(
        `${model.name} için yerel klasör yolunu girin:`,
        model.path || ""
      );
      if (manual?.trim()) {
        selectedPath = manual.trim();
      }
    }

    if (!selectedPath) return;

    try {
      const res = await setModelLocalPath(model.id, selectedPath);
      onStatusChange(res.status);
    } catch (err) {
      setErrorByModel((prev) => ({
        ...prev,
        [model.id]:
          err instanceof Error ? err.message : "Klasör yolu doğrulanamadı.",
      }));
    }
  };

  const handleDownload = async (modelIds: ModelId[]) => {
    if (isBusy || modelIds.length === 0) return;
    setGlobalError("");
    const primary = modelIds[0];
    setBusy(primary);
    setErrorByModel((prev) => {
      const next = { ...prev };
      for (const id of modelIds) delete next[id];
      return next;
    });

    try {
      await streamModelDownload(modelIds, {
        onProgress: (prog) => {
          setDownloadingModel(prog.model);
          setProgressByModel((prev) => ({ ...prev, [prog.model]: prog }));
        },
        onModelDone: (mid) => {
          setProgressByModel((prev) => ({
            ...prev,
            [mid]: {
              model: mid,
              percent: 100,
              downloaded_mb: prev[mid]?.total_mb ?? 0,
              total_mb: prev[mid]?.total_mb ?? 0,
              status: "Tamamlandı",
            },
          }));
        },
        onDone: (updatedStatus) => {
          onStatusChange(updatedStatus);
        },
        onError: (detail, mid) => {
          if (mid && (mid === "bilge" || mid === "siglip" || mid === "gozcu")) {
            setErrorByModel((prev) => ({ ...prev, [mid]: detail }));
          } else {
            setGlobalError(detail);
          }
        },
      });
    } catch (err) {
      setGlobalError(
        err instanceof Error ? err.message : "İndirme sırasında hata oluştu."
      );
    } finally {
      setBusy(null);
      try {
        const fresh = await fetchModelsStatus();
        onStatusChange(fresh);
      } catch {
        // ignore
      }
    }
  };

  const models = status?.models ?? [];

  return (
    <div className="w-full min-w-0 space-y-3 overflow-x-hidden">
      <div className="flex min-w-0 items-center justify-between gap-2">
        <div className="min-w-0 flex-1 break-words text-[12px] text-slate-500">
          Yerel klasör seçebilir veya Hugging Face üzerinden doğrudan indirebilirsiniz.
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={refreshing || isBusy}
          onClick={() => void handleRefresh()}
          className="h-7.5 shrink-0 gap-1.5 px-2.5 text-[12px] text-slate-600"
        >
          <RefreshCw className={cn("h-3.5 w-3.5", refreshing && "animate-spin")} />
          Yenile
        </Button>
      </div>

      {globalError && (
        <div className="min-w-0 break-words rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-[12.5px] text-rose-800">
          {globalError}
        </div>
      )}

      <div className="min-w-0 space-y-2.5">
        {models.map((model) => {
          const activeProg = progressByModel[model.id];
          const isThisDownloading = downloadingModel === model.id;
          const modelErr = errorByModel[model.id];

          return (
            <div
              key={model.id}
              className="w-full min-w-0 overflow-hidden rounded-xl border border-slate-200 bg-[#FAFBFD] p-3.5 transition-colors"
            >
              <div className="min-w-0 space-y-1.5">
                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  <span className="break-words text-[13.5px] font-semibold text-slate-900">
                    {model.name}
                  </span>

                  <span
                    className={cn(
                      "shrink-0 rounded-full border px-2 py-0.2 text-[10.5px] font-medium",
                      model.required
                        ? "border-[#BDD7EA] bg-[#EBF3F9] text-[#1E4F75]"
                        : "border-slate-200 bg-white text-slate-600"
                    )}
                  >
                    {model.required ? "Zorunlu" : "İsteğe bağlı"} · {model.category}
                  </span>

                  <span
                    className={cn(
                      "inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.2 text-[10.5px] font-medium",
                      model.installed
                        ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                        : "border-amber-200 bg-amber-50 text-amber-800"
                    )}
                  >
                    {model.installed ? (
                      <>
                        <CheckCircle2 className="h-3 w-3" />
                        Kurulu
                      </>
                    ) : (
                      <>
                        <AlertCircle className="h-3 w-3" />
                        Eksik
                      </>
                    )}
                  </span>
                </div>

                <p className="break-words text-[12px] leading-relaxed text-slate-600">
                  {model.description}
                </p>

                <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-slate-500">
                  <span className="break-all font-mono">{model.repo_id}</span>
                  <span className="shrink-0">Tahmini: {model.estimated_size_label}</span>
                </div>

                {model.installed && model.path && (
                  <div
                    className="flex min-w-0 max-w-full items-center gap-1.5 overflow-hidden pt-0.5 text-[11px] text-slate-500"
                    title={model.path}
                  >
                    <HardDrive className="h-3 w-3 shrink-0 text-slate-400" />
                    <span className="shrink-0 font-medium text-slate-600">
                      {model.source === "custom" ? "Özel klasör:" : "HF önbelleği:"}
                    </span>
                    <span className="min-w-0 flex-1 truncate font-mono">
                      {model.path}
                    </span>
                  </div>
                )}

                {!model.installed && model.gated && (
                  <div className="break-words pt-0.5 text-[11px] text-slate-500">
                    Not: Korumalı Hugging Face deposudur; indirmek için lisans onayı ve{" "}
                    <code className="rounded bg-slate-100 px-1 py-0.2 text-[10.5px]">
                      huggingface-cli login
                    </code>{" "}
                    gerekebilir veya mevcut yerel klasörü seçebilirsiniz.
                  </div>
                )}
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-end gap-2 border-t border-slate-200/70 pt-2.5">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={isBusy}
                  onClick={() => void handlePickFolder(model)}
                  className="h-8 shrink-0 gap-1.5 px-2.5 text-[12px]"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-[#255E8A]" />
                  Klasör Seç
                </Button>

                <Button
                  type="button"
                  size="sm"
                  variant={model.installed ? "outline" : "default"}
                  disabled={isBusy}
                  onClick={() => void handleDownload([model.id])}
                  className="h-8 shrink-0 gap-1.5 px-3 text-[12px]"
                >
                  {isThisDownloading ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      İndiriliyor
                    </>
                  ) : (
                    <>
                      <Download className="h-3.5 w-3.5" />
                      {model.installed ? "Yeniden İndir" : "İndir"}
                    </>
                  )}
                </Button>
              </div>

              {(isThisDownloading || activeProg) && (
                <div className="mt-3 min-w-0 space-y-1.5 overflow-hidden rounded-lg border border-slate-200/80 bg-white px-3 py-2">
                  <div className="flex min-w-0 items-center justify-between gap-2 text-[11.5px]">
                    <span className="min-w-0 flex-1 truncate text-slate-600">
                      {activeProg?.status || "İndiriliyor…"}
                    </span>
                    <span className="shrink-0 font-medium text-[#1E4F75]">
                      %{activeProg?.percent ?? 0}
                      {activeProg && activeProg.total_mb > 0 && (
                        <span className="ml-1.5 font-normal text-slate-500">
                          ({formatSizeMb(activeProg.downloaded_mb)} /{" "}
                          {formatSizeMb(activeProg.total_mb)})
                        </span>
                      )}
                    </span>
                  </div>
                  <Progress value={activeProg?.percent ?? 0} />
                </div>
              )}

              {modelErr && (
                <div className="mt-2.5 min-w-0 break-words rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-[12px] text-rose-800">
                  {modelErr}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

interface ModelSetupModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  status: ModelsStatusResponse | null;
  onStatusChange: (next: ModelsStatusResponse) => void;
}

export function ModelSetupModal({
  open,
  onOpenChange,
  status,
  onStatusChange,
}: ModelSetupModalProps) {
  const [busy, setBusy] = useState(false);
  const requiredReady = status?.required_ready ?? false;

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (busy) return;
        onOpenChange(nextOpen);
      }}
    >
      <DialogContent className="flex max-h-[90vh] w-[calc(100vw-2rem)] max-w-[660px] flex-col overflow-x-hidden overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Model Kurulumu</DialogTitle>
          <DialogDescription>
            Modeller bulunamadı. Daha önce indirdiyseniz klasör yolunu seçebilir veya
            İndir butonuyla indirebilirsiniz. Görsel arama modelleri isteğe bağlıdır;
            yalnızca BİLGE metin modeliyle de devam edebilirsiniz.
          </DialogDescription>
        </DialogHeader>

        <ModelManagerPanel
          status={status}
          onStatusChange={onStatusChange}
          onBusyChange={setBusy}
        />

        <DialogFooter className="pt-2">
          {!requiredReady && (
            <Button
              type="button"
              variant="outline"
              disabled={busy}
              onClick={() => onOpenChange(false)}
            >
              Daha Sonra
            </Button>
          )}
          <Button
            type="button"
            disabled={!requiredReady || busy}
            onClick={() => onOpenChange(false)}
          >
            {requiredReady ? "Devam Et" : "Devam etmek için BİLGE gerekli"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

import {
  AlertTriangle,
  File,
  FilePlus,
  Folder,
  FolderPlus,
  Image as ImageIcon,
  MessageSquare,
  Plus,
  RefreshCw,
  X,
} from "lucide-react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { isTauriRuntime } from "@/lib/api";
import { cn } from "@/lib/utils";
import type {
  AppView,
  ChatSession,
  ReindexProgress,
  SourceFolderItem,
} from "@/types";

interface SidebarProps {
  activeView: AppView;
  onChangeView: (view: AppView) => void;
  imageCount: number;
  chats: ChatSession[];
  activeChatId: number | null;
  sources: SourceFolderItem[];
  reindex: ReindexProgress;
  sidebarStatus: string;
  onNewChat: () => void;
  onSelectChat: (id: number) => void;
  onDeleteChat: (id: number) => void;
  onAddSource: (path: string) => Promise<void>;
  onRemoveSource: (path: string) => Promise<void>;
  onStartReindex: () => void;
}

const SUPPORTED_EXTENSIONS = [
  "md",
  "txt",
  "pdf",
  "docx",
  "xlsx",
  "csv",
  "html",
  "htm",
  "pptx",
  "py",
  "js",
  "jsx",
  "ts",
  "tsx",
  "c",
  "h",
  "cpp",
  "hpp",
  "cs",
  "png",
  "jpg",
  "jpeg",
  "webp",
];

export function Sidebar({
  activeView,
  onChangeView,
  imageCount,
  chats,
  activeChatId,
  sources,
  reindex,
  sidebarStatus,
  onNewChat,
  onSelectChat,
  onDeleteChat,
  onAddSource,
  onRemoveSource,
  onStartReindex,
}: SidebarProps) {
  const handlePickFolder = async () => {
    if (isTauriRuntime()) {
      const selected = await openDialog({
        directory: true,
        multiple: false,
        title: "İndekslenecek Klasör Seç",
      });
      if (typeof selected === "string" && selected) {
        await onAddSource(selected);
      }
      return;
    }
    const manual = window.prompt("Eklenecek klasör yolunu girin:");
    if (manual?.trim()) {
      await onAddSource(manual.trim());
    }
  };

  const handlePickFile = async () => {
    if (isTauriRuntime()) {
      const selected = await openDialog({
        directory: false,
        multiple: true,
        title: "İndekslenecek Dosya Seç",
        filters: [
          { name: "Desteklenen Dosyalar", extensions: SUPPORTED_EXTENSIONS },
          { name: "Tüm Dosyalar", extensions: ["*"] },
        ],
      });
      if (Array.isArray(selected)) {
        for (const p of selected) {
          if (p) await onAddSource(p);
        }
      } else if (typeof selected === "string" && selected) {
        await onAddSource(selected);
      }
      return;
    }
    const manual = window.prompt("Eklenecek dosya yolunu girin:");
    if (manual?.trim()) {
      await onAddSource(manual.trim());
    }
  };

  const progressPct =
    reindex.total > 0 ? Math.min(100, Math.round((reindex.current / reindex.total) * 100)) : 0;

  return (
    <aside className="flex h-full w-[280px] shrink-0 flex-col border-r border-slate-200 bg-[#F6F8FA] text-slate-800">
      {/* Marka Başlığı */}
      <div className="flex items-center gap-2.5 px-4 pt-4 pb-3">
        <img
          src="/kasif_icon.png"
          alt="Kâşif"
          className="h-8 w-8 rounded-lg shadow-xs"
        />
        <div className="min-w-0">
          <div className="text-[16px] font-semibold leading-tight text-slate-900">
            Kâşif
          </div>
          <div className="text-[11.5px] text-slate-500">
            Yerel belge ve sohbet
          </div>
        </div>
      </div>

      {/* Görünüm Geçişi: Sohbet / Görsel Arama */}
      <div className="px-3 pb-2.5">
        <div className="grid grid-cols-2 gap-1 rounded-lg border border-slate-200 bg-slate-100/80 p-1">
          <button
            type="button"
            onClick={() => onChangeView("chat")}
            className={cn(
              "flex items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-[12.5px] font-medium transition-all cursor-pointer",
              activeView === "chat"
                ? "bg-white text-[#1D4C70] shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            )}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            Sohbet
          </button>
          <button
            type="button"
            onClick={() => onChangeView("images")}
            className={cn(
              "flex items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-[12.5px] font-medium transition-all cursor-pointer",
              activeView === "images"
                ? "bg-white text-[#1D4C70] shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            )}
          >
            <ImageIcon className="h-3.5 w-3.5" />
            Görsel Arama
            {imageCount > 0 && (
              <span className="rounded-full bg-[#E6F0F8] px-1.5 text-[10.5px] font-semibold text-[#1D4C70]">
                {imageCount}
              </span>
            )}
          </button>
        </div>
      </div>

      {/* Yeni Sohbet */}
      <div className="px-3 pb-3">
        <Button
          onClick={onNewChat}
          className="w-full justify-start gap-2 rounded-lg"
        >
          <Plus className="h-4 w-4" />
          Yeni sohbet
        </Button>
      </div>

      {/* Sohbet Geçmişi */}
      <div className="flex min-h-0 flex-1 flex-col px-3">
        <div className="px-1.5 pb-1.5 text-[12px] font-medium text-slate-500">
          Sohbet geçmişi
        </div>
        <div className="min-h-0 flex-1 space-y-0.5 overflow-y-auto pr-0.5">
          {chats.length === 0 ? (
            <div className="px-2 py-3 text-[12px] text-slate-400">
              Henüz kayıtlı sohbet yok.
            </div>
          ) : (
            chats.map((chat) => {
              const active = chat.id === activeChatId;
              return (
                <div
                  key={chat.id}
                  onClick={() => onSelectChat(chat.id)}
                  className={cn(
                    "group flex items-center gap-2 rounded-lg px-2.5 py-2 text-[13px] transition-colors cursor-pointer",
                    active
                      ? "bg-[#E6F0F8] font-medium text-[#16364D]"
                      : "text-slate-700 hover:bg-slate-200/60"
                  )}
                >
                  <MessageSquare
                    className={cn(
                      "h-3.5 w-3.5 shrink-0",
                      active ? "text-[#255E8A]" : "text-slate-400"
                    )}
                  />
                  <span className="min-w-0 flex-1 truncate" title={chat.title}>
                    {chat.title}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteChat(chat.id);
                    }}
                    title="Sohbeti sil"
                    className="rounded p-0.5 text-slate-400 opacity-0 transition-opacity hover:bg-rose-100 hover:text-rose-700 group-hover:opacity-100 cursor-pointer"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      <Separator className="my-2.5 bg-slate-200/90" />

      {/* İndekslenen Kaynaklar */}
      <div className="flex min-h-0 flex-1 flex-col px-3">
        <div className="px-1.5 pb-2 text-[12px] font-medium text-slate-500">
          İndekslenen kaynaklar ({sources.length})
        </div>
        <div className="mb-2 grid grid-cols-2 gap-1.5">
          <Button
            variant="outline"
            size="sm"
            onClick={() => void handlePickFolder()}
            disabled={reindex.active}
            className="justify-center gap-1.5 text-[12px]"
          >
            <FolderPlus className="h-3.5 w-3.5 text-[#255E8A]" />
            Klasör
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => void handlePickFile()}
            disabled={reindex.active}
            className="justify-center gap-1.5 text-[12px]"
          >
            <FilePlus className="h-3.5 w-3.5 text-[#255E8A]" />
            Dosya
          </Button>
        </div>

        <div className="min-h-0 flex-1 space-y-0.5 overflow-y-auto pr-0.5">
          {sources.length === 0 ? (
            <div className="px-2 py-3 text-[12px] text-slate-400">
              İndekslenecek klasör veya dosya ekleyin.
            </div>
          ) : (
            sources.map((src) => (
              <div
                key={src.path}
                className="group flex items-center gap-2 rounded-md px-2 py-1.5 text-[12.5px] text-slate-700 transition-colors hover:bg-slate-200/60"
              >
                {src.kind === "missing" ? (
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                ) : src.kind === "dir" ? (
                  <Folder className="h-3.5 w-3.5 shrink-0 text-[#255E8A]" />
                ) : (
                  <File className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                )}
                <span className="min-w-0 flex-1 truncate" title={src.path}>
                  {src.name}
                </span>
                <button
                  type="button"
                  disabled={reindex.active}
                  onClick={() => void onRemoveSource(src.path)}
                  title={`Kaldır: ${src.path}`}
                  className="rounded p-0.5 text-slate-400 opacity-0 transition-opacity hover:bg-rose-100 hover:text-rose-700 group-hover:opacity-100 disabled:pointer-events-none cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      </div>

      {/* Alt İndeksleme Kontrolü */}
      <div className="border-t border-slate-200 bg-[#F1F5F8] p-3">
        <Button
          variant="outline"
          onClick={onStartReindex}
          disabled={reindex.active}
          className="w-full justify-center gap-2 border-slate-300 bg-white text-slate-800 hover:bg-slate-50"
        >
          <RefreshCw className={cn("h-3.5 w-3.5 text-[#255E8A]", reindex.active && "animate-spin")} />
          {reindex.active ? "İndeksleniyor…" : "Yeniden indeksle"}
        </Button>

        {reindex.active && (
          <div className="mt-2.5 space-y-1">
            <Progress value={progressPct} />
            <div className="truncate text-[11px] text-slate-500">
              {reindex.total > 0
                ? `(${reindex.current}/${reindex.total}) ${reindex.filename}`
                : reindex.status || "Hazırlanıyor…"}
            </div>
          </div>
        )}

        {!reindex.active && (
          <div className="mt-2 truncate text-[11.5px] text-slate-500" title={sidebarStatus}>
            {sidebarStatus}
          </div>
        )}
      </div>
    </aside>
  );
}

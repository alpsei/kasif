import { useEffect, useRef, useState } from "react";
import { ArrowUp, BookOpen, Check, Copy, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { SourceDrawer } from "@/components/SourceDrawer";
import { cn } from "@/lib/utils";
import type { ChatMessageItem, ChatSettings, ProviderInfo } from "@/types";

interface ChatAreaProps {
  messages: ChatMessageItem[];
  fileCount: number;
  chunkCount: number;
  imageCount: number;
  settings: ChatSettings;
  activeProvider: ProviderInfo | undefined;
  isGenerating: boolean;
  statusHint: string;
  onSend: (text: string) => void;
  onStop: () => void;
  onToggleRagForCli: () => void;
}

const STARTER_PROMPTS = [
  "İndekslenmiş belgelerdeki temel konuları kısa maddelerle özetle.",
  "Başvuru şartları, süreler veya kritik kurallar nelerdir?",
  "Belgelerde geçen önemli tarih ve sayısal sınırları listele.",
];

function CopyAnswerButton({ content }: { content: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      // ignore
    }
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11.5px] text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700 cursor-pointer"
    >
      {copied ? (
        <>
          <Check className="h-3 w-3 text-emerald-600" />
          Kopyalandı
        </>
      ) : (
        <>
          <Copy className="h-3 w-3" />
          Kopyala
        </>
      )}
    </button>
  );
}

export function ChatArea({
  messages,
  fileCount,
  chunkCount,
  imageCount,
  settings,
  activeProvider,
  isGenerating,
  statusHint,
  onSend,
  onStop,
  onToggleRagForCli,
}: ChatAreaProps) {
  const [draft, setDraft] = useState("");
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const autoScrollRef = useRef(true);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !autoScrollRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(160, Math.max(44, ta.scrollHeight))}px`;
  }, [draft]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    autoScrollRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 72;
  };

  const submitDraft = () => {
    const cleaned = draft.trim();
    if (!cleaned || isGenerating) return;
    setDraft("");
    autoScrollRef.current = true;
    onSend(cleaned);
  };

  const isApi = activeProvider?.kind === "api";
  const ragEnabled = isApi || settings.rag_for_cli;
  const strictSuffix = settings.strict_rag ? " (Katı)" : "";
  const ragLabel = isApi
    ? `Belge bağlamı aktif${strictSuffix}`
    : settings.rag_for_cli
      ? `Belge bağlamı açık${strictSuffix}`
      : "Belge bağlamı kapalı";

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-white">
      {/* Kaydırılabilir Sohbet Alanı */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="min-h-0 flex-1 overflow-y-auto px-6 py-6"
      >
        <div className="mx-auto w-full max-w-[760px]">
          {messages.length === 0 ? (
            <div className="pt-12 pb-6">
              <h1 className="text-[26px] font-semibold tracking-tight text-slate-900">
                Kâşif
              </h1>
              <p className="mt-2 text-[14.5px] leading-relaxed text-slate-600">
                {fileCount > 0 || imageCount > 0
                  ? `Arşivinizde ${fileCount} dosya, ${chunkCount} metin parçası ve ${imageCount} görsel hazır. Belgeleriniz hakkında doğrudan soru sorabilir veya Görsel Arama sekmesinden yerel görsellerinizi arayabilirsiniz.`
                  : "Henüz indekslenmiş belge veya görsel yok. Sol panelden klasör veya dosya ekleyip Yeniden indeksle düğmesine basın."}
              </p>

              <div className="mt-6 space-y-2.5">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => onSend(prompt)}
                    className="block w-full rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-[13.5px] text-slate-700 transition-colors hover:border-[#255E8A]/60 hover:bg-[#F5F9FC] hover:text-[#17405C] cursor-pointer"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-6 pb-4">
              {messages.map((msg) => {
                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[560px] rounded-2xl rounded-br-sm border border-[#C9DDEC] bg-[#EAF2F9] px-4 py-2.5 text-[14.5px] leading-relaxed text-slate-900 whitespace-pre-wrap">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={msg.id} className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span className="text-[12.5px] font-semibold text-[#255E8A]">
                          Kâşif
                        </span>
                        {msg.streaming && msg.status_hint && (
                          <span className="text-[11.5px] text-slate-400">
                            {msg.status_hint}
                          </span>
                        )}
                      </div>
                      {!msg.streaming && msg.content.trim() && (
                        <CopyAnswerButton content={msg.content} />
                      )}
                    </div>

                    {msg.content ? (
                      <MarkdownMessage content={msg.content} />
                    ) : msg.streaming ? (
                      <p className="text-[13.5px] italic text-slate-400">
                        {msg.status_hint || "Düşünüyor…"}
                      </p>
                    ) : null}

                    {msg.error && (
                      <div className="mt-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-[13px] text-rose-800">
                        {msg.error}
                      </div>
                    )}

                    <SourceDrawer sources={msg.sources} />

                    {!msg.streaming && msg.usage_display && (
                      <div className="pt-0.5 text-[11.5px] text-slate-400 select-text">
                        {msg.usage_display}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Alt Mesaj Yazma Kutusu */}
      <div className="shrink-0 px-6 pt-2 pb-5">
        <div className="mx-auto w-full max-w-[760px] rounded-xl border border-slate-300/90 bg-white px-3.5 pt-2.5 pb-2.5 shadow-xs transition-colors focus-within:border-[#255E8A] focus-within:ring-2 focus-within:ring-[#255E8A]/15">
          <textarea
            ref={textareaRef}
            rows={1}
            value={draft}
            disabled={isGenerating}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submitDraft();
              }
            }}
            placeholder="Belgeleriniz hakkında bir soru sorun…"
            className="w-full resize-none bg-transparent text-[14.5px] leading-relaxed text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:text-slate-400"
          />

          <div className="mt-2 flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-2.5">
              <button
                type="button"
                disabled={isApi || isGenerating}
                onClick={onToggleRagForCli}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11.5px] font-medium transition-colors",
                  ragEnabled
                    ? "border-[#C7DCEB] bg-[#EBF3F9] text-[#1E4F75]"
                    : "border-slate-200 bg-slate-100 text-slate-500",
                  !isApi && !isGenerating && "cursor-pointer hover:brightness-97"
                )}
              >
                <BookOpen className="h-3 w-3" />
                {ragLabel}
              </button>

              {statusHint && (
                <span className="truncate text-[12px] text-slate-400">
                  {statusHint}
                </span>
              )}
            </div>

            {isGenerating ? (
              <Button
                type="button"
                variant="destructive"
                size="sm"
                onClick={onStop}
                className="h-8.5 gap-1.5 px-3.5"
              >
                <Square className="h-3 w-3 fill-current" />
                Durdur
              </Button>
            ) : (
              <Button
                type="button"
                size="sm"
                disabled={!draft.trim()}
                onClick={submitDraft}
                className="h-8.5 gap-1.5 px-3.5"
              >
                <ArrowUp className="h-3.5 w-3.5" />
                Gönder
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

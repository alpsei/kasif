import { useState } from "react";
import { ChevronDown, ChevronRight, FileText } from "lucide-react";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Badge } from "@/components/ui/badge";
import { openLocalFile } from "@/lib/api";
import type { SourceReference } from "@/types";

function trimPreview(text: string, maxChars = 280): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxChars) return clean;
  return clean.slice(0, maxChars - 1).trimEnd() + "…";
}

export function SourceDrawer({ sources }: { sources: SourceReference[] }) {
  const [open, setOpen] = useState(false);

  if (!sources || sources.length === 0) return null;

  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className="mt-2.5 overflow-hidden rounded-lg border border-slate-200 bg-[#FAFBFD]"
    >
      <CollapsibleTrigger asChild>
        <button
          type="button"
          className="flex w-full items-center gap-2 px-3 py-2 text-left text-[12.5px] font-medium text-[#255E8A] transition-colors hover:bg-[#F0F5FA] cursor-pointer"
        >
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0" />
          )}
          <span>Kaynaklar ({sources.length} parça)</span>
        </button>
      </CollapsibleTrigger>

      <CollapsibleContent>
        <div className="divide-y divide-slate-200/80 border-t border-slate-200/80 bg-white">
          {sources.map((src, idx) => {
            const pct = Math.max(0, Math.min(100, Math.round(src.score * 100)));
            return (
              <div key={`${src.path}-${src.start_line}-${idx}`} className="px-3.5 py-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void openLocalFile(src.path).catch(() => {})}
                    title={`Dosyayı aç: ${src.path}`}
                    className="inline-flex items-center gap-1.5 text-[12.5px] font-semibold text-slate-800 transition-colors hover:text-[#255E8A] hover:underline cursor-pointer"
                  >
                    <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                    <span className="max-w-[340px] truncate">{src.filename}</span>
                  </button>
                  <Badge variant="secondary">{src.location_label}</Badge>
                  <Badge variant="default">%{pct}</Badge>
                </div>
                <p className="mt-1.5 text-[12px] leading-relaxed text-slate-600">
                  {trimPreview(src.snippet)}
                </p>
              </div>
            );
          })}
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}

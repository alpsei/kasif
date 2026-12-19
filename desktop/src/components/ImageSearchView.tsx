import { useEffect, useState } from "react";
import {
  ExternalLink,
  FileText,
  Image as ImageIcon,
  ImageOff,
  Loader2,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  buildImageThumbnailUrl,
  getBackendUrl,
  openLocalFile,
  searchImages,
} from "@/lib/api";
import { cn } from "@/lib/utils";
import type { ImageMatchSource, ImageSearchResultItem } from "@/types";

interface ImageSearchViewProps {
  imageCount: number;
}

const STARTER_QUERIES = [
  "sütun grafiği veya tablo",
  "mimari diyagram ve şema",
  "doğa manzarası",
  "ekran görüntüsü ve arayüz",
];

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function matchSourceBadge(source?: ImageMatchSource): {
  label: string;
  className: string;
} {
  if (source === "hibrit") {
    return {
      label: "Hibrit",
      className: "border-[#BDD7EA] bg-[#EBF3F9] text-[#1E4F75]",
    };
  }
  if (source === "metin") {
    return {
      label: "Metin",
      className: "border-emerald-200 bg-emerald-50 text-emerald-700",
    };
  }
  return {
    label: "Görsel",
    className: "border-slate-200 bg-slate-50 text-slate-600",
  };
}

function extractBasename(filePath: string): string {
  const parts = filePath.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || filePath;
}

function ImageResultCard({
  item,
  baseUrl,
  onOpen,
}: {
  item: ImageSearchResultItem;
  baseUrl: string;
  onOpen: (path: string) => void;
}) {
  const [imgError, setImgError] = useState(false);
  const thumbUrl = baseUrl ? buildImageThumbnailUrl(baseUrl, item.path, 480) : "";
  const pctLabel = `%${item.similarity_pct.toFixed(1).replace(".", ",")}`;
  const badge = matchSourceBadge(item.match_source);
  const isFromPdf = Boolean(item.source_pdf);
  const targetOpenPath = item.source_pdf || item.path;
  const displayTitle = isFromPdf
    ? `${extractBasename(item.source_pdf!)}${
        item.page_number ? ` (Sayfa ${item.page_number})` : ""
      }`
    : item.filename;

  return (
    <button
      type="button"
      onClick={() => onOpen(targetOpenPath)}
      title={
        isFromPdf
          ? `Kaynak PDF'i aç: ${targetOpenPath}`
          : `Varsayılan uygulamada aç: ${targetOpenPath}`
      }
      className="group flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white text-left shadow-2xs transition-all hover:border-[#255E8A]/60 hover:shadow-md focus:outline-none focus:ring-2 focus:ring-[#255E8A]/25 cursor-pointer"
    >
      <div className="relative aspect-[4/3] w-full overflow-hidden bg-slate-100">
        {!imgError && thumbUrl ? (
          <img
            src={thumbUrl}
            alt={item.filename}
            loading="lazy"
            onError={() => setImgError(true)}
            className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
          />
        ) : (
          <div className="flex h-full w-full flex-col items-center justify-center gap-1 text-slate-400">
            <ImageOff className="h-6 w-6" />
            <span className="text-[11px]">Önizleme yok</span>
          </div>
        )}

        {/* Benzerlik yüzdesi rozeti */}
        <div className="absolute top-2 right-2 rounded-full bg-slate-900/75 px-2.5 py-0.5 text-[11.5px] font-semibold text-white backdrop-blur-xs">
          {pctLabel}
        </div>

        {/* Hover açma göstergesi */}
        <div className="absolute bottom-2 right-2 flex h-7 w-7 items-center justify-center rounded-full bg-white/90 text-[#255E8A] opacity-0 shadow-xs transition-opacity group-hover:opacity-100">
          <ExternalLink className="h-3.5 w-3.5" />
        </div>
      </div>

      <div className="flex flex-1 flex-col justify-between gap-1.5 px-3 py-2.5">
        <div className="space-y-1">
          <div
            className="flex items-center gap-1.5 text-[13px] font-medium text-slate-800 group-hover:text-[#1D4C70]"
            title={targetOpenPath}
          >
            {isFromPdf && (
              <FileText className="h-3.5 w-3.5 shrink-0 text-[#255E8A]" />
            )}
            <span className="min-w-0 truncate">{displayTitle}</span>
          </div>
          {item.ocr_snippet && (
            <div
              className="truncate text-[11px] text-slate-500"
              title={item.ocr_snippet}
            >
              {item.ocr_snippet}
            </div>
          )}
        </div>
        <div className="flex items-center justify-between gap-2 text-[11.5px] text-slate-500">
          <span className="truncate">
            {item.width} × {item.height} · {formatFileSize(item.size)}
          </span>
          <span
            className={cn(
              "shrink-0 rounded-full border px-2 py-0.2 text-[10.5px] font-medium",
              badge.className
            )}
          >
            {badge.label}
          </span>
        </div>
      </div>
    </button>
  );
}

export function ImageSearchView({ imageCount }: ImageSearchViewProps) {
  const [baseUrl, setBaseUrl] = useState("");
  const [query, setQuery] = useState("");
  const [lastQuery, setLastQuery] = useState("");
  const [limit, setLimit] = useState("12");
  const [results, setResults] = useState<ImageSearchResultItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [openNotice, setOpenNotice] = useState("");

  useEffect(() => {
    void getBackendUrl().then(setBaseUrl);
  }, []);

  const runSearch = async (rawQuery: string, kOverride?: number) => {
    const cleaned = rawQuery.trim();
    if (!cleaned) return;
    setLoading(true);
    setError("");
    setOpenNotice("");
    setLastQuery(cleaned);
    try {
      const kVal = kOverride ?? Number(limit);
      const data = await searchImages(cleaned, kVal);
      setResults(data.results);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Görsel arama sırasında hata oluştu."
      );
      setResults([]);
    } finally {
      setLoading(false);
    }
  };

  const handleOpenImage = async (path: string) => {
    setOpenNotice("");
    try {
      await openLocalFile(path);
    } catch (err) {
      setOpenNotice(
        err instanceof Error ? err.message : "Dosya açılamadı."
      );
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-white">
      {/* Üst Arama Şeridi */}
      <div className="shrink-0 border-b border-slate-200 bg-[#FAFBFD] px-6 py-4">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runSearch(query);
          }}
          className="mx-auto flex w-full max-w-[1040px] flex-wrap items-center gap-2.5"
        >
          <div className="relative min-w-[240px] flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Türkçe görsel arayın… (ör. sütun grafiği, kedi, mimari şema)"
              disabled={loading}
              className="h-10 bg-white pr-8 pl-9 text-[14px]"
            />
            {query && !loading && (
              <button
                type="button"
                onClick={() => setQuery("")}
                title="Temizle"
                className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600 cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <Select value={limit} onValueChange={setLimit} disabled={loading}>
            <SelectTrigger className="h-10 w-[112px] bg-white text-[13px]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="12">12 sonuç</SelectItem>
              <SelectItem value="24">24 sonuç</SelectItem>
              <SelectItem value="48">48 sonuç</SelectItem>
            </SelectContent>
          </Select>

          <Button
            type="submit"
            disabled={loading || !query.trim() || imageCount === 0}
            className="h-10 gap-2 px-5"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Aranıyor…
              </>
            ) : (
              <>
                <Search className="h-4 w-4" />
                Ara
              </>
            )}
          </Button>
        </form>
      </div>

      {/* Sonuç / İçerik Alanı */}
      <div className="min-h-0 flex-1 overflow-y-auto px-6 py-6">
        <div className="mx-auto w-full max-w-[1040px]">
          {error && (
            <div className="mb-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-[13px] text-rose-800">
              {error}
            </div>
          )}

          {openNotice && (
            <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-[12.5px] text-amber-800">
              {openNotice}
            </div>
          )}

          {imageCount === 0 ? (
            <div className="mx-auto max-w-lg pt-14 text-center">
              <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-[#EBF3F9] text-[#255E8A]">
                <ImageIcon className="h-6 w-6" />
              </div>
              <h2 className="text-[18px] font-semibold text-slate-900">
                Henüz indekslenmiş görsel yok
              </h2>
              <p className="mt-2 text-[13.5px] leading-relaxed text-slate-600">
                Sol panelden <span className="font-medium text-slate-800">.png, .jpg, .jpeg</span> veya{" "}
                <span className="font-medium text-slate-800">.webp</span> görselleri içeren bir klasör
                ekleyip <span className="font-medium text-slate-800">Yeniden indeksle</span> düğmesine
                basın. Görseller yerel olarak <span className="font-medium">Gözcü-Bilge v2</span> ile
                indekslenir.
              </p>
            </div>
          ) : loading ? (
            <div className="flex flex-col items-center justify-center gap-3 pt-20 text-slate-500">
              <Loader2 className="h-6 w-6 animate-spin text-[#255E8A]" />
              <div className="text-[13.5px]">
                Türkçe sorgu vektörleniyor ve {imageCount} görsel arasında aranıyor…
              </div>
            </div>
          ) : !lastQuery ? (
            <div className="mx-auto max-w-xl pt-10">
              <div className="flex items-center gap-2 text-[12.5px] font-medium text-[#255E8A]">
                <Sparkles className="h-4 w-4" />
                Gözcü-Bilge v2 · 768-boyutlu Türkçe Görsel Arama
              </div>
              <h2 className="mt-2 text-[22px] font-semibold tracking-tight text-slate-900">
                Yerel görsellerinizi Türkçe tarif ederek bulun
              </h2>
              <p className="mt-1.5 text-[14px] leading-relaxed text-slate-600">
                Arşivinizde <span className="font-medium text-slate-800">{imageCount} görsel</span>{" "}
                aramaya hazır. Sonuçlara tıklayarak dosyayı varsayılan uygulamanızda doğrudan
                açabilirsiniz.
              </p>

              <div className="mt-6 flex flex-wrap gap-2">
                {STARTER_QUERIES.map((sample) => (
                  <button
                    key={sample}
                    type="button"
                    onClick={() => {
                      setQuery(sample);
                      void runSearch(sample);
                    }}
                    className="rounded-full border border-slate-200 bg-white px-3.5 py-1.5 text-[13px] text-slate-700 transition-colors hover:border-[#255E8A]/60 hover:bg-[#F5F9FC] hover:text-[#17405C] cursor-pointer"
                  >
                    {sample}
                  </button>
                ))}
              </div>
            </div>
          ) : results.length === 0 ? (
            <div className="pt-16 text-center text-[14px] text-slate-500">
              “{lastQuery}” için eşleşen görsel bulunamadı.
            </div>
          ) : (
            <div>
              <div className="mb-4 flex items-center justify-between gap-2 text-[13px] text-slate-500">
                <span>
                  <span className="font-medium text-slate-800">“{lastQuery}”</span> için{" "}
                  {results.length} görsel gösteriliyor (toplam {imageCount} indeksli)
                </span>
                <span className="text-[12px] text-slate-400">
                  Açmak için bir görsele tıklayın
                </span>
              </div>

              <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-4">
                {results.map((item) => (
                  <ImageResultCard
                    key={item.path}
                    item={item}
                    baseUrl={baseUrl}
                    onOpen={(p) => void handleOpenImage(p)}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

import { Image as ImageIcon, Settings } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import type { AppView, ChatSettings, ProviderInfo } from "@/types";

interface TopBarProps {
  activeView: AppView;
  providers: ProviderInfo[];
  settings: ChatSettings;
  fileCount: number;
  chunkCount: number;
  imageCount: number;
  disabled: boolean;
  onSelectProvider: (providerId: string) => void;
  onChangeModel: (model: string) => void;
  onToggleCompare: (checked: boolean) => void;
  onOpenSettings: () => void;
}

export function TopBar({
  activeView,
  providers,
  settings,
  fileCount,
  chunkCount,
  imageCount,
  disabled,
  onSelectProvider,
  onChangeModel,
  onToggleCompare,
  onOpenSettings,
}: TopBarProps) {
  const activeProvider = providers.find((p) => p.id === settings.active_provider);
  const currentModel =
    settings.active_provider === "openai_compat"
      ? settings.openai_model
      : settings.cli_models[settings.active_provider] ||
        activeProvider?.default_model ||
        "Varsayılan";

  const hasPresetModels =
    activeProvider &&
    activeProvider.kind === "cli" &&
    activeProvider.models.length > 1;

  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white px-5">
      {activeView === "images" ? (
        <div className="flex min-w-0 items-center gap-2">
          <ImageIcon className="h-4 w-4 text-[#255E8A]" />
          <span className="text-[14px] font-semibold text-slate-900">
            Görsel Arama
          </span>
          <span className="hidden rounded-full border border-[#C7DCEB] bg-[#EBF3F9] px-2.5 py-0.5 text-[11.5px] font-medium text-[#1E4F75] sm:inline">
            Gözcü-Bilge v2
          </span>
        </div>
      ) : (
        <div className="flex min-w-0 items-center gap-2.5">
          {/* Sağlayıcı Seçici */}
          <Select
            value={settings.active_provider}
            onValueChange={onSelectProvider}
            disabled={disabled}
          >
            <SelectTrigger className="w-[180px]">
              <SelectValue placeholder="Sağlayıcı seç" />
            </SelectTrigger>
            <SelectContent>
              {providers.map((p) => (
                <SelectItem
                  key={p.id}
                  value={p.id}
                  disabled={!p.available}
                  title={p.unavailable_reason || p.executable || p.label}
                >
                  {p.available ? p.label : `${p.label} (Kurulu değil)`}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>

          {/* Model Seçici / Girdi */}
          {hasPresetModels ? (
            <Select
              value={currentModel}
              onValueChange={onChangeModel}
              disabled={disabled}
            >
              <SelectTrigger className="w-[140px]">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {activeProvider.models.map((m) => (
                  <SelectItem key={m} value={m}>
                    {m}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <Input
              value={currentModel}
              disabled={disabled}
              onChange={(e) => onChangeModel(e.target.value)}
              placeholder="Model adı"
              className="h-8.5 w-[155px] text-[12.5px]"
            />
          )}

          {/* Token Karşılaştırma Anahtarı */}
          <label className="ml-1 flex select-none items-center gap-2 rounded-md px-2 py-1 text-[12px] font-medium text-slate-600 transition-colors hover:bg-slate-50 cursor-pointer">
            <Switch
              checked={settings.compare_bilge_tokens}
              onCheckedChange={onToggleCompare}
              disabled={disabled}
            />
            <span className="hidden lg:inline">Token Karşılaştırma (w/wo Bilge)</span>
            <span className="lg:hidden">w/wo Bilge</span>
          </label>
        </div>
      )}

      <div className="flex shrink-0 items-center gap-2.5">
        <div className="rounded-full border border-slate-200 bg-[#F6F8FA] px-3 py-1 text-[12px] text-slate-600">
          {fileCount} dosya, {chunkCount} parça, {imageCount} görsel
        </div>

        <Button
          variant="outline"
          size="sm"
          onClick={onOpenSettings}
          disabled={disabled}
          className="h-8.5 gap-1.5 px-3"
        >
          <Settings className="h-3.5 w-3.5 text-slate-500" />
          Ayarlar
        </Button>
      </div>
    </header>
  );
}

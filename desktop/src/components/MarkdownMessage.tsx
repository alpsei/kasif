import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Check, Copy } from "lucide-react";
import { openLocalFile } from "@/lib/api";

function safeUrlTransform(url: string): string {
  const trimmed = url.trim();
  const lower = trimmed.toLowerCase();
  if (
    lower.startsWith("http://") ||
    lower.startsWith("https://") ||
    lower.startsWith("mailto:") ||
    lower.startsWith("file://")
  ) {
    return trimmed;
  }
  if (!lower.includes(":")) {
    return trimmed;
  }
  return "";
}

function CodeBlock({
  language,
  code,
}: {
  language: string;
  code: string;
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="my-3 overflow-hidden rounded-lg border border-slate-200 bg-[#F6F8FA]">
      <div className="flex items-center justify-between border-b border-slate-200/80 bg-slate-100/70 px-3 py-1.5 text-[11.5px] text-slate-500">
        <span className="font-mono">{language || "kod"}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-slate-600 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer"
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
      </div>
      <pre className="overflow-x-auto p-3 text-[12.5px] leading-relaxed text-slate-800">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function MarkdownMessage({ content }: { content: string }) {
  return (
    <div className="kasif-prose break-words">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        urlTransform={safeUrlTransform}
        components={{
          a: ({ href, children, ...props }) => {
            const targetHref = href ?? "";
            const isLocal = targetHref.toLowerCase().startsWith("file://");
            return (
              <a
                {...props}
                href={targetHref}
                onClick={(e) => {
                  if (isLocal) {
                    e.preventDefault();
                    void openLocalFile(targetHref).catch(() => {});
                  }
                }}
                target={isLocal ? undefined : "_blank"}
                rel={isLocal ? undefined : "noreferrer"}
                className="font-medium text-[#255E8A] underline decoration-[#255E8A]/40 underline-offset-2 transition-colors hover:text-[#174363] hover:decoration-[#174363] cursor-pointer"
                title={isLocal ? `Dosyayı aç: ${targetHref}` : targetHref}
              >
                {children}
              </a>
            );
          },
          pre: ({ children }) => <>{children}</>,
          code: ({ className, children, ...props }) => {
            const match = /language-([\w-]+)/.exec(className || "");
            const raw = String(children).replace(/\n$/, "");
            const isBlock = Boolean(match) || raw.includes("\n");
            if (isBlock) {
              return <CodeBlock language={match?.[1] ?? ""} code={raw} />;
            }
            return (
              <code
                {...props}
                className="rounded bg-[#EEF3F7] px-1.5 py-0.5 text-[12.5px] text-[#17405C]"
              >
                {children}
              </code>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

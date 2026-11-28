import { useEffect, useState } from "react";
import { Check, Copy, Terminal, X } from "lucide-react";
import { buildCurl, type ApiTrace } from "../lib/api";
import { copyToClipboard } from "../lib/utils";

interface ApiInspectorProps {
  trace: ApiTrace | null;
  apiKey: string;
  onClose: () => void;
}

export function ApiInspector({ trace, apiKey, onClose }: ApiInspectorProps) {
  const [copied, setCopied] = useState<"curl" | "req" | "res" | null>(null);
  const [tab, setTab] = useState<"curl" | "request" | "response">("curl");

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const copyText = (kind: "curl" | "req" | "res", text: string) => {
    void copyToClipboard(text).then((ok) => {
      if (!ok) return;
      setCopied(kind);
      window.setTimeout(() => setCopied(null), 1600);
    });
  };

  const curlText = trace ? buildCurl(trace, apiKey) : "";
  const reqText = trace?.body !== undefined ? JSON.stringify(trace.body, null, 2) : "// GET request (no body)";
  const resText = trace ? JSON.stringify(trace.response, null, 2) : "";

  return (
    <aside className="flex h-full flex-col border-l border-white/[0.08] bg-[#0b0b0f]/90 backdrop-blur-xl">
      <div className="flex items-center justify-between border-b border-white/[0.08] px-4 py-3">
        <div className="flex items-center gap-2">
          <Terminal className="h-4 w-4 text-white/70" />
          <span className="text-sm font-medium text-white/90">API Inspector</span>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-md p-1 text-white/50 transition hover:bg-white/[0.08] hover:text-white"
          aria-label="Close API inspector"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {!trace ? (
        <div className="flex flex-1 items-center justify-center p-6 text-center text-sm text-white/45">
          Run any query to inspect the live HTTP request, Server-Timing, and JSON response.
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col">
          {/* Endpoint summary */}
          <div className="space-y-2 border-b border-white/[0.08] px-4 py-3">
            <div className="flex items-center gap-2">
              <span
                className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                  trace.method === "POST"
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-sky-500/15 text-sky-300"
                }`}
              >
                {trace.method}
              </span>
              <code className="min-w-0 flex-1 truncate font-mono text-xs text-white/85" title={trace.path}>
                {trace.path}
              </code>
            </div>
            <div className="flex items-center gap-3 font-mono text-[11px] text-white/50 tabular-nums">
              <span
                className={
                  trace.status >= 200 && trace.status < 300
                    ? "text-emerald-300/90"
                    : "text-rose-400"
                }
              >
                {trace.status}
              </span>
              {trace.serverTimingMs !== null && (
                <span>server: {trace.serverTimingMs.toFixed(2)} ms</span>
              )}
              <span>round-trip: {trace.clientMs.toFixed(1)} ms</span>
            </div>
          </div>

          {/* Sub-tabs */}
          <div className="flex items-center justify-between border-b border-white/[0.08] px-3 py-2">
            <div className="flex gap-1" role="tablist" aria-label="API Inspector format">
              {(["curl", "request", "response"] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  role="tab"
                  aria-selected={tab === t}
                  onClick={() => setTab(t)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25 ${
                    tab === t
                      ? "bg-white/[0.12] text-white"
                      : "text-white/55 hover:bg-white/[0.06] hover:text-white/85"
                  }`}
                >
                  {t === "curl" ? "cURL" : t}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => {
                if (tab === "curl") copyText("curl", curlText);
                else if (tab === "request") copyText("req", reqText);
                else copyText("res", resText);
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.1] bg-white/[0.05] px-2.5 py-1 text-xs font-medium text-white/85 transition hover:bg-white/[0.1]"
            >
              {(tab === "curl" && copied === "curl") ||
              (tab === "request" && copied === "req") ||
              (tab === "response" && copied === "res") ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Copy
                </>
              )}
            </button>
          </div>

          {/* Code pane */}
          <pre className="min-h-0 flex-1 overflow-auto p-4 font-mono text-[11.5px] leading-relaxed text-white/80">
            <code>{tab === "curl" ? curlText : tab === "request" ? reqText : resText}</code>
          </pre>
        </div>
      )}
    </aside>
  );
}

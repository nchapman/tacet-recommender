const DEFAULT_MESH = [
  "radial-gradient(64% 58% at 15% 12%, rgb(42, 98, 128) 0%, transparent 72%)",
  "radial-gradient(58% 52% at 86% 14%, rgb(36, 112, 92) 0%, transparent 70%)",
  "radial-gradient(54% 58% at 20% 72%, rgb(52, 68, 116) 0%, transparent 72%)",
  "radial-gradient(60% 56% at 84% 78%, rgb(26, 36, 56) 0%, transparent 76%)",
].join(", ");

const NOISE_DATA_URI =
  "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='1'/%3E%3C/svg%3E\")";

export function UltraBlurBackdrop() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden bg-[#09090b]"
    >
      <div
        className="absolute -inset-16 opacity-60 blur-3xl"
        style={{ backgroundImage: DEFAULT_MESH }}
      />
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top,transparent_0%,rgba(9,9,11,0.42)_68%,rgba(9,9,11,0.84)_100%)]" />
      <div
        className="absolute inset-0 opacity-[0.032] mix-blend-overlay"
        style={{ backgroundImage: NOISE_DATA_URI }}
      />
    </div>
  );
}

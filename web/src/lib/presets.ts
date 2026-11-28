import type { SeedKind, ViewMode } from "./api";

export interface DemoPreset {
  id: string;
  label: string;
  caption: string;
  mode: ViewMode;
  seeds: Array<{ kind: SeedKind; value: string; weight: number }>;
  diversity?: number;
  novelty?: number;
  releaseYearMin?: number;
  releaseYearMax?: number;
  excludeSeedArtists?: boolean;
}

export const DEMO_PRESETS: DemoPreset[] = [
  {
    id: "tokyo-jazz",
    label: "Rainy Tokyo Jazz Cafe",
    caption: "Pure natural-language mood",
    mode: "recordings",
    seeds: [{ kind: "mood", value: "rainy day tokyo jazz cafe", weight: 1.0 }],
    diversity: 0.25,
  },
  {
    id: "khruangbin-dinner",
    label: "Khruangbin × Dinner Groove − Metal",
    caption: "Artist + vibe + negative steering",
    mode: "recordings",
    seeds: [
      { kind: "artist", value: "Khruangbin", weight: 1.0 },
      { kind: "mood", value: "warm cooking dinner groove", weight: 1.0 },
      { kind: "genre", value: "metal", weight: -0.8 },
    ],
    diversity: 0.3,
  },
  {
    id: "fishmans-dreamy",
    label: "Fishmans & Late-Night Dub",
    caption: "Japanese indie + mood",
    mode: "recordings",
    seeds: [
      { kind: "artist", value: "Fishmans", weight: 1.0 },
      { kind: "mood", value: "dreamy late night dub", weight: 0.8 },
    ],
    diversity: 0.35,
  },
  {
    id: "90s-shoegaze-lps",
    label: "90s Shoegaze Albums",
    caption: "Release groups + year range",
    mode: "release_groups",
    seeds: [
      { kind: "genre", value: "shoegaze", weight: 1.0 },
      { kind: "artist", value: "Slowdive", weight: 0.8 },
    ],
    releaseYearMin: 1990,
    releaseYearMax: 1999,
    diversity: 0.35,
  },
  {
    id: "ichiko-artists",
    label: "Artists like Ichiko Aoba",
    caption: "Artist discovery",
    mode: "artists",
    seeds: [{ kind: "artist", value: "Ichiko Aoba", weight: 1.0 }],
    diversity: 0.35,
  },
  {
    id: "radiohead-minus-elec",
    label: "Radiohead − Electronic",
    caption: "Negative genre steering",
    mode: "release_groups",
    seeds: [
      { kind: "artist", value: "Radiohead", weight: 1.0 },
      { kind: "genre", value: "electronic", weight: -1.2 },
    ],
    diversity: 0.35,
  },
];

/** Deterministic subtle cover art gradient for release groups (purely local, no external calls). */
export function coverGradient(seed: string): string {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const h1 = Math.abs(h) % 360;
  const h2 = (h1 + 38 + (Math.abs(h >> 8) % 60)) % 360;
  const h3 = (h1 + 190) % 360;
  return [
    `radial-gradient(85% 85% at 20% 18%, hsla(${h1}, 54%, 34%, 0.72) 0%, transparent 72%)`,
    `radial-gradient(80% 80% at 85% 82%, hsla(${h2}, 48%, 26%, 0.78) 0%, transparent 74%)`,
    `radial-gradient(60% 60% at 75% 20%, hsla(${h3}, 40%, 24%, 0.45) 0%, transparent 70%)`,
    `linear-gradient(145deg, #16161c 0%, #0d0d11 100%)`,
  ].join(", ");
}

export function formatCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${Math.round(n / 1_000)}k`;
  return String(n);
}

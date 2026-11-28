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

/** Deterministic 4-corner UltraBlur color wash for release groups (purely local, no external calls). */
export function coverGradient(seed: string): string {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const h1 = Math.abs(h) % 360;
  const h2 = (h1 + 42 + (Math.abs(h >> 8) % 55)) % 360;
  const h3 = (h1 + 175 + (Math.abs(h >> 16) % 40)) % 360;
  const h4 = (h1 + 260) % 360;
  return [
    `radial-gradient(ellipse 80% 75% at 15% 18%, hsla(${h1}, 62%, 42%, 0.9) 0%, transparent 72%)`,
    `radial-gradient(ellipse 75% 75% at 88% 22%, hsla(${h2}, 55%, 32%, 0.85) 0%, transparent 70%)`,
    `radial-gradient(ellipse 85% 70% at 78% 88%, hsla(${h3}, 56%, 28%, 0.88) 0%, transparent 72%)`,
    `radial-gradient(ellipse 70% 65% at 16% 85%, hsla(${h4}, 42%, 14%, 0.9) 0%, transparent 75%)`,
    `linear-gradient(155deg, #14141b 0%, #0a0a0e 100%)`,
  ].join(", ");
}

export function formatCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${Math.round(n / 1_000)}k`;
  return String(n);
}

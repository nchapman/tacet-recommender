import { useState } from "react";
import { Check, Copy, Disc3, Minus, Plus, Sparkles, UserRound } from "lucide-react";
import type {
  ArtistItem,
  RecordingItem,
  ReleaseGroupItem,
  ResolveResultItem,
  SeedKind,
} from "../lib/api";
import { coverGradient, formatCount } from "../lib/presets";
import { copyToClipboard } from "../lib/utils";

function CopyPill({ label, value }: { label: string; value: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        void copyToClipboard(value).then((ok) => {
          if (!ok) return;
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1200);
        });
      }}
      title={`Copy ${label}: ${value}`}
      className="inline-flex items-center gap-1 rounded border border-white/[0.08] bg-white/[0.04] px-1.5 py-0.5 font-mono text-[10.5px] text-white/60 transition hover:border-white/20 hover:bg-white/[0.09] hover:text-white/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
    >
      <span className="text-white/40">{label}</span>
      <span className="max-w-[96px] truncate">{value}</span>
      {copied ? (
        <Check className="h-2.5 w-2.5 text-emerald-400" />
      ) : (
        <Copy className="h-2.5 w-2.5 opacity-60" />
      )}
    </button>
  );
}

interface ActionHandlers {
  onAddSeed: (kind: SeedKind, value: string, weight: number, label?: string) => void;
  onFindSimilar: (
    kind: "recording" | "release_group" | "artist",
    value: string,
    label?: string,
  ) => void;
}

export function RecordingsList({
  items,
  loading,
  onAddSeed,
  onFindSimilar,
}: { items: RecordingItem[]; loading?: boolean } & ActionHandlers) {
  if (loading && items.length === 0) {
    return (
      <div className="space-y-2">
        {Array.from({ length: 5 }).map((_, i) => (
          <div
            key={i}
            className="h-[74px] animate-pulse rounded-xl border border-white/[0.06] bg-white/[0.025]"
          />
        ))}
      </div>
    );
  }

  if (items.length === 0) {
    return (
      <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-10 text-center text-sm text-white/50">
        No matching recordings found. Try relaxing filters or adding a broader seed.
      </div>
    );
  }

  const maxScore = Math.max(...items.map((r) => r.score), 0.001);

  return (
    <div
      className={`divide-y divide-white/[0.06] overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.03] backdrop-blur-md transition-opacity ${
        loading ? "opacity-55" : "opacity-100"
      }`}
    >
      {items.map((rec, i) => {
        const artistLabel = rec.artists.map((a) => a.name).join(", ") || "Unknown Artist";
        const chipLabel = `${rec.title} · ${artistLabel}`;
        const pct = Math.max(16, Math.min(100, Math.round((rec.score / maxScore) * 100)));
        return (
          <div
            key={rec.recording_mbid}
            className="group flex flex-col gap-2.5 px-4 py-3 transition hover:bg-white/[0.04] sm:flex-row sm:items-center sm:justify-between"
          >
            <div className="flex min-w-0 items-start gap-3">
              <span className="w-5 shrink-0 pt-0.5 text-right font-mono text-xs text-white/35 tabular-nums">
                {i + 1}
              </span>
              <div className="min-w-0 flex-1">
                <div className="truncate text-[14.5px] font-medium text-white/95">{rec.title}</div>
                <div className="mt-0.5 truncate text-xs text-white/55">
                  {artistLabel}
                  {rec.release_group_title ? (
                    <span className="text-white/40"> · {rec.release_group_title}</span>
                  ) : null}
                </div>
                <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                  <CopyPill label="MBID" value={rec.recording_mbid} />
                  {rec.isrc && <CopyPill label="ISRC" value={rec.isrc} />}
                  {rec.genres.slice(0, 3).map((g) => (
                    <button
                      key={g}
                      type="button"
                      onClick={() => onAddSeed("genre", g, 1.0, g)}
                      className="rounded-full bg-white/[0.06] px-2 py-0.5 text-[11px] text-white/65 transition hover:bg-white/[0.14] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                      title={`Add genre "${g}" as seed`}
                    >
                      {g}
                    </button>
                  ))}
                  {rec.audio_features && (
                    <span className="ml-1 hidden font-mono text-[10.5px] text-white/40 tabular-nums md:inline">
                      {rec.audio_features.tempo ? `${Math.round(rec.audio_features.tempo)} bpm` : ""}
                      {rec.audio_features.energy !== undefined
                        ? ` · E ${Math.round(rec.audio_features.energy * 100)}%`
                        : ""}
                      {rec.audio_features.valence !== undefined
                        ? ` · V ${Math.round(rec.audio_features.valence * 100)}%`
                        : ""}
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="flex shrink-0 items-center justify-between gap-2 pl-8 sm:justify-end sm:pl-0">
              <div className="flex items-center gap-1.5" title={`Score: ${rec.score.toFixed(4)}`}>
                <div className="h-1 w-12 overflow-hidden rounded-full bg-white/[0.08]">
                  <div className="h-full rounded-full bg-white/75" style={{ width: `${pct}%` }} />
                </div>
                <span className="w-10 text-right font-mono text-[11px] text-white/65 tabular-nums">
                  {rec.score.toFixed(3)}
                </span>
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => onAddSeed("recording", rec.recording_mbid, 1.0, chipLabel)}
                  title="Add as positive seed"
                  className="inline-flex h-7 items-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] px-2 text-xs text-white/75 transition hover:border-emerald-400/40 hover:bg-emerald-500/15 hover:text-emerald-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                >
                  <Plus className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onAddSeed("recording", rec.recording_mbid, -1.0, chipLabel)}
                  title="Steer away (negative seed)"
                  className="inline-flex h-7 items-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] px-2 text-xs text-white/75 transition hover:border-rose-400/40 hover:bg-rose-500/15 hover:text-rose-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                >
                  <Minus className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onFindSimilar("recording", rec.recording_mbid, chipLabel)}
                  title="Find similar recordings"
                  className="inline-flex h-7 items-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] px-2 text-xs text-white/80 transition hover:bg-white/[0.12] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                >
                  <Sparkles className="h-3 w-3" />
                  <span className="hidden sm:inline">Similar</span>
                </button>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ReleaseGroupsGrid({
  items,
  loading,
  onAddSeed,
  onFindSimilar,
}: { items: ReleaseGroupItem[]; loading?: boolean } & ActionHandlers) {
  if (loading && items.length === 0) {
    return (
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {Array.from({ length: 8 }).map((_, i) => (
          <div
            key={i}
            className="h-[260px] animate-pulse rounded-xl border border-white/[0.06] bg-white/[0.025]"
          />
        ))}
      </div>
    );
  }

  if (items.length === 0) {
    return (
      <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-10 text-center text-sm text-white/50">
        No matching release groups found. Try widening the release year range or adding another seed.
      </div>
    );
  }

  return (
    <div
      className={`grid grid-cols-1 gap-4 transition-opacity sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 ${
        loading ? "opacity-55" : "opacity-100"
      }`}
    >
      {items.map((rg) => {
        const chipLabel = rg.artist ? `${rg.title} · ${rg.artist}` : rg.title;
        return (
          <div
            key={rg.release_group_mbid}
            className="group flex flex-col overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.03] backdrop-blur-md transition hover:border-white/[0.16] hover:bg-white/[0.05]"
          >
            {/* Procedural Tacet-style UltraBlur cover header */}
            <div className="relative flex aspect-[16/10] items-end justify-between overflow-hidden bg-[#101015] p-3.5">
              <div
                aria-hidden="true"
                className="pointer-events-none absolute -inset-5 scale-110 blur-2xl saturate-125"
                style={{ backgroundImage: coverGradient(rg.release_group_mbid) }}
              />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/45 via-transparent to-black/10"
              />
              <Disc3 className="relative z-10 h-7 w-7 text-white/25 transition duration-300 group-hover:rotate-45 group-hover:text-white/45" />
              <div className="relative z-10 flex items-center gap-1.5">
                {(rg.release_year || rg.primary_type) && (
                  <span className="rounded bg-black/55 px-1.5 py-0.5 font-mono text-[10.5px] text-white/80 backdrop-blur-sm tabular-nums">
                    {[rg.release_year, rg.primary_type].filter(Boolean).join(" · ")}
                  </span>
                )}
                <span className="rounded bg-black/55 px-1.5 py-0.5 font-mono text-[10.5px] text-white/85 backdrop-blur-sm tabular-nums">
                  {rg.score.toFixed(3)}
                </span>
              </div>
            </div>

            <div className="flex flex-1 flex-col justify-between gap-3 p-3.5">
              <div>
                <div className="line-clamp-1 text-[14.5px] font-medium text-white/95" title={rg.title}>
                  {rg.title}
                </div>
                <div className="mt-0.5 line-clamp-1 text-xs text-white/60">
                  {rg.artist}
                  {rg.label ? ` · ${rg.label}` : ""}
                  {rg.total_tracks ? (
                    <span className="text-white/40"> · {rg.total_tracks} tracks</span>
                  ) : null}
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  <CopyPill label="MBID" value={rg.release_group_mbid} />
                  {rg.upc && <CopyPill label="UPC" value={rg.upc} />}
                </div>
              </div>

              <div className="flex items-center gap-1.5 border-t border-white/[0.06] pt-2.5">
                <button
                  type="button"
                  onClick={() => onAddSeed("release_group", rg.release_group_mbid, 1.0, chipLabel)}
                  title="Add as positive seed"
                  className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] text-xs text-white/80 transition hover:border-emerald-400/40 hover:bg-emerald-500/15 hover:text-emerald-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Seed
                </button>
                <button
                  type="button"
                  onClick={() => onAddSeed("release_group", rg.release_group_mbid, -1.0, chipLabel)}
                  title="Steer away (negative seed)"
                  className="inline-flex h-7 items-center justify-center rounded-md border border-white/[0.09] bg-white/[0.04] px-2 text-xs text-white/75 transition hover:border-rose-400/40 hover:bg-rose-500/15 hover:text-rose-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                >
                  <Minus className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onFindSimilar("release_group", rg.release_group_mbid, chipLabel)}
                  className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] text-xs text-white/80 transition hover:bg-white/[0.12] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                >
                  <Sparkles className="h-3 w-3" />
                  Similar
                </button>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ArtistsGrid({
  items,
  loading,
  onAddSeed,
  onFindSimilar,
}: { items: ArtistItem[]; loading?: boolean } & ActionHandlers) {
  if (loading && items.length === 0) {
    return (
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {Array.from({ length: 6 }).map((_, i) => (
          <div
            key={i}
            className="h-[140px] animate-pulse rounded-xl border border-white/[0.06] bg-white/[0.025]"
          />
        ))}
      </div>
    );
  }

  if (items.length === 0) {
    return (
      <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-10 text-center text-sm text-white/50">
        No matching artists found.
      </div>
    );
  }

  return (
    <div
      className={`grid grid-cols-1 gap-3 transition-opacity sm:grid-cols-2 lg:grid-cols-3 ${
        loading ? "opacity-55" : "opacity-100"
      }`}
    >
      {items.map((art) => (
        <div
          key={art.artist_mbid}
          className="flex flex-col justify-between gap-3 rounded-xl border border-white/[0.08] bg-white/[0.03] p-4 backdrop-blur-md transition hover:border-white/[0.16] hover:bg-white/[0.05]"
        >
          <div>
            <div className="flex items-start justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2.5">
                <div
                  className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-white/[0.1]"
                  style={{ backgroundImage: coverGradient(art.artist_mbid) }}
                >
                  <UserRound className="h-4 w-4 text-white/70" />
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[14.5px] font-medium text-white/95">{art.name}</div>
                  {art.followers !== null && art.followers > 0 && (
                    <div className="text-[11px] text-white/45 tabular-nums">
                      {formatCount(art.followers)} listeners
                    </div>
                  )}
                </div>
              </div>
              <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[11px] text-white/75 tabular-nums">
                {art.score.toFixed(3)}
              </span>
            </div>

            <div className="mt-3 flex flex-wrap gap-1.5">
              <CopyPill label="MBID" value={art.artist_mbid} />
              {art.genres.slice(0, 3).map((g) => (
                <button
                  key={g}
                  type="button"
                  onClick={() => onAddSeed("genre", g, 1.0, g)}
                  className="rounded-full bg-white/[0.06] px-2 py-0.5 text-[11px] text-white/65 transition hover:bg-white/[0.14] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
                >
                  {g}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-1.5 border-t border-white/[0.06] pt-2.5">
            <button
              type="button"
              onClick={() => onAddSeed("artist", art.name, 1.0, art.name)}
              className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] text-xs text-white/80 transition hover:border-emerald-400/40 hover:bg-emerald-500/15 hover:text-emerald-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
            >
              <Plus className="h-3.5 w-3.5" />
              Seed
            </button>
            <button
              type="button"
              onClick={() => onAddSeed("artist", art.name, -1.0, art.name)}
              className="inline-flex h-7 items-center justify-center rounded-md border border-white/[0.09] bg-white/[0.04] px-2.5 text-xs text-white/75 transition hover:border-rose-400/40 hover:bg-rose-500/15 hover:text-rose-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
              title="Steer away"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onFindSimilar("artist", art.artist_mbid, art.name)}
              className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] text-xs text-white/80 transition hover:bg-white/[0.12] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25"
            >
              <Sparkles className="h-3 w-3" />
              Similar
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}

export function ResolveTable({
  items,
  onAddSeed,
}: {
  items: ResolveResultItem[];
  onAddSeed: (kind: SeedKind, value: string, weight: number) => void;
}) {
  if (items.length === 0) return null;
  return (
    <div className="overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.03] backdrop-blur-md">
      <div className="divide-y divide-white/[0.06]">
        {items.map((r, idx) => (
          <div
            key={`${r.type}-${r.value}-${idx}`}
            className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-sm"
          >
            <div className="flex min-w-0 items-center gap-2.5">
              <span
                className={`h-2 w-2 shrink-0 rounded-full ${
                  r.resolved ? "bg-emerald-400" : "bg-rose-400/80"
                }`}
              />
              <span className="rounded bg-white/[0.07] px-1.5 py-0.5 font-mono text-[11px] text-white/65">
                {r.type}
              </span>
              <span className="truncate font-medium text-white/90">{r.value}</span>
            </div>
            <div className="flex items-center gap-2">
              {r.canonical_mbid ? (
                <>
                  <CopyPill label="MBID" value={r.canonical_mbid} />
                  {(r.basis === "recording" ||
                    r.basis === "release_group" ||
                    r.basis === "artist" ||
                    r.basis === "genre") && (
                    <button
                      type="button"
                      onClick={() => onAddSeed(r.basis as SeedKind, r.canonical_mbid!, 1.0)}
                      className="inline-flex h-7 items-center gap-1 rounded-md border border-white/[0.09] bg-white/[0.04] px-2 text-xs text-white/80 transition hover:bg-white/[0.12] hover:text-white"
                    >
                      <Plus className="h-3 w-3" />
                      Use as seed
                    </button>
                  )}
                </>
              ) : (
                <span className="text-xs text-white/40">Not in bundle</span>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Code2,
  Disc3,
  KeyRound,
  Loader2,
  Music2,
  Search,
  SlidersHorizontal,
  Sparkles,
  Tag,
  UserRound,
  X,
} from "lucide-react";
import {
  apiRequest,
  searchCatalog,
  type ApiTrace,
  type ArtistItem,
  type ArtistRecResponse,
  type GenreCount,
  type HealthResponse,
  type RecordingItem,
  type RecordingRecResponse,
  type ReleaseGroupItem,
  type ReleaseGroupRecResponse,
  type ResolvedSeedInfo,
  type ResolveResponse,
  type ResolveResultItem,
  type SearchArtistItem,
  type SearchEntityType,
  type SearchItem,
  type SearchRecordingItem,
  type SearchReleaseGroupItem,
  type SeedKind,
  type UiSeed,
  type UnresolvedSeed,
  type ViewMode,
} from "./lib/api";
import { DEMO_PRESETS, formatCount, type DemoPreset } from "./lib/presets";
import { UltraBlurBackdrop } from "./components/UltraBlurBackdrop";
import { ApiInspector } from "./components/ApiInspector";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./components/ui/select";
import { Slider } from "./components/ui/slider";
import { Switch } from "./components/ui/switch";
import {
  ArtistsGrid,
  RecordingsList,
  ReleaseGroupsGrid,
  ResolveTable,
} from "./components/ResultViews";

const SEED_KIND_META: Record<
  SeedKind,
  { label: string; placeholder: string; badge: string }
> = {
  mood: {
    label: "Mood / Vibe",
    placeholder: "e.g. rainy day tokyo jazz cafe, warm analog dub…",
    badge: "bg-sky-500/15 text-sky-200 border-sky-400/25",
  },
  artist: {
    label: "Artist",
    placeholder: "Search artist name or paste MBID (e.g. Fishmans, Slowdive)…",
    badge: "bg-emerald-500/15 text-emerald-200 border-emerald-400/25",
  },
  genre: {
    label: "Genre",
    placeholder: "Search genre tag (e.g. shoegaze, city pop, ambient)…",
    badge: "bg-violet-500/15 text-violet-200 border-violet-400/25",
  },
  recording: {
    label: "Recording",
    placeholder: "Search recording title or paste MBID / ISRC…",
    badge: "bg-amber-500/15 text-amber-200 border-amber-400/25",
  },
  release_group: {
    label: "Release Group",
    placeholder: "Search album title or paste MBID / UPC…",
    badge: "bg-teal-500/15 text-teal-200 border-teal-400/25",
  },
};

interface DraftSuggestion {
  key: string;
  value: string;
  label: string;
  title: string;
  subtitle?: string;
  meta?: string;
}

function isCatalogSearchKind(kind: SeedKind): kind is SearchEntityType {
  return kind === "artist" || kind === "release_group" || kind === "recording";
}

function toCatalogSuggestion(kind: SearchEntityType, item: SearchItem): DraftSuggestion {
  if (kind === "artist") {
    const a = item as SearchArtistItem;
    return {
      key: a.artist_mbid,
      value: a.artist_mbid,
      label: a.name,
      title: a.name,
      subtitle: a.genres.length > 0 ? a.genres.slice(0, 3).join(" · ") : undefined,
    };
  }
  if (kind === "release_group") {
    const rg = item as SearchReleaseGroupItem;
    const subParts = [rg.artist, rg.release_year ? String(rg.release_year) : null].filter(Boolean);
    return {
      key: rg.release_group_mbid,
      value: rg.release_group_mbid,
      label: rg.artist ? `${rg.title} — ${rg.artist}` : rg.title,
      title: rg.title,
      subtitle: subParts.length > 0 ? subParts.join(" · ") : undefined,
      meta: rg.primary_type ?? undefined,
    };
  }
  const rec = item as SearchRecordingItem;
  const artistStr = rec.artists.join(", ");
  const subParts = [artistStr, rec.release_group_title].filter(Boolean);
  return {
    key: rec.recording_mbid,
    value: rec.recording_mbid,
    label: artistStr ? `${rec.title} — ${artistStr}` : rec.title,
    title: rec.title,
    subtitle: subParts.length > 0 ? subParts.join(" · ") : undefined,
  };
}

let nextSeedId = 1;
function makeSeed(kind: SeedKind, value: string, weight = 1.0, label?: string): UiSeed {
  return { id: `s-${nextSeedId++}`, kind, value, label, weight };
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoaded, setHealthLoaded] = useState(false);
  const [genres, setGenres] = useState<GenreCount[]>([]);
  const [apiKey, setApiKey] = useState("");
  const [showKeyInput, setShowKeyInput] = useState(false);
  const [showInspector, setShowInspector] = useState(false);

  const [mode, setMode] = useState<ViewMode>("recordings");
  const [seeds, setSeeds] = useState<UiSeed[]>(() =>
    DEMO_PRESETS[0].seeds.map((s) => makeSeed(s.kind, s.value, s.weight)),
  );
  const [activePresetId, setActivePresetId] = useState<string | null>(DEMO_PRESETS[0].id);

  // Composer inputs
  const [draftKind, setDraftKind] = useState<SeedKind>("artist");
  const [draftValue, setDraftValue] = useState("");
  const [draftWeight, setDraftWeight] = useState(1.0);
  const [menuOpen, setMenuOpen] = useState(false);
  const [menuHighlight, setMenuHighlight] = useState(0);
  const [catalogSuggestions, setCatalogSuggestions] = useState<DraftSuggestion[]>([]);
  const [searchingCatalog, setSearchingCatalog] = useState(false);

  // Tuning controls
  const [showTuning, setShowTuning] = useState(false);
  const [limit, setLimit] = useState(20);
  const [diversity, setDiversity] = useState(0.25);
  const [novelty, setNovelty] = useState(0.0);
  const [releaseYearMin, setReleaseYearMin] = useState<string>("");
  const [releaseYearMax, setReleaseYearMax] = useState<string>("");
  const [excludeSeedArtists, setExcludeSeedArtists] = useState(false);

  // Resolve tab state
  const [resolveInput, setResolveInput] = useState(
    "artist: Ichiko Aoba\nartist: 青葉市子\nrelease_group: 634904078164\nrecording: GB5EM1701748\ngenre: shoegaze",
  );
  const [resolveResults, setResolveResults] = useState<ResolveResultItem[]>([]);

  // Active results & trace
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [trace, setTrace] = useState<ApiTrace | null>(null);
  const [recordings, setRecordings] = useState<RecordingItem[]>([]);
  const [releaseGroups, setReleaseGroups] = useState<ReleaseGroupItem[]>([]);
  const [artists, setArtists] = useState<ArtistItem[]>([]);
  const [resolvedSeeds, setResolvedSeeds] = useState<ResolvedSeedInfo[]>([]);
  const [unresolvedSeeds, setUnresolvedSeeds] = useState<UnresolvedSeed[]>([]);

  const didBootRef = useRef(false);
  const reqSeqRef = useRef(0);

  // Load /health on mount (defer auto-boot until health resolves so auth-enabled servers don't flash 401)
  useEffect(() => {
    void apiRequest<HealthResponse>("GET", "/health")
      .then(({ data }) => {
        setHealth(data);
        if (data.auth_enabled) setShowKeyInput(true);
      })
      .catch(() => {})
      .finally(() => setHealthLoaded(true));
  }, []);

  useEffect(() => {
    void apiRequest<{ genres: GenreCount[] }>("GET", "/v1/genres", { apiKey })
      .then(({ data }) => setGenres(data.genres ?? []))
      .catch(() => {});
  }, [apiKey]);

  // Debounced catalog search for artist / release_group / recording autocomplete
  useEffect(() => {
    if (!isCatalogSearchKind(draftKind)) {
      setCatalogSuggestions([]);
      setSearchingCatalog(false);
      return;
    }
    const q = draftValue.trim();
    if (q.length < 2) {
      setCatalogSuggestions([]);
      setSearchingCatalog(false);
      return;
    }
    const controller = new AbortController();
    setSearchingCatalog(true);
    const timer = window.setTimeout(() => {
      void searchCatalog(draftKind, q, { apiKey, limit: 8, signal: controller.signal })
        .then((resp) => {
          if (controller.signal.aborted) return;
          setCatalogSuggestions(resp.items.map((it) => toCatalogSuggestion(draftKind, it)));
          setMenuHighlight(0);
        })
        .catch(() => {
          if (!controller.signal.aborted) setCatalogSuggestions([]);
        })
        .finally(() => {
          if (!controller.signal.aborted) setSearchingCatalog(false);
        });
    }, 150);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [apiKey, draftKind, draftValue]);

  const runRecommend = useCallback(
    async (
      targetMode: Exclude<ViewMode, "resolve">,
      seedList: UiSeed[],
      overrides?: {
        limit?: number;
        diversity?: number;
        novelty?: number;
        yearMin?: string;
        yearMax?: string;
        excludeSeedArtists?: boolean;
      },
    ) => {
      if (seedList.length === 0) return;
      const seq = ++reqSeqRef.current;
      setLoading(true);
      setError(null);

      const grouped = {
        recordings: seedList
          .filter((s) => s.kind === "recording")
          .map((s) => ({ value: s.value, weight: s.weight })),
        release_groups: seedList
          .filter((s) => s.kind === "release_group")
          .map((s) => ({ value: s.value, weight: s.weight })),
        artists: seedList
          .filter((s) => s.kind === "artist")
          .map((s) => ({ value: s.value, weight: s.weight })),
        genres: seedList
          .filter((s) => s.kind === "genre")
          .map((s) => ({ value: s.value, weight: s.weight })),
        moods: seedList
          .filter((s) => s.kind === "mood")
          .map((s) => ({ value: s.value, weight: s.weight })),
      };

      const body: Record<string, unknown> = {
        limit: overrides?.limit ?? limit,
        diversity: overrides?.diversity ?? diversity,
      };
      if (grouped.recordings.length) body.recordings = grouped.recordings;
      if (grouped.release_groups.length) body.release_groups = grouped.release_groups;
      if (grouped.artists.length) body.artists = grouped.artists;
      if (grouped.genres.length) body.genres = grouped.genres;
      if (grouped.moods.length) body.moods = grouped.moods;

      const yMinStr = overrides?.yearMin ?? releaseYearMin;
      const yMaxStr = overrides?.yearMax ?? releaseYearMax;
      const nov = overrides?.novelty ?? novelty;
      const exSeedArt = overrides?.excludeSeedArtists ?? excludeSeedArtists;

      if (targetMode === "recordings") {
        if (nov !== 0) body.novelty = nov;
      } else if (targetMode === "release_groups") {
        const yMin = Number.parseInt(yMinStr, 10);
        const yMax = Number.parseInt(yMaxStr, 10);
        if (yMinStr.trim() && Number.isFinite(yMin)) body.release_year_min = yMin;
        if (yMaxStr.trim() && Number.isFinite(yMax)) body.release_year_max = yMax;
        if (exSeedArt) body.exclude_seed_artists = true;
      }

      const path =
        targetMode === "recordings"
          ? "/v1/recommend/recordings"
          : targetMode === "release_groups"
            ? "/v1/recommend/release-groups"
            : "/v1/recommend/artists";

      try {
        if (targetMode === "recordings") {
          const { data, trace: tr } = await apiRequest<RecordingRecResponse>("POST", path, {
            body,
            apiKey,
          });
          if (seq !== reqSeqRef.current) return;
          setRecordings(data.recordings);
          setResolvedSeeds(data.resolved_seeds);
          setUnresolvedSeeds(data.unresolved_seeds);
          setTrace(tr);
        } else if (targetMode === "release_groups") {
          const { data, trace: tr } = await apiRequest<ReleaseGroupRecResponse>("POST", path, {
            body,
            apiKey,
          });
          if (seq !== reqSeqRef.current) return;
          setReleaseGroups(data.release_groups);
          setResolvedSeeds(data.resolved_seeds);
          setUnresolvedSeeds(data.unresolved_seeds);
          setTrace(tr);
        } else {
          const { data, trace: tr } = await apiRequest<ArtistRecResponse>("POST", path, {
            body,
            apiKey,
          });
          if (seq !== reqSeqRef.current) return;
          setArtists(data.artists);
          setResolvedSeeds(data.resolved_seeds);
          setUnresolvedSeeds(data.unresolved_seeds);
          setTrace(tr);
        }
      } catch (e) {
        if (seq !== reqSeqRef.current) return;
        const err = e as Error & { trace?: ApiTrace };
        setError(err.message);
        if (err.trace) setTrace(err.trace);
      } finally {
        if (seq === reqSeqRef.current) setLoading(false);
      }
    },
    [apiKey, diversity, excludeSeedArtists, limit, novelty, releaseYearMax, releaseYearMin],
  );

  // Auto-run initial preset once /health resolves (skip if auth is required and no key entered yet)
  useEffect(() => {
    if (didBootRef.current || !healthLoaded) return;
    if (health?.auth_enabled && !apiKey) return;
    didBootRef.current = true;
    void runRecommend("recordings", seeds);
  }, [apiKey, health, healthLoaded, runRecommend, seeds]);

  const applyPreset = (preset: DemoPreset) => {
    const nextSeeds = preset.seeds.map((s) => makeSeed(s.kind, s.value, s.weight));
    const nextDiv = preset.diversity ?? 0.3;
    const nextNov = preset.novelty ?? 0.0;
    const nextYMin = preset.releaseYearMin ? String(preset.releaseYearMin) : "";
    const nextYMax = preset.releaseYearMax ? String(preset.releaseYearMax) : "";
    const nextEx = preset.excludeSeedArtists ?? false;

    setActivePresetId(preset.id);
    setMode(preset.mode);
    setSeeds(nextSeeds);
    setDiversity(nextDiv);
    setNovelty(nextNov);
    setReleaseYearMin(nextYMin);
    setReleaseYearMax(nextYMax);
    setExcludeSeedArtists(nextEx);

    if (preset.mode !== "resolve") {
      void runRecommend(preset.mode, nextSeeds, {
        diversity: nextDiv,
        novelty: nextNov,
        yearMin: nextYMin,
        yearMax: nextYMax,
        excludeSeedArtists: nextEx,
      });
    }
  };

  const handleAddDraftSeed = (e: React.FormEvent) => {
    e.preventDefault();
    const val = draftValue.trim();
    if (!val) return;
    const next = [...seeds, makeSeed(draftKind, val, draftWeight)];
    setSeeds(next);
    setDraftValue("");
    setMenuOpen(false);
    setCatalogSuggestions([]);
    setActivePresetId(null);
    if (mode !== "resolve") {
      void runRecommend(mode, next);
    }
  };

  const handleSelectSuggestion = (s: DraftSuggestion) => {
    const next = [...seeds, makeSeed(draftKind, s.value, draftWeight, s.label)];
    setSeeds(next);
    setDraftValue("");
    setMenuOpen(false);
    setMenuHighlight(0);
    setCatalogSuggestions([]);
    setActivePresetId(null);
    if (mode !== "resolve") {
      void runRecommend(mode, next);
    }
  };

  const handleAddSeedFromResult = (
    kind: SeedKind,
    value: string,
    weight: number,
    label?: string,
  ) => {
    const next = [...seeds, makeSeed(kind, value, weight, label)];
    setSeeds(next);
    setActivePresetId(null);
    const targetMode: Exclude<ViewMode, "resolve"> = mode === "resolve" ? "recordings" : mode;
    setMode(targetMode);
    void runRecommend(targetMode, next);
  };

  const handleRemoveSeed = (id: string) => {
    const next = seeds.filter((s) => s.id !== id);
    setSeeds(next);
    setActivePresetId(null);
    if (next.length === 0) {
      setRecordings([]);
      setReleaseGroups([]);
      setArtists([]);
      setResolvedSeeds([]);
      setUnresolvedSeeds([]);
    } else if (mode !== "resolve" && next.some((s) => s.weight > 0)) {
      void runRecommend(mode, next);
    }
  };

  const handleWeightChange = (id: string, weight: number) => {
    const rounded = Math.round(weight * 10) / 10;
    const next = seeds.map((s) => (s.id === id ? { ...s, weight: rounded } : s));
    setSeeds(next);
    setActivePresetId(null);
  };

  const handleRecommendClick = () => {
    if (mode === "resolve") return;
    const val = draftValue.trim();
    if (val) {
      const next = [...seeds, makeSeed(draftKind, val, draftWeight)];
      setSeeds(next);
      setDraftValue("");
      setActivePresetId(null);
      if (next.some((s) => s.weight > 0)) {
        void runRecommend(mode, next);
      }
      return;
    }
    if (seeds.some((s) => s.weight > 0)) {
      void runRecommend(mode, seeds);
    }
  };

  const handleFindSimilar = async (
    kind: "recording" | "release_group" | "artist",
    value: string,
    label?: string,
  ) => {
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setError(null);
    setActivePresetId(null);
    const nextSeeds = [makeSeed(kind, value, 1.0, label)];
    setSeeds(nextSeeds);

    const targetMode: Exclude<ViewMode, "resolve"> =
      kind === "recording"
        ? "recordings"
        : kind === "release_group"
          ? "release_groups"
          : "artists";
    setMode(targetMode);

    const qs = new URLSearchParams({
      id: value,
      limit: String(limit),
      diversity: String(diversity),
    });
    const path =
      kind === "recording"
        ? `/v1/similar/recordings?${qs}`
        : kind === "release_group"
          ? `/v1/similar/release-groups?${qs}`
          : `/v1/similar/artists?${qs}`;

    try {
      if (kind === "recording") {
        const { data, trace: tr } = await apiRequest<RecordingRecResponse>("GET", path, {
          apiKey,
        });
        if (seq !== reqSeqRef.current) return;
        setRecordings(data.recordings);
        setResolvedSeeds(data.resolved_seeds);
        setUnresolvedSeeds(data.unresolved_seeds);
        setTrace(tr);
      } else if (kind === "release_group") {
        const { data, trace: tr } = await apiRequest<ReleaseGroupRecResponse>("GET", path, {
          apiKey,
        });
        if (seq !== reqSeqRef.current) return;
        setReleaseGroups(data.release_groups);
        setResolvedSeeds(data.resolved_seeds);
        setUnresolvedSeeds(data.unresolved_seeds);
        setTrace(tr);
      } else {
        const { data, trace: tr } = await apiRequest<ArtistRecResponse>("GET", path, {
          apiKey,
        });
        if (seq !== reqSeqRef.current) return;
        setArtists(data.artists);
        setResolvedSeeds(data.resolved_seeds);
        setUnresolvedSeeds(data.unresolved_seeds);
        setTrace(tr);
      }
    } catch (e) {
      if (seq !== reqSeqRef.current) return;
      const err = e as Error & { trace?: ApiTrace };
      setError(err.message);
      if (err.trace) setTrace(err.trace);
    } finally {
      if (seq === reqSeqRef.current) setLoading(false);
    }
  };

  const handleResolveSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const queries = resolveInput
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean)
      .map((line) => {
        const idx = line.indexOf(":");
        if (idx > 0) {
          return {
            type: line.slice(0, idx).trim(),
            value: line.slice(idx + 1).trim(),
          };
        }
        return { type: "artist", value: line };
      });
    if (queries.length === 0) return;

    setLoading(true);
    setError(null);
    try {
      const { data, trace: tr } = await apiRequest<ResolveResponse>("POST", "/v1/resolve", {
        body: { queries },
        apiKey,
      });
      setResolveResults(data.results);
      setTrace(tr);
    } catch (err) {
      const e2 = err as Error & { trace?: ApiTrace };
      setError(e2.message);
      if (e2.trace) setTrace(e2.trace);
    } finally {
      setLoading(false);
    }
  };

  const switchMode = (next: ViewMode) => {
    setMode(next);
    if (next !== "resolve" && seeds.length > 0) {
      void runRecommend(next, seeds);
    }
  };

  const activeSuggestions = useMemo<DraftSuggestion[]>(() => {
    if (draftKind === "genre") {
      const q = draftValue.trim().toLowerCase();
      const matched = !q
        ? genres.slice(0, 12)
        : (() => {
            const prefix: GenreCount[] = [];
            const contains: GenreCount[] = [];
            for (const g of genres) {
              const name = g.genre.toLowerCase();
              if (name.startsWith(q)) prefix.push(g);
              else if (name.includes(q)) contains.push(g);
              if (prefix.length >= 12) break;
            }
            return [...prefix, ...contains].slice(0, 12);
          })();
      return matched.map((g) => ({
        key: g.genre,
        value: g.genre,
        label: g.genre,
        title: g.genre,
        meta: formatCount(g.recording_count),
      }));
    }
    if (isCatalogSearchKind(draftKind)) {
      return catalogSuggestions;
    }
    return [];
  }, [catalogSuggestions, draftKind, draftValue, genres]);

  const supportsAutocomplete = draftKind !== "mood";

  const hasPositiveSeed = useMemo(() => seeds.some((s) => s.weight > 0), [seeds]);
  const activePreset = useMemo(
    () => DEMO_PRESETS.find((p) => p.id === activePresetId) ?? null,
    [activePresetId],
  );
  const unresolvedSet = useMemo(
    () => new Set(unresolvedSeeds.map((u) => u.value.toLowerCase())),
    [unresolvedSeeds],
  );
  const activeTuningCount = useMemo(() => {
    let n = 0;
    if (limit !== 20) n++;
    if (Math.abs(diversity - 0.25) > 0.001) n++;
    if (mode === "recordings" && Math.abs(novelty) > 0.001) n++;
    if (mode === "release_groups") {
      if (releaseYearMin.trim() || releaseYearMax.trim()) n++;
      if (excludeSeedArtists) n++;
    }
    return n;
  }, [diversity, excludeSeedArtists, limit, mode, novelty, releaseYearMax, releaseYearMin]);

  return (
    <div className="relative flex min-h-screen flex-col text-white">
      <UltraBlurBackdrop />

      {/* Top Header */}
      <header className="sticky top-0 z-20 border-b border-white/[0.08] bg-[#09090b]/70 backdrop-blur-xl">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/[0.12] bg-white/[0.06]">
              <Disc3 className="h-4.5 w-4.5 text-white/90" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-[15px] font-semibold tracking-tight text-white">tacet</span>
              <span className="text-xs font-medium text-white/45">recommender</span>
            </div>
            {health && (
              <div className="ml-2 hidden items-center gap-2 rounded-full border border-white/[0.08] bg-white/[0.04] px-3 py-1 font-mono text-[11px] text-white/60 lg:flex">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                <span className="text-white/85">{health.bundle.model_version}</span>
                <span>·</span>
                <span>{formatCount(health.bundle.recordings)} rec</span>
                <span>·</span>
                <span>{formatCount(health.bundle.release_groups)} rg</span>
                <span>·</span>
                <span>{formatCount(health.bundle.artists)} artists</span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            {showKeyInput && (
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="X-API-Key…"
                className="h-8 w-40 rounded-lg border border-white/[0.12] bg-white/[0.05] px-2.5 font-mono text-xs text-white placeholder:text-white/35 focus:border-white/30 focus:outline-none"
              />
            )}
            <button
              type="button"
              onClick={() => setShowKeyInput((v) => !v)}
              title="Set optional API key"
              className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition ${
                apiKey
                  ? "border-amber-400/35 bg-amber-500/15 text-amber-200"
                  : "border-white/[0.09] bg-white/[0.04] text-white/65 hover:bg-white/[0.08] hover:text-white"
              }`}
            >
              <KeyRound className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Key</span>
            </button>
            <button
              type="button"
              onClick={() => setShowInspector((v) => !v)}
              className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-3 text-xs font-medium transition ${
                showInspector
                  ? "border-white/30 bg-white text-[#09090b]"
                  : "border-white/[0.09] bg-white/[0.04] text-white/85 hover:bg-white/[0.09]"
              }`}
            >
              <Code2 className="h-3.5 w-3.5" />
              API
              {trace?.serverTimingMs !== null && trace?.serverTimingMs !== undefined && (
                <span
                  className={`font-mono text-[10.5px] tabular-nums ${
                    showInspector ? "text-[#09090b]/70" : "text-emerald-300/90"
                  }`}
                >
                  {trace.serverTimingMs.toFixed(1)}ms
                </span>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Split Workspace */}
      <div className="relative z-10 mx-auto flex w-full max-w-[1440px] flex-1">
        <main className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:py-8">
          {/* Curated Presets Strip */}
          <section className="mb-5">
            <div className="mb-2 flex items-center justify-between gap-4">
              <span className="text-[11px] font-medium tracking-wider text-white/45 uppercase">
                Try a preset
              </span>
              <span className="hidden truncate text-xs text-white/45 sm:inline">
                {activePreset
                  ? activePreset.caption
                  : "MusicBrainz-native · 512-d shared embedding space"}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {DEMO_PRESETS.map((preset) => {
                const active = activePresetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    title={preset.caption}
                    onClick={() => applyPreset(preset)}
                    className={`rounded-full border px-3.5 py-1.5 text-xs font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25 ${
                      active
                        ? "border-white/30 bg-white text-[#09090b]"
                        : "border-white/[0.09] bg-white/[0.04] text-white/80 hover:border-white/20 hover:bg-white/[0.09] hover:text-white"
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </section>

          {/* Mode Tabs */}
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div
              role="tablist"
              aria-label="Recommendation mode"
              className="inline-flex rounded-xl border border-white/[0.08] bg-white/[0.035] p-1 backdrop-blur-md"
            >
              {(
                [
                  { id: "recordings", label: "Recordings", icon: Music2 },
                  { id: "release_groups", label: "Release Groups", icon: Disc3 },
                  { id: "artists", label: "Artists", icon: UserRound },
                  { id: "resolve", label: "Resolve IDs", icon: Search },
                ] as const
              ).map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={mode === id}
                  onClick={() => switchMode(id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25 sm:text-[13px] ${
                    mode === id
                      ? "bg-white/[0.14] text-white shadow-sm"
                      : "text-white/55 hover:text-white/90"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </button>
              ))}
            </div>

            {mode !== "resolve" && (
              <button
                type="button"
                onClick={() => setShowTuning((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/25 ${
                  showTuning
                    ? "border-white/25 bg-white/[0.12] text-white"
                    : "border-white/[0.08] bg-white/[0.035] text-white/65 hover:bg-white/[0.08] hover:text-white"
                }`}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                Tuning
                {activeTuningCount > 0 && (
                  <span className="inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-emerald-400/20 px-1 font-mono text-[10px] text-emerald-300 tabular-nums">
                    {activeTuningCount}
                  </span>
                )}
              </button>
            )}
          </div>

          {/* Resolve Mode Panel */}
          {mode === "resolve" ? (
            <section className="space-y-4">
              <form
                onSubmit={handleResolveSubmit}
                className="rounded-xl border border-white/[0.08] bg-white/[0.035] p-4 backdrop-blur-md"
              >
                <label className="block text-xs font-medium text-white/65">
                  One query per line (<code className="font-mono text-white/85">type: value</code>{" "}
                  — supports <code className="font-mono">recording</code>,{" "}
                  <code className="font-mono">release_group</code>,{" "}
                  <code className="font-mono">artist</code>,{" "}
                  <code className="font-mono">genre</code>, ISRCs, UPCs, and native scripts)
                </label>
                <textarea
                  rows={5}
                  value={resolveInput}
                  onChange={(e) => setResolveInput(e.target.value)}
                  className="mt-2.5 w-full rounded-lg border border-white/[0.1] bg-black/35 p-3 font-mono text-xs leading-relaxed text-white/90 focus:border-white/30 focus:outline-none"
                />
                <div className="mt-3 flex justify-end">
                  <button
                    type="submit"
                    disabled={loading}
                    className="inline-flex h-9 items-center gap-2 rounded-lg bg-white px-4 text-xs font-semibold text-[#09090b] transition hover:bg-white/90 disabled:opacity-50"
                  >
                    {loading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Search className="h-3.5 w-3.5" />
                    )}
                    Resolve batch
                  </button>
                </div>
              </form>
              <ResolveTable items={resolveResults} onAddSeed={handleAddSeedFromResult} />
            </section>
          ) : (
            <>
              {/* Multi-Seed Composer */}
              <section className="relative z-20 mb-5 rounded-xl border border-white/[0.08] bg-white/[0.035] p-4 backdrop-blur-md">
                <form
                  onSubmit={handleAddDraftSeed}
                  className="flex flex-col gap-2 sm:flex-row sm:items-center"
                >
                  <Select
                    value={draftKind}
                    onValueChange={(v) => {
                      setDraftKind(v as SeedKind);
                      setMenuOpen(false);
                      setMenuHighlight(0);
                      setCatalogSuggestions([]);
                    }}
                  >
                    <SelectTrigger className="w-full sm:w-[195px]">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="mood">Mood / Vibe</SelectItem>
                      <SelectItem value="artist">Artist</SelectItem>
                      <SelectItem value="genre">Genre</SelectItem>
                      <SelectItem value="recording">Recording</SelectItem>
                      <SelectItem value="release_group">Release Group</SelectItem>
                    </SelectContent>
                  </Select>

                  <div className="relative flex-1">
                    <input
                      type="text"
                      autoComplete="off"
                      value={draftValue}
                      onFocus={() => {
                        if (supportsAutocomplete) setMenuOpen(true);
                      }}
                      onBlur={() => {
                        window.setTimeout(() => setMenuOpen(false), 120);
                      }}
                      onChange={(e) => {
                        setDraftValue(e.target.value);
                        setMenuHighlight(0);
                        if (supportsAutocomplete) setMenuOpen(true);
                      }}
                      onKeyDown={(e) => {
                        if (!supportsAutocomplete || !menuOpen || activeSuggestions.length === 0) {
                          return;
                        }
                        if (e.key === "ArrowDown") {
                          e.preventDefault();
                          setMenuHighlight((i) => (i + 1) % activeSuggestions.length);
                        } else if (e.key === "ArrowUp") {
                          e.preventDefault();
                          setMenuHighlight(
                            (i) => (i - 1 + activeSuggestions.length) % activeSuggestions.length,
                          );
                        } else if (e.key === "Escape") {
                          setMenuOpen(false);
                        } else if (e.key === "Enter" && activeSuggestions[menuHighlight]) {
                          e.preventDefault();
                          handleSelectSuggestion(activeSuggestions[menuHighlight]);
                        }
                      }}
                      placeholder={SEED_KIND_META[draftKind].placeholder}
                      aria-expanded={supportsAutocomplete && menuOpen && activeSuggestions.length > 0}
                      aria-autocomplete={supportsAutocomplete ? "list" : "none"}
                      className="h-10 w-full rounded-lg border border-white/[0.1] bg-black/35 px-3.5 pr-9 text-sm text-white placeholder:text-white/35 focus:border-white/30 focus:outline-none"
                    />
                    {searchingCatalog && (
                      <Loader2 className="pointer-events-none absolute top-1/2 right-3 h-3.5 w-3.5 -translate-y-1/2 animate-spin text-white/40" />
                    )}
                    {supportsAutocomplete && menuOpen && activeSuggestions.length > 0 && (
                      <ul
                        role="listbox"
                        aria-label={`${SEED_KIND_META[draftKind].label} suggestions`}
                        className="absolute right-0 left-0 z-40 mt-1.5 max-h-72 overflow-y-auto rounded-xl border border-white/[0.1] bg-[#141418]/95 p-1 shadow-2xl backdrop-blur-2xl"
                      >
                        {activeSuggestions.map((item, idx) => (
                          <li key={item.key} role="option" aria-selected={idx === menuHighlight}>
                            <button
                              type="button"
                              onMouseDown={(e) => {
                                e.preventDefault();
                                handleSelectSuggestion(item);
                              }}
                              onMouseEnter={() => setMenuHighlight(idx)}
                              className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-1.5 text-left transition-colors ${
                                idx === menuHighlight
                                  ? "bg-white/[0.09] text-white"
                                  : "text-white/80 hover:bg-white/[0.06] hover:text-white"
                              }`}
                            >
                              <span className="min-w-0 flex-1">
                                <span className="block truncate text-xs font-medium text-white/95">
                                  {item.title}
                                </span>
                                {item.subtitle && (
                                  <span className="block truncate text-[11px] text-white/45">
                                    {item.subtitle}
                                  </span>
                                )}
                              </span>
                              {item.meta && (
                                <span className="shrink-0 font-mono text-[10.5px] text-white/40 tabular-nums">
                                  {item.meta}
                                </span>
                              )}
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setDraftWeight((w) => (w >= 0 ? -1.0 : 1.0))}
                      title="Toggle positive / negative seed weight"
                      className={`h-10 rounded-lg border px-3 font-mono text-xs font-medium transition ${
                        draftWeight >= 0
                          ? "border-emerald-400/30 bg-emerald-500/15 text-emerald-200"
                          : "border-rose-400/30 bg-rose-500/15 text-rose-200"
                      }`}
                    >
                      {draftWeight >= 0 ? "+1.0" : "-1.0"}
                    </button>
                    <button
                      type="submit"
                      disabled={!draftValue.trim()}
                      className="inline-flex h-10 items-center gap-1.5 rounded-lg border border-white/[0.12] bg-white/[0.08] px-3.5 text-xs font-medium text-white transition hover:bg-white/[0.15] disabled:opacity-40"
                    >
                      Add
                    </button>
                    <button
                      type="button"
                      disabled={loading || (!hasPositiveSeed && (!draftValue.trim() || draftWeight <= 0))}
                      onClick={handleRecommendClick}
                      className="inline-flex h-10 items-center gap-1.5 rounded-lg bg-white px-4 text-xs font-semibold text-[#09090b] transition hover:bg-white/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/30 disabled:opacity-40"
                    >
                      {loading ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Sparkles className="h-3.5 w-3.5" />
                      )}
                      Recommend
                    </button>
                  </div>
                </form>

                {/* Active Seed Chips */}
                {seeds.length > 0 && (
                  <div className="mt-3.5 flex flex-wrap items-center gap-2">
                    {seeds.map((s) => {
                      const isNeg = s.weight < 0;
                      const isUnresolved = unresolvedSet.has(s.value.toLowerCase());
                      const displayLabel = s.label ?? s.value;
                      return (
                        <div
                          key={s.id}
                          title={
                            isUnresolved
                              ? `Unresolved seed: ${s.value}`
                              : s.label
                                ? `${s.label} (${s.value})`
                                : s.value
                          }
                          className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs ${
                            isUnresolved
                              ? "border-amber-400/45 bg-amber-500/10 text-amber-100"
                              : isNeg
                                ? "border-rose-400/30 bg-rose-500/10 text-rose-100"
                                : "border-white/[0.1] bg-white/[0.05] text-white/90"
                          }`}
                        >
                          <span
                            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                              SEED_KIND_META[s.kind].badge
                            }`}
                          >
                            {s.kind}
                          </span>
                          <span className="max-w-[200px] truncate font-medium">
                            {displayLabel}
                          </span>
                          <Slider
                            aria-label={`Weight for ${displayLabel}`}
                            tone={isNeg ? "negative" : "default"}
                            min={-2.5}
                            max={2.5}
                            step={0.1}
                            value={[s.weight]}
                            onValueChange={([val]) => {
                              if (val !== undefined) handleWeightChange(s.id, val);
                            }}
                            onValueCommit={([val]) => {
                              if (val === undefined) return;
                              const next = seeds.map((x) =>
                                x.id === s.id ? { ...x, weight: Math.round(val * 10) / 10 } : x,
                              );
                              if (next.some((x) => x.weight > 0)) {
                                void runRecommend(mode, next);
                              }
                            }}
                            className="w-16"
                          />
                          <span
                            className={`w-8 text-right font-mono text-[11px] tabular-nums ${
                              isNeg ? "text-rose-300" : "text-white/65"
                            }`}
                          >
                            {s.weight > 0 ? `+${s.weight.toFixed(1)}` : s.weight.toFixed(1)}
                          </span>
                          <button
                            type="button"
                            onClick={() => handleRemoveSeed(s.id)}
                            className="rounded p-0.5 text-white/45 transition hover:bg-white/[0.1] hover:text-white"
                            aria-label={`Remove ${displayLabel}`}
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      );
                    })}
                    {seeds.length > 1 && (
                      <button
                        type="button"
                        onClick={() => {
                          setSeeds([]);
                          setActivePresetId(null);
                          setRecordings([]);
                          setReleaseGroups([]);
                          setArtists([]);
                          setResolvedSeeds([]);
                          setUnresolvedSeeds([]);
                        }}
                        className="text-xs text-white/40 transition hover:text-white/75"
                      >
                        Clear all
                      </button>
                    )}
                    {!hasPositiveSeed && (
                      <span className="text-xs text-amber-200/80">
                        Add at least one positive seed (+ weight) to run recommendations.
                      </span>
                    )}
                  </div>
                )}

                {/* Collapsible Tuning Bar */}
                {showTuning && (
                  <div className="mt-4 grid grid-cols-1 gap-4 border-t border-white/[0.07] pt-4 sm:grid-cols-2 lg:grid-cols-4">
                    <div className="space-y-1.5 text-xs">
                      <div className="flex justify-between text-white/65">
                        <span>Limit</span>
                        <span className="font-mono text-white/90 tabular-nums">{limit}</span>
                      </div>
                      <Slider
                        aria-label="Result limit"
                        min={5}
                        max={40}
                        step={5}
                        value={[limit]}
                        onValueChange={([v]) => v !== undefined && setLimit(v)}
                        onValueCommit={([v]) =>
                          v !== undefined && void runRecommend(mode, seeds, { limit: v })
                        }
                      />
                    </div>

                    <div className="space-y-1.5 text-xs">
                      <div className="flex justify-between text-white/65">
                        <span>Diversity (MMR)</span>
                        <span className="font-mono text-white/90 tabular-nums">
                          {diversity.toFixed(2)}
                        </span>
                      </div>
                      <Slider
                        aria-label="Diversity (MMR)"
                        min={0}
                        max={1}
                        step={0.05}
                        value={[diversity]}
                        onValueChange={([v]) => v !== undefined && setDiversity(v)}
                        onValueCommit={([v]) =>
                          v !== undefined && void runRecommend(mode, seeds, { diversity: v })
                        }
                      />
                    </div>

                    {mode === "recordings" && (
                      <div className="space-y-1.5 text-xs">
                        <div className="flex justify-between text-white/65">
                          <span>Novelty (deep cuts)</span>
                          <span className="font-mono text-white/90 tabular-nums">
                            {novelty.toFixed(2)}
                          </span>
                        </div>
                        <Slider
                          aria-label="Novelty (deep cuts)"
                          min={-0.5}
                          max={1.5}
                          step={0.1}
                          value={[novelty]}
                          onValueChange={([v]) => v !== undefined && setNovelty(v)}
                          onValueCommit={([v]) =>
                            v !== undefined && void runRecommend(mode, seeds, { novelty: v })
                          }
                        />
                      </div>
                    )}

                    {mode === "release_groups" && (
                      <>
                        <div className="flex items-center gap-2 text-xs">
                          <input
                            type="number"
                            aria-label="Minimum release year"
                            placeholder="Year min"
                            value={releaseYearMin}
                            onChange={(e) => setReleaseYearMin(e.target.value)}
                            onBlur={() =>
                              hasPositiveSeed &&
                              void runRecommend(mode, seeds, { yearMin: releaseYearMin })
                            }
                            onKeyDown={(e) => {
                              if (e.key === "Enter" && hasPositiveSeed) {
                                e.preventDefault();
                                void runRecommend(mode, seeds, { yearMin: releaseYearMin });
                              }
                            }}
                            className="h-8 w-full rounded-lg border border-white/[0.1] bg-black/35 px-2.5 font-mono text-xs text-white placeholder:text-white/35 focus:border-white/30 focus:outline-none"
                          />
                          <span className="text-white/35">–</span>
                          <input
                            type="number"
                            aria-label="Maximum release year"
                            placeholder="Year max"
                            value={releaseYearMax}
                            onChange={(e) => setReleaseYearMax(e.target.value)}
                            onBlur={() =>
                              hasPositiveSeed &&
                              void runRecommend(mode, seeds, { yearMax: releaseYearMax })
                            }
                            onKeyDown={(e) => {
                              if (e.key === "Enter" && hasPositiveSeed) {
                                e.preventDefault();
                                void runRecommend(mode, seeds, { yearMax: releaseYearMax });
                              }
                            }}
                            className="h-8 w-full rounded-lg border border-white/[0.1] bg-black/35 px-2.5 font-mono text-xs text-white placeholder:text-white/35 focus:border-white/30 focus:outline-none"
                          />
                        </div>
                        <div className="flex items-center gap-2.5 text-xs text-white/75">
                          <Switch
                            aria-label="Exclude seed artists"
                            checked={excludeSeedArtists}
                            onCheckedChange={(checked) => {
                              setExcludeSeedArtists(checked);
                              void runRecommend(mode, seeds, { excludeSeedArtists: checked });
                            }}
                          />
                          <span>Exclude seed artists</span>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </section>

              {/* Status / Timing / Unresolved Banner */}
              {error && (
                <div className="mb-4 flex items-center gap-2 rounded-xl border border-rose-400/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  <span>{error}</span>
                </div>
              )}

              {(trace || unresolvedSeeds.length > 0) && (
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-white/50">
                  <div className="flex flex-wrap items-center gap-2">
                    {resolvedSeeds.length > 0 && (
                      <span className="inline-flex items-center gap-1.5">
                        <Tag className="h-3.5 w-3.5 text-white/40" />
                        Resolved {resolvedSeeds.length} seed{resolvedSeeds.length === 1 ? "" : "s"}
                      </span>
                    )}
                    {unresolvedSeeds.length > 0 && (
                      <span className="rounded-full border border-amber-400/30 bg-amber-500/10 px-2.5 py-0.5 text-amber-200">
                        Unresolved: {unresolvedSeeds.map((u) => u.value).join(", ")}
                      </span>
                    )}
                  </div>
                  {trace && (
                    <button
                      type="button"
                      onClick={() => setShowInspector(true)}
                      className="font-mono text-[11px] text-white/55 transition hover:text-white"
                    >
                      {trace.method} {trace.path.split("?")[0]} ·{" "}
                      {trace.serverTimingMs !== null
                        ? `${trace.serverTimingMs.toFixed(2)} ms`
                        : `${trace.clientMs.toFixed(0)} ms`}
                    </button>
                  )}
                </div>
              )}

              {/* Results Stage */}
              {mode === "recordings" && (
                <RecordingsList
                  items={recordings}
                  loading={loading}
                  onAddSeed={handleAddSeedFromResult}
                  onFindSimilar={handleFindSimilar}
                />
              )}
              {mode === "release_groups" && (
                <ReleaseGroupsGrid
                  items={releaseGroups}
                  loading={loading}
                  onAddSeed={handleAddSeedFromResult}
                  onFindSimilar={handleFindSimilar}
                />
              )}
              {mode === "artists" && (
                <ArtistsGrid
                  items={artists}
                  loading={loading}
                  onAddSeed={handleAddSeedFromResult}
                  onFindSimilar={handleFindSimilar}
                />
              )}
            </>
          )}
        </main>

        {/* Docked API Inspector */}
        {showInspector && (
          <>
            <div
              aria-hidden="true"
              onClick={() => setShowInspector(false)}
              className="fixed inset-0 z-20 bg-black/55 backdrop-blur-[2px] lg:hidden"
            />
            <div className="fixed inset-y-0 right-0 z-30 w-full max-w-md pt-14 lg:sticky lg:top-14 lg:z-10 lg:h-[calc(100vh-3.5rem)] lg:w-[420px] lg:pt-0">
              <ApiInspector
                trace={trace}
                apiKey={apiKey}
                onClose={() => setShowInspector(false)}
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
}

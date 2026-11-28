export type SeedKind = "artist" | "mood" | "genre" | "recording" | "release_group";
export type ViewMode = "recordings" | "release_groups" | "artists" | "resolve";

export interface UiSeed {
  id: string;
  kind: SeedKind;
  value: string;
  label?: string;
  weight: number;
}

export interface BundleStats {
  model_version: string;
  storage_format: string;
  dim: number;
  recordings: number;
  release_groups: number;
  studio_release_groups: number;
  artists: number;
  genres: number;
  vibe_loaded: boolean;
  acarec_loaded: boolean;
}

export interface HealthResponse {
  status: string;
  bundle: BundleStats;
  auth_enabled: boolean;
}

export interface GenreCount {
  genre: string;
  recording_count: number;
}

export interface ArtistRef {
  artist_mbid: string;
  name: string;
}

export interface RecordingItem {
  recording_mbid: string;
  isrc: string | null;
  work_mbid?: string | null;
  title: string;
  artists: ArtistRef[];
  release_group_mbid: string | null;
  release_group_title: string;
  genres: string[];
  audio_features: Record<string, number> | null;
  score: number;
}

export interface ReleaseGroupItem {
  release_group_mbid: string;
  upc: string | null;
  title: string;
  artist: string;
  artist_mbids: string[];
  primary_type: string | null;
  total_tracks: number | null;
  release_year: number | null;
  label: string | null;
  cohesion: number | null;
  score: number;
}

export interface ArtistItem {
  artist_mbid: string;
  name: string;
  genres: string[];
  followers: number | null;
  score: number;
}

export interface ResolvedSeedInfo {
  type: string;
  value: string;
  weight: number;
  basis: string;
  resolved_mbid: string | null;
}

export interface UnresolvedSeed {
  type: string;
  value: string;
}

export interface RecordingRecResponse {
  model_version: string;
  basis: string;
  resolved_seeds: ResolvedSeedInfo[];
  unresolved_seeds: UnresolvedSeed[];
  recordings: RecordingItem[];
}

export interface ReleaseGroupRecResponse {
  model_version: string;
  resolved_seeds: ResolvedSeedInfo[];
  unresolved_seeds: UnresolvedSeed[];
  release_groups: ReleaseGroupItem[];
}

export interface ArtistRecResponse {
  model_version: string;
  resolved_seeds: ResolvedSeedInfo[];
  unresolved_seeds: UnresolvedSeed[];
  artists: ArtistItem[];
}

export interface ResolveResultItem {
  type: string;
  value: string;
  resolved: boolean;
  canonical_mbid: string | null;
  basis: string | null;
}

export interface ResolveResponse {
  model_version: string;
  results: ResolveResultItem[];
}

export type SearchEntityType = "artist" | "release_group" | "recording";

export interface SearchArtistItem {
  artist_mbid: string;
  name: string;
  genres: string[];
  popularity: number;
}

export interface SearchReleaseGroupItem {
  release_group_mbid: string;
  title: string;
  artist: string;
  release_year: number | null;
  primary_type: string | null;
  popularity: number;
}

export interface SearchRecordingItem {
  recording_mbid: string;
  title: string;
  artists: string[];
  release_group_title: string;
  popularity: number;
}

export type SearchItem = SearchArtistItem | SearchReleaseGroupItem | SearchRecordingItem;

export interface SearchResponse {
  type: SearchEntityType;
  query: string;
  indexing: boolean;
  items: SearchItem[];
}

export async function searchCatalog(
  entityType: SearchEntityType,
  query: string,
  opts?: { apiKey?: string; limit?: number; signal?: AbortSignal },
): Promise<SearchResponse> {
  const headers: Record<string, string> = {};
  if (opts?.apiKey?.trim()) {
    headers["x-api-key"] = opts.apiKey.trim();
  }
  const params = new URLSearchParams({
    type: entityType,
    q: query,
    limit: String(opts?.limit ?? 8),
  });
  const res = await fetch(`/v1/search?${params.toString()}`, {
    method: "GET",
    headers,
    signal: opts?.signal,
  });
  if (!res.ok) {
    return { type: entityType, query, indexing: false, items: [] };
  }
  return (await res.json()) as SearchResponse;
}

export interface ApiTrace {
  method: "GET" | "POST";
  path: string;
  body?: unknown;
  status: number;
  serverTimingMs: number | null;
  clientMs: number;
  response: unknown;
}

function parseServerTiming(header: string | null): number | null {
  if (!header) return null;
  const m = header.match(/dur=([0-9.]+)/);
  return m ? Number.parseFloat(m[1]) : null;
}

export async function apiRequest<T>(
  method: "GET" | "POST",
  path: string,
  opts?: { body?: unknown; apiKey?: string },
): Promise<{ data: T; trace: ApiTrace }> {
  const headers: Record<string, string> = {};
  if (method === "POST") {
    headers["content-type"] = "application/json";
  }
  if (opts?.apiKey?.trim()) {
    headers["x-api-key"] = opts.apiKey.trim();
  }
  const t0 = performance.now();
  const res = await fetch(path, {
    method,
    headers,
    body: opts?.body !== undefined ? JSON.stringify(opts.body) : undefined,
  });
  const clientMs = performance.now() - t0;
  const serverTimingMs = parseServerTiming(res.headers.get("server-timing"));
  const json = await res.json().catch(() => ({}));
  const trace: ApiTrace = {
    method,
    path,
    body: opts?.body,
    status: res.status,
    serverTimingMs,
    clientMs,
    response: json,
  };
  if (!res.ok) {
    const msg =
      (json as { error?: { message?: string } })?.error?.message ||
      `HTTP ${res.status}`;
    throw Object.assign(new Error(msg), { trace });
  }
  return { data: json as T, trace };
}

export function buildCurl(trace: ApiTrace, apiKey?: string): string {
  const origin =
    typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const url = `${origin}${trace.path}`;
  const lines: string[] = [];
  if (trace.method === "GET") {
    lines.push(`curl "${url}"`);
  } else {
    lines.push(`curl -X POST "${url}"`);
    lines.push(`  -H 'content-type: application/json'`);
  }
  if (apiKey?.trim()) {
    lines.push(`  -H 'x-api-key: ${apiKey.trim()}'`);
  }
  if (trace.body !== undefined) {
    const payload = JSON.stringify(trace.body, null, 2).replace(/'/g, "'\\''");
    lines.push(`  -d '${payload}'`);
  }
  return lines.join(" \\\n");
}

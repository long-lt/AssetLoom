export interface ProjectProfile {
  project_id: string;
  name: string;
  style_guide_id: string;
  style_guide_version: string;
  style_keywords: string;
  target_engine: string;
  cell_size: number;
  fps: number;
  expected_roster_size: number;
  gpu_hour_budget: number;
  review_hour_budget: number;
  actions: string[];
  created_at: string;
}

export interface AssetVersion {
  asset_id: string;
  project_id: string;
  character_id: string | null;
  kind: "concept" | "character_master" | "edit" | "pose";
  status: "draft" | "approved";
  prompt_raw: string;
  prompt_sent: string;
  seed: number;
  provider: string;
  model: string;
  master_rev: number | null;
  master_sha256: string | null;
  parent_version_id: string | null;
  width: number;
  height: number;
  file_hash: string;
  created_at: string;
}

export interface JobRecord {
  job_id: string;
  project_id: string;
  character_id?: string | null;
  job_type: "concept" | "inpaint" | "pose";
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  result_asset_id: string | null;
  error_message: string | null;
  retry_of_job_id?: string | null;
  retried_to_job_id?: string | null;
  created_at: string;
  updated_at: string;
}

export interface JobListResponse {
  jobs: JobRecord[];
  total: number;
  limit: number | null;
  offset: number;
  has_more: boolean;
}

export interface ModelRec {
  model_id: string;
  display_name: string;
  tier_fit: string;
  precision: string;
  resolution: [number, number];
  steps: number;
  memory_flags: string[];
  commercial_license: string;
  reason: string;
  style_note: string;
}

export interface HardwareReport {
  hardware: {
    os_name: string;
    arch: string;
    cpu_name: string;
    cpu_cores: number;
    ram_gb: number | null;
    free_disk_gb: number;
    backend: string;
    gpu_name: string | null;
    vram_gb: number | null;
    is_unified_memory: boolean;
  };
  style: { id: string; label: string; game_fit: string };
  tier: { id: string; summary: string };
  recommendations: ModelRec[];
  warnings: string[];
  source?: "gpu_worker" | "local_backend";
  worker_url?: string;
}

export interface StudioPackageRecord {
  package_id: string;
  project_id: string;
  package_type: "atlas" | "vfx" | "nine_slice";
  character_id: string | null;
  source_asset_id: string | null;
  label: string;
  primary_sha256: string;
  urls: Record<string, string>;
  manifest: Record<string, unknown>;
  created_at: string;
}

export interface ExportRecord {
  export_id: string;
  asset_id: string;
  png_sha256: string;
  manifest_sha256: string;
  png_url: string;
  manifest_url: string;
  created_at: string;
}

export interface CharacterBible {
  character_id: string;
  project_id: string;
  name: string;
  canonical_prompt: string;
  locked_palette: string[];
  master_asset_id: string | null;
  turnaround_asset_ids: string[];
  notes: string;
}

export interface QAReport {
  passed: boolean;
  width: number;
  height: number;
  foreground_pixels: number;
  alpha_coverage: number;
  bbox: number[] | null;
  touches_edge: boolean;
  foot_offset_px: number | null;
  green_spill_pixels: number;
  silhouette_iou: number | null;
  reference_rgb_diff: number | null;
  embedding_similarity: number | null;
  embedding_method: string | null;
  outside_mask_rgb_diff: number | null;
  outside_mask_preserved: boolean | null;
  palette_distance: number | null;
  issues: string[];
}

export interface ProductionPlan {
  expected_roster_size: number;
  actions_count: number;
  keyframes_per_character: number;
  total_keyframes: number;
  estimated_gpu_hours: number;
  estimated_review_hours: number;
  gpu_hour_budget: number;
  review_hour_budget: number;
  atlas_uncompressed_mb_per_character: number;
  estimated_png_storage_gb: number;
  within_budget: boolean;
  warnings: string[];
}

export interface HealthInfo {
  status: string;
  db_path: string;
  gpu_worker: { reachable: boolean; url: string; error?: string };
}

async function handleJson<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export const api = {
  health: () => fetch("/api/health").then((r) => handleJson<HealthInfo>(r)),
  hardwareRecommendation: (style: string, refresh = false) =>
    fetch(`/api/hardware-recommendation?style=${encodeURIComponent(style)}&refresh=${refresh ? "true" : "false"}`).then(
      (r) => handleJson<HardwareReport>(r)
    ),
  listProjects: () =>
    fetch("/api/projects").then((r) => handleJson<{ projects: ProjectProfile[] }>(r)),
  createProject: (payload: Record<string, unknown>) =>
    fetch("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<ProjectProfile>(r)),
  listAssets: (projectId: string) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/assets`).then((r) =>
      handleJson<{ assets: AssetVersion[] }>(r)
    ),
  importAsset: (projectId: string, payload: Record<string, unknown>) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/assets/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<AssetVersion>(r)),
  approveAsset: (assetId: string, characterId?: string) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(characterId ? { character_id: characterId } : {}),
    }).then((r) => handleJson<AssetVersion>(r)),
  deleteDraftAsset: (assetId: string) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}`, { method: "DELETE" }).then((r) =>
      handleJson<{ deleted_asset_id: string; project_id: string }>(r)
    ),
  exportAsset: (
    assetId: string,
    pivot: { pivot_x: number; pivot_y: number } = { pivot_x: 0.5, pivot_y: 0.9375 }
  ) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pivot),
    }).then((r) => handleJson<{ export_id: string; png_sha256: string; manifest: Record<string, unknown> }>(r)),
  createJob: (projectId: string, payload: Record<string, unknown>) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<JobRecord>(r)),
  cancelJob: (jobId: string) =>
    fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }).then((r) =>
      handleJson<JobRecord>(r)
    ),
  retryJob: (jobId: string) =>
    fetch(`/api/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" }).then((r) =>
      handleJson<JobRecord>(r)
    ),
  listJobs: (projectId: string, opts?: { limit?: number; offset?: number }) => {
    const params = new URLSearchParams({ project_id: projectId });
    if (opts?.limit !== undefined) params.set("limit", String(opts.limit));
    if (opts?.offset !== undefined) params.set("offset", String(opts.offset));
    return fetch(`/api/jobs?${params.toString()}`).then((r) =>
      handleJson<JobListResponse>(r)
    );
  },
  listExports: (projectId: string) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/exports`).then((r) =>
      handleJson<{ exports: ExportRecord[] }>(r)
    ),
  listPackages: (projectId: string) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/packages`).then((r) =>
      handleJson<{ packages: StudioPackageRecord[] }>(r)
    ),
  runQa: (assetId: string, payload: Record<string, unknown>) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/qa`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<QAReport>(r)),
  recolorAsset: (assetId: string, payload: Record<string, unknown>) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/recolor`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<AssetVersion>(r)),
  cutoutAsset: (assetId: string, payload: { tolerance?: number; despill_green?: boolean } = {}) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/cutout`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<AssetVersion>(r)),
  listCharacters: (projectId: string) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/characters`).then((r) =>
      handleJson<{ characters: CharacterBible[] }>(r)
    ),
  upsertCharacter: (projectId: string, payload: Record<string, unknown>) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/characters`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<CharacterBible>(r)),
  getPlan: (projectId: string) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/plan`).then((r) =>
      handleJson<ProductionPlan>(r)
    ),
  packAtlas: (projectId: string, payload: Record<string, unknown>) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/atlas`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) =>
      handleJson<{
        atlas_id: string;
        png_sha256: string;
        png_url: string;
        manifest_url: string;
        manifest: Record<string, unknown>;
      }>(r)
    ),
  generateVfx: (projectId: string, payload: Record<string, unknown>) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/vfx`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) =>
      handleJson<{
        vfx_id: string;
        png_sha256: string;
        png_url: string;
        timing_url: string;
        timing: Record<string, unknown>;
      }>(r)
    ),
  sliceNine: (assetId: string, payload: Record<string, unknown>) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/nine-slice`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) =>
      handleJson<{
        slice_id: string;
        source_url: string;
        preview_url: string;
        manifest_url: string;
        manifest: Record<string, unknown>;
      }>(r)
    ),
};

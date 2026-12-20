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
  job_type: "concept" | "inpaint";
  status: "queued" | "running" | "succeeded" | "failed";
  result_asset_id: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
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
  approveAsset: (assetId: string) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/approve`, { method: "POST" }).then((r) =>
      handleJson<AssetVersion>(r)
    ),
  exportAsset: (assetId: string) =>
    fetch(`/api/assets/${encodeURIComponent(assetId)}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pivot_x: 0.5, pivot_y: 0.9375 }),
    }).then((r) => handleJson<{ export_id: string; png_sha256: string; manifest: Record<string, unknown> }>(r)),
  createJob: (projectId: string, payload: Record<string, unknown>) =>
    fetch(`/api/projects/${encodeURIComponent(projectId)}/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => handleJson<JobRecord>(r)),
  listJobs: (projectId: string) =>
    fetch(`/api/jobs?project_id=${encodeURIComponent(projectId)}`).then((r) =>
      handleJson<{ jobs: JobRecord[] }>(r)
    ),
};

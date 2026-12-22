export type ProjectPresetId = "neutral" | "su_viet";

export interface ProjectFormPreset {
  id: ProjectPresetId;
  projectId: string;
  projectName: string;
  style: "cel_shading" | "painterly" | "chibi" | "pixel_art";
  engine: "Godot 4" | "Unity" | "cocos2d-x";
  cellSize: number;
  fps: number;
  rosterSize: number;
  gpuBudget: number;
  reviewBudget: number;
  prompt: string;
  characterId: string;
  characterName: string;
  characterPrompt: string;
  vfxSkill: string;
}

export const NEUTRAL_PROJECT_DEFAULTS: ProjectFormPreset = {
  id: "neutral",
  projectId: "my_game_project",
  projectName: "New 2D Game Project",
  style: "cel_shading",
  engine: "Godot 4",
  cellSize: 256,
  fps: 12,
  rosterSize: 10,
  gpuBudget: 10,
  reviewBudget: 5,
  prompt: "2D game character hero, full body, clean silhouette, cel-shaded style",
  characterId: "hero_01",
  characterName: "Hero Character",
  characterPrompt: "full-body 2D game hero, stylized armor, clean silhouette",
  vfxSkill: "Arcane Slash",
};

export const SU_VIET_SAMPLE_PRESET: ProjectFormPreset = {
  id: "su_viet",
  projectId: "svhk_pilot",
  projectName: "Sử Việt: Hào Kiệt",
  style: "painterly",
  engine: "Godot 4",
  cellSize: 320,
  fps: 20,
  rosterSize: 10,
  gpuBudget: 10,
  reviewBudget: 5,
  prompt: "Vietnamese historical general, painterly 2D mobile game concept",
  characterId: "VN-029",
  characterName: "Lý Thường Kiệt",
  characterPrompt: "Vietnamese Song-era general, teal armor, antique bronze sword",
  vfxSkill: "Nam Quốc Sơn Hà",
};

export const PROJECT_STYLE_OPTIONS: ReadonlyArray<{
  id: ProjectFormPreset["style"];
  label: string;
}> = [
  { id: "cel_shading", label: "Cel-Shading" },
  { id: "painterly", label: "Painterly" },
  { id: "chibi", label: "Chibi" },
  { id: "pixel_art", label: "Pixel Art" },
];

export function getProjectPreset(id: ProjectPresetId): ProjectFormPreset {
  return id === "su_viet" ? SU_VIET_SAMPLE_PRESET : NEUTRAL_PROJECT_DEFAULTS;
}

export interface CreateProjectDraft {
  projectId: string;
  projectName: string;
  style: string;
  engine: string;
  cellSize: number;
  fps: number;
  rosterSize: number;
  gpuBudget: number;
  reviewBudget: number;
}

export interface IndependentStyleState {
  advisorStyle: string;
  createDraft: CreateProjectDraft;
}

export function createProjectDraftFromPreset(id: ProjectPresetId): CreateProjectDraft {
  const preset = getProjectPreset(id);
  return {
    projectId: preset.projectId,
    projectName: preset.projectName,
    style: preset.style,
    engine: preset.engine,
    cellSize: preset.cellSize,
    fps: preset.fps,
    rosterSize: preset.rosterSize,
    gpuBudget: preset.gpuBudget,
    reviewBudget: preset.reviewBudget,
  };
}

export function createInitialStyleState(): IndependentStyleState {
  return {
    advisorStyle: NEUTRAL_PROJECT_DEFAULTS.style,
    createDraft: createProjectDraftFromPreset("neutral"),
  };
}

export function applyAdvisorStyle(
  state: IndependentStyleState,
  advisorStyle: string,
): IndependentStyleState {
  return {
    ...state,
    advisorStyle,
  };
}

export function applyProjectStyle(
  state: IndependentStyleState,
  projectStyle: string,
): IndependentStyleState {
  return {
    ...state,
    createDraft: {
      ...state.createDraft,
      style: projectStyle,
    },
  };
}

export function applyProjectPreset(
  state: IndependentStyleState,
  presetId: ProjectPresetId,
): IndependentStyleState {
  return {
    ...state,
    createDraft: createProjectDraftFromPreset(presetId),
  };
}

export type CreateProjectPayload = {
  project_id: string;
  name: string;
  style_guide_id: string;
  style_keywords: string;
  target_engine: string;
  cell_size: number;
  fps: number;
  expected_roster_size: number;
  gpu_hour_budget: number;
  review_hour_budget: number;
};

export function buildCreateProjectPayload(draft: CreateProjectDraft): CreateProjectPayload {
  const style = draft.style.trim() || NEUTRAL_PROJECT_DEFAULTS.style;
  return {
    project_id: draft.projectId.trim(),
    name: draft.projectName.trim(),
    style_guide_id: style,
    style_keywords: style,
    target_engine: draft.engine,
    cell_size: draft.cellSize,
    fps: draft.fps,
    expected_roster_size: draft.rosterSize,
    gpu_hour_budget: draft.gpuBudget,
    review_hour_budget: draft.reviewBudget,
  };
}

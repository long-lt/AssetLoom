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

export function getProjectPreset(id: ProjectPresetId): ProjectFormPreset {
  return id === "su_viet" ? SU_VIET_SAMPLE_PRESET : NEUTRAL_PROJECT_DEFAULTS;
}

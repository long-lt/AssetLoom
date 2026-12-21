import { create } from "zustand";
import {
  api,
  AssetVersion,
  CharacterBible,
  ExportRecord,
  JobRecord,
  ProductionPlan,
  ProjectProfile,
  StudioPackageRecord,
} from "./api";
import { isCurrentRefresh, shouldHandleProjectEvent } from "./uiState";

export type NoticeMessage = { kind: "info" | "error"; text: string } | null;

interface StudioState {
  projects: ProjectProfile[];
  activeProjectId: string;
  assets: AssetVersion[];
  jobs: JobRecord[];
  exportsList: ExportRecord[];
  packagesList: StudioPackageRecord[];
  characters: CharacterBible[];
  plan: ProductionPlan | null;
  selectedAssetId: string | null;
  activeCharacterId: string;
  filterByCharacter: boolean;
  assetFilter: "all" | "draft" | "approved";
  pivotX: number;
  pivotY: number;
  notice: NoticeMessage;
  _refreshReqId: number;

  setProjects: (projects: ProjectProfile[]) => void;
  setActiveProjectId: (projectId: string) => void;
  setSelectedAssetId: (assetId: string | null) => void;
  setActiveCharacterId: (characterId: string) => void;
  setFilterByCharacter: (enabled: boolean) => void;
  setAssetFilter: (filter: "all" | "draft" | "approved") => void;
  setPivotX: (x: number) => void;
  setPivotY: (y: number) => void;
  setNotice: (notice: NoticeMessage) => void;
  refreshProjectData: (projectId?: string) => Promise<void>;
  handleSseEvent: (eventType: string, rawData: string) => Promise<void>;
}

export const useStudioStore = create<StudioState>((set, get) => ({
  projects: [],
  activeProjectId: "",
  assets: [],
  jobs: [],
  exportsList: [],
  packagesList: [],
  characters: [],
  plan: null,
  selectedAssetId: null,
  activeCharacterId: "VN-029",
  filterByCharacter: false,
  assetFilter: "all",
  pivotX: 0.5,
  pivotY: 0.9375,
  notice: null,
  _refreshReqId: 0,

  setProjects: (projects) => set({ projects }),
  setActiveProjectId: (projectId) =>
    set({
      activeProjectId: projectId,
      selectedAssetId: null,
    }),
  setSelectedAssetId: (assetId) => set({ selectedAssetId: assetId }),
  setActiveCharacterId: (characterId) => set({ activeCharacterId: characterId }),
  setFilterByCharacter: (enabled) => set({ filterByCharacter: enabled }),
  setAssetFilter: (filter) => set({ assetFilter: filter }),
  setPivotX: (x) => set({ pivotX: Math.min(1, Math.max(0, Number.isFinite(x) ? x : 0.5)) }),
  setPivotY: (y) => set({ pivotY: Math.min(1, Math.max(0, Number.isFinite(y) ? y : 0.9375)) }),
  setNotice: (notice) => set({ notice }),

  refreshProjectData: async (explicitProjectId?: string) => {
    const projectId = explicitProjectId ?? get().activeProjectId;
    if (!projectId) return;
    const reqId = get()._refreshReqId + 1;
    set({ _refreshReqId: reqId });

    const [aRes, jRes, eRes, pkgRes, cRes, pRes] = await Promise.all([
      api.listAssets(projectId),
      api.listJobs(projectId),
      api.listExports(projectId),
      api.listPackages(projectId),
      api.listCharacters(projectId),
      api.getPlan(projectId),
    ]);

    const cur = get();
    if (!isCurrentRefresh(reqId, cur._refreshReqId, projectId, cur.activeProjectId)) {
      return;
    }

    const curSel = cur.selectedAssetId;
    const stillExists = curSel ? aRes.assets.some((a) => a.asset_id === curSel) : false;
    set({
      assets: aRes.assets,
      jobs: jRes.jobs,
      exportsList: eRes.exports,
      packagesList: pkgRes.packages,
      characters: cRes.characters,
      plan: pRes,
      selectedAssetId: stillExists
        ? curSel
        : aRes.assets.length > 0
        ? aRes.assets[aRes.assets.length - 1].asset_id
        : null,
    });
  },

  handleSseEvent: async (eventType: string, rawData: string) => {
    const projectId = get().activeProjectId;
    if (!projectId) return;
    let payload: { project_id?: string | null; status?: string } | null = null;
    try {
      payload = rawData ? JSON.parse(rawData) : null;
    } catch {
      payload = null;
    }
    if (!shouldHandleProjectEvent(projectId, payload)) {
      return;
    }

    // Targeted partial refresh by event type to avoid 6-endpoint stampedes
    if (eventType === "job_updated") {
      const needAssets = payload?.status === "succeeded";
      const [jRes, aRes] = await Promise.all([
        api.listJobs(projectId),
        needAssets ? api.listAssets(projectId) : Promise.resolve(null),
      ]);
      if (get().activeProjectId !== projectId) return;
      if (aRes) {
        const curSel = get().selectedAssetId;
        const stillExists = curSel ? aRes.assets.some((a) => a.asset_id === curSel) : false;
        set({
          jobs: jRes.jobs,
          assets: aRes.assets,
          selectedAssetId: stillExists
            ? curSel
            : aRes.assets.length > 0
            ? aRes.assets[aRes.assets.length - 1].asset_id
            : null,
        });
      } else {
        set({ jobs: jRes.jobs });
      }
      return;
    }

    if (eventType === "asset_created" || eventType === "asset_approved" || eventType === "asset_deleted") {
      const aRes = await api.listAssets(projectId);
      if (get().activeProjectId !== projectId) return;
      const curSel = get().selectedAssetId;
      const stillExists = curSel ? aRes.assets.some((a) => a.asset_id === curSel) : false;
      set({
        assets: aRes.assets,
        selectedAssetId: stillExists
          ? curSel
          : aRes.assets.length > 0
          ? aRes.assets[aRes.assets.length - 1].asset_id
          : null,
      });
      return;
    }

    if (eventType === "asset_exported") {
      const eRes = await api.listExports(projectId);
      if (get().activeProjectId === projectId) set({ exportsList: eRes.exports });
      return;
    }

    if (eventType === "package_created") {
      const pkgRes = await api.listPackages(projectId);
      if (get().activeProjectId === projectId) set({ packagesList: pkgRes.packages });
      return;
    }

    await get().refreshProjectData(projectId);
  },
}));

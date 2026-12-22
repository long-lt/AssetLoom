import { ChangeEvent, FormEvent, useEffect, useState } from "react";
import { api, HardwareReport, HealthInfo, ModelRec } from "./api";
import { HardwareAdvisorPanel } from "./components/HardwareAdvisorPanel";
import { MaskCanvas, MaskSelection } from "./components/MaskCanvas";
import { PhaseToolsPanel } from "./components/PhaseToolsPanel";
import { ProjectCreateForm } from "./components/ProjectCreateForm";
import { VersionCompare } from "./components/VersionCompare";
import {
  buildCreateProjectPayload,
  getProjectPreset,
  NEUTRAL_PROJECT_DEFAULTS,
} from "./projectPresets";
import { useStudioStore } from "./store";

const DEFAULT_ACTIONS = ["idle", "attack", "skill", "hit", "victory", "death"];

export default function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [sseConnected, setSseConnected] = useState(false);
  const [hwStyle, setHwStyle] = useState<string>(NEUTRAL_PROJECT_DEFAULTS.style);
  const [hwReport, setHwReport] = useState<HardwareReport | null>(null);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [poseAction, setPoseAction] = useState("attack");

  const [newProjId, setNewProjId] = useState(NEUTRAL_PROJECT_DEFAULTS.projectId);
  const [newProjName, setNewProjName] = useState(NEUTRAL_PROJECT_DEFAULTS.projectName);
  const [newProjectStyle, setNewProjectStyle] = useState<string>(NEUTRAL_PROJECT_DEFAULTS.style);
  const [newEngine, setNewEngine] = useState<string>(NEUTRAL_PROJECT_DEFAULTS.engine);
  const [newCellSize, setNewCellSize] = useState(NEUTRAL_PROJECT_DEFAULTS.cellSize);
  const [newFps, setNewFps] = useState(NEUTRAL_PROJECT_DEFAULTS.fps);
  const [newRosterSize, setNewRosterSize] = useState(NEUTRAL_PROJECT_DEFAULTS.rosterSize);
  const [newGpuBudget, setNewGpuBudget] = useState(NEUTRAL_PROJECT_DEFAULTS.gpuBudget);
  const [newReviewBudget, setNewReviewBudget] = useState(NEUTRAL_PROJECT_DEFAULTS.reviewBudget);
  const [prompt, setPrompt] = useState(NEUTRAL_PROJECT_DEFAULTS.prompt);
  const [negativePrompt, setNegativePrompt] = useState(
    "backdrop, ground shadow, cropped feet, blurry, watermark, text"
  );
  const [seed, setSeed] = useState(101);
  const [featherPx, setFeatherPx] = useState(4);
  const [retryingJobIds, setRetryingJobIds] = useState<Record<string, boolean>>({});
  const [maskSel, setMaskSel] = useState<MaskSelection>({
    mode: "brush",
    maskBox: null,
    maskB64: null,
  });

  const {
    projects,
    activeProjectId,
    assets,
    jobs,
    jobsTotal,
    jobsLimit,
    jobsOffset,
    jobsHasMore,
    exportsList,
    packagesList,
    characters,
    plan,
    selectedAssetId,
    activeCharacterId,
    filterByCharacter,
    assetFilter,
    pivotX,
    pivotY,
    notice,
    setProjects,
    setActiveProjectId,
    setSelectedAssetId,
    setActiveCharacterId,
    setFilterByCharacter,
    setAssetFilter,
    setPivotX,
    setPivotY,
    setNotice,
    loadJobsPage,
    refreshProjectData,
    handleSseEvent,
  } = useStudioStore();

  const activeProject = projects.find((p) => p.project_id === activeProjectId) ?? null;
  const projectActions =
    activeProject && activeProject.actions.length > 0 ? activeProject.actions : DEFAULT_ACTIONS;
  const selectedAsset = assets.find((a) => a.asset_id === selectedAssetId) ?? null;

  useEffect(() => {
    if (!projectActions.includes(poseAction)) {
      setPoseAction(projectActions.includes("attack") ? "attack" : projectActions[0]);
    }
  }, [projectActions, poseAction]);

  async function loadHardware(style: string, refresh = false) {
    try {
      const rep = await api.hardwareRecommendation(style, refresh);
      setHwReport(rep);
      if (!selectedModelId && rep.recommendations.length > 0) {
        setSelectedModelId(rep.recommendations[0].model_id);
      }
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  useEffect(() => {
    const checkHealth = () => api.health().then(setHealth).catch(() => {});
    checkHealth();
    const healthTimer = window.setInterval(checkHealth, 15000);
    loadHardware(hwStyle, false);
    api
      .listProjects()
      .then((res) => {
        setProjects(res.projects);
        if (res.projects.length > 0) {
          setActiveProjectId(res.projects[0].project_id);
        }
      })
      .catch((err) => setNotice({ kind: "error", text: (err as Error).message }));

    const es = new EventSource("/api/events");
    let sseDisconnected = false;
    es.addEventListener("connected", () => {
      setSseConnected(true);
      if (sseDisconnected) {
        sseDisconnected = false;
        useStudioStore.getState().refreshProjectData().catch(() => {});
      }
    });
    es.onerror = () => {
      sseDisconnected = true;
      setSseConnected(false);
    };
    const sseTypes = [
      "job_updated",
      "asset_created",
      "asset_approved",
      "asset_deleted",
      "asset_exported",
      "package_created",
    ] as const;
    for (const evt of sseTypes) {
      es.addEventListener(evt, (e) => {
        const msg = e as MessageEvent<string>;
        useStudioStore.getState().handleSseEvent(evt, msg.data).catch(() => {});
      });
    }
    return () => {
      window.clearInterval(healthTimer);
      es.close();
    };
  }, []);

  useEffect(() => {
    if (activeProjectId) {
      refreshProjectData(activeProjectId).catch((err) =>
        setNotice({ kind: "error", text: (err as Error).message })
      );
    }
  }, [activeProjectId]);

  async function handleCreateProject(e: FormEvent) {
    e.preventDefault();
    try {
      const created = await api.createProject(
        buildCreateProjectPayload({
          projectId: newProjId,
          projectName: newProjName,
          style: newProjectStyle,
          engine: newEngine,
          cellSize: newCellSize,
          fps: newFps,
          rosterSize: newRosterSize,
          gpuBudget: newGpuBudget,
          reviewBudget: newReviewBudget,
        }),
      );
      setProjects([...projects, created]);
      setActiveProjectId(created.project_id);
      setNotice({ kind: "info", text: `Đã tạo dự án ${created.project_id}.` });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  async function handleImportPng(e: ChangeEvent<HTMLInputElement>) {
    const inputEl = e.target;
    const file = inputEl.files?.[0];
    if (!file || !activeProjectId) {
      inputEl.value = "";
      return;
    }
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const b64 = String(reader.result || "").split(",")[1];
        const created = await api.importAsset(activeProjectId, {
          kind: "concept",
          character_id: activeCharacterId.trim() || undefined,
          image_b64: b64,
          prompt_raw: file.name,
          seed,
          provider: "imported_file",
          model: "local_png",
        });
        await refreshProjectData(activeProjectId);
        setSelectedAssetId(created.asset_id);
        setNotice({
          kind: "info",
          text: `Đã nhập nháp ${created.asset_id} (SHA-256: ${created.file_hash.slice(0, 10)}...).`,
        });
      } catch (err) {
        setNotice({ kind: "error", text: (err as Error).message });
      } finally {
        inputEl.value = "";
      }
    };
    reader.readAsDataURL(file);
  }

  async function handleSubmitJob(jobType: "concept" | "inpaint" | "pose") {
    if (!activeProjectId) return;
    try {
      const targetCid = activeCharacterId.trim();
      const payload: Record<string, unknown> = {
        job_type: jobType,
        character_id: targetCid || undefined,
        prompt,
        negative_prompt: negativePrompt,
        style: hwStyle,
        seed,
        model_id: selectedModelId || undefined,
      };
      if (jobType === "pose") {
        const bibleMasterId = targetCid
          ? characters.find((c) => c.character_id === targetCid)?.master_asset_id ?? null
          : null;
        const matchingApproved = assets.filter(
          (a) =>
            a.status === "approved" &&
            (!targetCid || a.character_id === targetCid || (!a.character_id && a.asset_id === bibleMasterId))
        );
        const master =
          selectedAsset?.status === "approved" &&
          (!targetCid || !selectedAsset.character_id || selectedAsset.character_id === targetCid)
            ? selectedAsset
            : (bibleMasterId ? matchingApproved.find((a) => a.asset_id === bibleMasterId) : undefined) ??
              matchingApproved[matchingApproved.length - 1];
        if (!master) {
          throw new Error(
            targetCid
              ? `Chưa có Character Master (Approved) cho nhân vật ${targetCid}. Hãy duyệt Master cho ${targetCid} trước.`
              : "Cần khóa ít nhất một Character Master (Approved) trước khi tạo Pose."
          );
        }
        payload.master_asset_id = master.asset_id;
        payload.action = poseAction;
      } else if (jobType === "inpaint") {
        if (!selectedAsset) throw new Error("Hãy chọn một ảnh gốc trước khi inpaint.");
        if (!maskSel.maskBox && !maskSel.maskB64) {
          throw new Error("Hãy vẽ vùng mask trên Canvas trước khi inpaint.");
        }
        payload.source_asset_id = selectedAsset.asset_id;
        payload.mask_box = maskSel.maskBox;
        payload.mask_b64 = maskSel.maskB64;
        payload.feather_px = featherPx;
      }
      const job = await api.createJob(activeProjectId, payload);
      setNotice({ kind: "info", text: `Đã đưa job ${job.job_id} (${jobType}) vào hàng đợi.` });
      await refreshProjectData(activeProjectId);
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  async function handleApprove(assetId: string) {
    try {
      const targetAsset = assets.find((a) => a.asset_id === assetId);
      const cid = targetAsset?.character_id || activeCharacterId.trim() || undefined;
      const approved = await api.approveAsset(assetId, cid);
      await refreshProjectData(activeProjectId);
      setSelectedAssetId(approved.asset_id);
      setNotice({
        kind: "info",
        text: `Đã khóa Mẫu Chuẩn${approved.character_id ? ` [${approved.character_id}]` : ""} (master_rev=${approved.master_rev}).`,
      });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  async function handleDeleteDraft(assetId: string) {
    try {
      await api.deleteDraftAsset(assetId);
      await refreshProjectData(activeProjectId);
      setNotice({ kind: "info", text: `Đã xóa bản nháp ${assetId}.` });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  async function handleCancelJob(jobId: string) {
    try {
      await api.cancelJob(jobId);
      await refreshProjectData(activeProjectId);
      setNotice({ kind: "info", text: `Đã hủy job ${jobId}.` });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  async function handleRetryJob(jobId: string) {
    if (retryingJobIds[jobId]) return;
    setRetryingJobIds((prev) => ({ ...prev, [jobId]: true }));
    try {
      const retried = await api.retryJob(jobId);
      await refreshProjectData(activeProjectId);
      setNotice({ kind: "info", text: `Đã thử lại job ${jobId} → ${retried.job_id}.` });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    } finally {
      setRetryingJobIds((prev) => {
        const next = { ...prev };
        delete next[jobId];
        return next;
      });
    }
  }

  async function handleExport(assetId: string) {
    try {
      const exp = await api.exportAsset(assetId, { pivot_x: pivotX, pivot_y: pivotY });
      await refreshProjectData(activeProjectId);
      setNotice({
        kind: "info",
        text: `Đã xuất ${exp.export_id} (pivot=${pivotX},${pivotY} · SHA-256: ${exp.png_sha256.slice(0, 12)}...).`,
      });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  const visibleAssets = assets
    .filter((a) => assetFilter === "all" || a.status === assetFilter)
    .filter((a) => !filterByCharacter || !activeCharacterId.trim() || a.character_id === activeCharacterId.trim());

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 px-6 py-3">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-bold tracking-tight">
              AssetLoom — 2D Game Asset Production Studio
            </h1>
            <p className="text-xs text-slate-400">
              SQLite WAL · SHA-256 Blob Store · Konva Mask Canvas · Hardware-Aware GPU Worker
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span
              className={`rounded-full px-2.5 py-1 font-medium ${
                sseConnected ? "bg-emerald-950 text-emerald-300" : "bg-slate-800 text-slate-400"
              }`}
            >
              SSE: {sseConnected ? "Đang kết nối" : "Ngắt"}
            </span>
            <span
              className={`rounded-full px-2.5 py-1 font-medium ${
                health?.gpu_worker.reachable
                  ? "bg-emerald-950 text-emerald-300"
                  : "bg-amber-950 text-amber-300"
              }`}
            >
              GPU Worker: {health?.gpu_worker.reachable ? "Sẵn sàng" : "Chưa kết nối"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-4 p-6">
        {notice && (
          <div
            className={`rounded-lg border px-4 py-2.5 text-xs ${
              notice.kind === "error"
                ? "border-rose-500/40 bg-rose-950/40 text-rose-200"
                : "border-sky-500/40 bg-sky-950/40 text-sky-200"
            }`}
          >
            {notice.text}
          </div>
        )}

        <HardwareAdvisorPanel
          report={hwReport}
          style={hwStyle}
          onStyleChange={(s) => {
            setHwStyle(s);
            loadHardware(s, false);
          }}
          onRefresh={() => loadHardware(hwStyle, true)}
          onSelectModel={(rec: ModelRec) => setSelectedModelId(rec.model_id)}
          selectedModelId={selectedModelId}
        />

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="flex flex-wrap items-end gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300">
                  Production Profile đang làm việc
                </label>
                <select
                  value={activeProjectId}
                  onChange={(e) => setActiveProjectId(e.target.value)}
                  className="mt-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs"
                >
                  {projects.length === 0 && <option value="">— Chưa có dự án —</option>}
                  {projects.map((p) => (
                    <option key={p.project_id} value={p.project_id}>
                      {p.project_id} — {p.name} ({p.target_engine}, {p.cell_size}px, {p.fps}fps)
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-end gap-2 text-xs">
                <div>
                  <label className="block text-slate-400">Pivot X</label>
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={pivotX}
                    onChange={(e) => setPivotX(Number(e.target.value))}
                    className="mt-1 w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
                  />
                </div>
                <div>
                  <label className="block text-slate-400">Pivot Y</label>
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.0025}
                    value={pivotY}
                    onChange={(e) => setPivotY(Number(e.target.value))}
                    className="mt-1 w-24 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
                  />
                </div>
              </div>
            </div>

            <ProjectCreateForm
              projectId={newProjId}
              projectName={newProjName}
              style={newProjectStyle}
              engine={newEngine}
              cellSize={newCellSize}
              fps={newFps}
              rosterSize={newRosterSize}
              gpuBudget={newGpuBudget}
              reviewBudget={newReviewBudget}
              onProjectIdChange={setNewProjId}
              onProjectNameChange={setNewProjName}
              onStyleChange={setNewProjectStyle}
              onEngineChange={setNewEngine}
              onCellSizeChange={setNewCellSize}
              onFpsChange={setNewFps}
              onRosterSizeChange={setNewRosterSize}
              onGpuBudgetChange={setNewGpuBudget}
              onReviewBudgetChange={setNewReviewBudget}
              onLoadSuVietSample={() => {
                const preset = getProjectPreset("su_viet");
                setNewProjId(preset.projectId);
                setNewProjName(preset.projectName);
                setNewProjectStyle(preset.style);
                setNewEngine(preset.engine);
                setNewCellSize(preset.cellSize);
                setNewFps(preset.fps);
                setNewRosterSize(preset.rosterSize);
                setNewGpuBudget(preset.gpuBudget);
                setNewReviewBudget(preset.reviewBudget);
                setPrompt(preset.prompt);
                setActiveCharacterId(preset.characterId);
                setNotice({ kind: "info", text: "Đã nạp mẫu Sử Việt (chưa tự tạo dự án)." });
              }}
              onSubmit={handleCreateProject}
            />
          </div>
        </section>

        <div className="grid gap-4 lg:grid-cols-2">
          <MaskCanvas
            imageUrl={selectedAsset ? `/api/assets/${selectedAsset.asset_id}/blob` : null}
            imageWidth={selectedAsset?.width ?? 0}
            imageHeight={selectedAsset?.height ?? 0}
            featherPx={featherPx}
            onFeatherChange={setFeatherPx}
            onMaskChange={setMaskSel}
          />

          <div className="space-y-4">
            <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h2 className="text-sm font-semibold text-slate-100">
                Sinh ảnh AI / Sửa vùng Inpaint / Nhập ảnh thật
              </h2>
              <div className="mt-3 space-y-2.5 text-xs">
                <div>
                  <label className="block text-slate-400">
                    Prompt
                  </label>
                  <textarea
                    rows={2}
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    placeholder="Enter prompt (any language supported)"
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="block text-slate-400">
                    Negative Prompt
                  </label>
                  <input
                    value={negativePrompt}
                    onChange={(e) => setNegativePrompt(e.target.value)}
                    placeholder="blurry, cropped feet, extra limbs, watermark, text"
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-100"
                  />
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-1.5 text-slate-400">
                    Mã NV
                    <input
                      value={activeCharacterId}
                      onChange={(e) => setActiveCharacterId(e.target.value)}
                      placeholder="vd: hero_01"
                      list="character-bible-ids"
                      className="w-28 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-slate-100"
                    />
                    <datalist id="character-bible-ids">
                      {characters.map((c) => (
                        <option key={c.character_id} value={c.character_id}>
                          {c.name}
                        </option>
                      ))}
                    </datalist>
                  </label>
                  <label className="flex items-center gap-1.5 text-slate-400">
                    Seed
                    <input
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(Number(e.target.value))}
                      className="w-24 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100"
                    />
                  </label>
                  <label className="cursor-pointer rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 font-medium hover:bg-slate-700">
                    Nhập PNG thật vào Draft
                    <input type="file" accept="image/png" onChange={handleImportPng} className="hidden" />
                  </label>
                </div>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    disabled={!activeProjectId}
                    onClick={() => handleSubmitJob("concept")}
                    className="rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-40"
                  >
                    Gửi Job Concept (GPU Worker)
                  </button>
                  <button
                    type="button"
                    disabled={!activeProjectId || !selectedAsset}
                    onClick={() => handleSubmitJob("inpaint")}
                    className="rounded-lg bg-violet-600 px-3 py-1.5 font-medium text-white hover:bg-violet-500 disabled:opacity-40"
                  >
                    Gửi Job Inpaint theo Mask
                  </button>
                  <select
                    value={poseAction}
                    onChange={(e) => setPoseAction(e.target.value)}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                  >
                    {projectActions.map((act) => (
                      <option key={act} value={act}>
                        {act}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={!activeProjectId}
                    onClick={() => handleSubmitJob("pose")}
                    className="rounded-lg bg-fuchsia-600 px-3 py-1.5 font-medium text-white hover:bg-fuchsia-500 disabled:opacity-40"
                  >
                    Gửi Job Pose bám Master
                  </button>
                </div>
              </div>
            </section>

            <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-100">
                  Asset Versions &amp; Hàng đợi duyệt ({assets.length})
                </h2>
                <div className="flex flex-wrap items-center gap-1 text-[11px]">
                  {activeCharacterId.trim() && (
                    <button
                      type="button"
                      onClick={() => setFilterByCharacter(!filterByCharacter)}
                      className={`rounded px-2 py-0.5 font-mono font-medium ${
                        filterByCharacter
                          ? "bg-emerald-600 text-white"
                          : "bg-slate-800 text-emerald-300 hover:bg-slate-700"
                      }`}
                    >
                      NV: {activeCharacterId.trim()}
                    </button>
                  )}
                  {(
                    [
                      ["all", `Tất cả (${assets.length})`],
                      ["draft", `Chờ duyệt (${assets.filter((a) => a.status === "draft").length})`],
                      ["approved", `Đã duyệt (${assets.filter((a) => a.status === "approved").length})`],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setAssetFilter(key)}
                      className={`rounded px-2 py-0.5 font-medium ${
                        assetFilter === key
                          ? "bg-sky-600 text-white"
                          : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="mt-2 max-h-56 space-y-2 overflow-y-auto text-xs">
                {visibleAssets.length === 0 && (
                  <p className="text-slate-500">Không có asset nào trong mục này.</p>
                )}
                {visibleAssets.map((a) => (
                  <div
                    key={a.asset_id}
                    onClick={() => setSelectedAssetId(a.asset_id)}
                    className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg border p-2 ${
                      selectedAssetId === a.asset_id
                        ? "border-sky-500 bg-sky-950/30"
                        : "border-slate-800 bg-slate-950/60"
                    }`}
                  >
                    <div>
                      <span
                        className={`mr-1.5 rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                          a.status === "approved"
                            ? "bg-emerald-950 text-emerald-300"
                            : "bg-slate-800 text-slate-300"
                        }`}
                      >
                        {a.status}
                      </span>
                      {a.character_id && (
                        <span className="mr-1.5 rounded bg-indigo-950 px-1.5 py-0.5 font-mono text-[10px] text-indigo-300">
                          {a.character_id}
                        </span>
                      )}
                      <span className="font-mono text-slate-200">{a.asset_id}</span>
                      <span className="ml-2 text-slate-400">
                        {a.kind} · {a.width}×{a.height}
                        {a.master_rev ? ` · rev ${a.master_rev}` : ""}
                      </span>
                    </div>
                    <div className="flex gap-1.5">
                      {a.status === "draft" && (
                        <>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleApprove(a.asset_id);
                            }}
                            className="rounded bg-emerald-600 px-2 py-1 text-[11px] text-white hover:bg-emerald-500"
                          >
                            Khóa Master
                          </button>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDeleteDraft(a.asset_id);
                            }}
                            className="rounded border border-rose-500/40 bg-rose-950/50 px-2 py-1 text-[11px] text-rose-200 hover:bg-rose-900/60"
                          >
                            Xóa nháp
                          </button>
                        </>
                      )}
                      {a.status === "approved" && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleExport(a.asset_id);
                          }}
                          className="rounded bg-amber-600 px-2 py-1 text-[11px] text-white hover:bg-amber-500"
                        >
                          Xuất PNG+JSON
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-100">
                  Hàng đợi Job Realtime ({jobsTotal > 0 ? `${jobs.length}/${jobsTotal}` : jobs.length})
                </h2>
                {(jobsTotal > jobsLimit || jobsOffset > 0) && (
                  <div className="flex items-center gap-2 text-[11px] text-slate-300">
                    <button
                      type="button"
                      data-testid="jobs-prev-page"
                      disabled={jobsOffset <= 0}
                      onClick={() => loadJobsPage(Math.max(0, jobsOffset - jobsLimit)).catch(() => {})}
                      className="rounded border border-slate-700 bg-slate-800 px-2 py-0.5 hover:bg-slate-700 disabled:opacity-40"
                    >
                      Trang trước
                    </button>
                    <span data-testid="jobs-page-range" className="font-mono text-slate-400">
                      Hiển thị {jobs.length > 0 ? jobsOffset + 1 : 0}–{jobsOffset + jobs.length} / {jobsTotal}
                    </span>
                    <button
                      type="button"
                      data-testid="jobs-next-page"
                      disabled={!jobsHasMore}
                      onClick={() => loadJobsPage(jobsOffset + jobsLimit).catch(() => {})}
                      className="rounded border border-slate-700 bg-slate-800 px-2 py-0.5 hover:bg-slate-700 disabled:opacity-40"
                    >
                      Trang sau
                    </button>
                  </div>
                )}
              </div>
              <div data-testid="jobs-list" className="mt-2 max-h-56 space-y-1.5 overflow-y-auto text-xs">
                {jobs.length === 0 && <p className="text-slate-500">Chưa có job nào.</p>}
                {jobs.map((j) => (
                  <div
                    key={j.job_id}
                    data-testid={`job-row-${j.job_id}`}
                    className="rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-slate-200">
                        {j.job_id} ({j.job_type})
                        {j.character_id ? ` · ${j.character_id}` : ""}
                        {j.retry_of_job_id && (
                          <span className="ml-1.5 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-sky-300">
                            retry of {j.retry_of_job_id}
                          </span>
                        )}
                      </span>
                      <div className="flex items-center gap-2">
                        {j.status === "queued" && (
                          <button
                            type="button"
                            data-testid={`cancel-job-${j.job_id}`}
                            onClick={() => handleCancelJob(j.job_id)}
                            className="rounded border border-amber-500/40 bg-amber-950/50 px-1.5 py-0.5 text-[10px] text-amber-200 hover:bg-amber-900/60"
                          >
                            Hủy
                          </button>
                        )}
                        {(j.status === "failed" || j.status === "cancelled") && !j.retried_to_job_id && (
                          <button
                            type="button"
                            data-testid={`retry-job-${j.job_id}`}
                            disabled={Boolean(retryingJobIds[j.job_id])}
                            onClick={() => handleRetryJob(j.job_id)}
                            className="rounded border border-sky-500/40 bg-sky-950/50 px-1.5 py-0.5 text-[10px] text-sky-200 hover:bg-sky-900/60 disabled:opacity-40"
                          >
                            {retryingJobIds[j.job_id] ? "Đang gửi..." : "Thử lại"}
                          </button>
                        )}
                        {j.retried_to_job_id && (
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                            Đã thử lại → {j.retried_to_job_id}
                          </span>
                        )}
                        <span
                          className={`font-semibold uppercase ${
                            j.status === "succeeded"
                              ? "text-emerald-400"
                              : j.status === "failed"
                              ? "text-rose-400"
                              : j.status === "cancelled"
                              ? "text-amber-400"
                              : "text-sky-400"
                          }`}
                        >
                          {j.status}
                        </span>
                      </div>
                    </div>
                    {j.error_message && (
                      <div className="mt-1 text-[11px] text-rose-300">{j.error_message}</div>
                    )}
                  </div>
                ))}
              </div>
            </section>
          </div>
        </div>

        <VersionCompare assets={assets} selectedAsset={selectedAsset} />

        <PhaseToolsPanel
          projectId={activeProjectId}
          activeProject={activeProject}
          activeCharacterId={activeCharacterId}
          pivotX={pivotX}
          pivotY={pivotY}
          selectedAsset={selectedAsset}
          assets={assets}
          exportsList={exportsList}
          packagesList={packagesList}
          characters={characters}
          plan={plan}
          maskSel={maskSel}
          featherPx={featherPx}
          onApplyCharacter={(characterId, canonicalPrompt) => {
            setActiveCharacterId(characterId);
            setPrompt(canonicalPrompt);
            setNotice({
              kind: "info",
              text: `Đã nạp nhân vật ${characterId} và canonical prompt từ Character Bible.`,
            });
          }}
          onRefresh={() => refreshProjectData(activeProjectId).catch(() => {})}
          onNotify={(kind, text) => setNotice({ kind, text })}
        />
      </main>
    </div>
  );
}

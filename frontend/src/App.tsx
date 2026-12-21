import { ChangeEvent, FormEvent, useEffect, useRef, useState } from "react";
import {
  api,
  AssetVersion,
  CharacterBible,
  ExportRecord,
  HardwareReport,
  HealthInfo,
  JobRecord,
  ModelRec,
  ProductionPlan,
  ProjectProfile,
  StudioPackageRecord,
} from "./api";
import { HardwareAdvisorPanel } from "./components/HardwareAdvisorPanel";
import { MaskCanvas, MaskSelection } from "./components/MaskCanvas";
import { PhaseToolsPanel } from "./components/PhaseToolsPanel";
import { VersionCompare } from "./components/VersionCompare";
import { isCurrentRefresh } from "./uiState";

export default function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [sseConnected, setSseConnected] = useState(false);
  const [hwStyle, setHwStyle] = useState("painterly");
  const [hwReport, setHwReport] = useState<HardwareReport | null>(null);
  const [selectedModelId, setSelectedModelId] = useState("");

  const [projects, setProjects] = useState<ProjectProfile[]>([]);
  const [activeProjectId, setActiveProjectId] = useState("");
  const [assets, setAssets] = useState<AssetVersion[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [exportsList, setExportsList] = useState<ExportRecord[]>([]);
  const [packagesList, setPackagesList] = useState<StudioPackageRecord[]>([]);
  const [characters, setCharacters] = useState<CharacterBible[]>([]);
  const [plan, setPlan] = useState<ProductionPlan | null>(null);
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null);
  const [activeCharacterId, setActiveCharacterId] = useState<string>("VN-029");
  const [filterByCharacter, setFilterByCharacter] = useState<boolean>(false);
  const [assetFilter, setAssetFilter] = useState<"all" | "draft" | "approved">("all");
  const [poseAction, setPoseAction] = useState("attack");

  const [newProjId, setNewProjId] = useState("svhk_pilot");
  const [newProjName, setNewProjName] = useState("Sử Việt: Hào Kiệt");
  const [newEngine, setNewEngine] = useState("Godot 4");
  const [newCellSize, setNewCellSize] = useState(320);
  const [newFps, setNewFps] = useState(20);
  const [newRosterSize, setNewRosterSize] = useState(10);
  const [newGpuBudget, setNewGpuBudget] = useState(10);
  const [newReviewBudget, setNewReviewBudget] = useState(5);
  const [prompt, setPrompt] = useState("Vietnamese historical general, painterly 2D mobile game concept");
  const [seed, setSeed] = useState(101);
  const [featherPx, setFeatherPx] = useState(4);
  const [maskSel, setMaskSel] = useState<MaskSelection>({
    mode: "brush",
    maskBox: null,
    maskB64: null,
  });
  const [notice, setNotice] = useState<{ kind: "info" | "error"; text: string } | null>(null);
  const activeProjectIdRef = useRef(activeProjectId);
  const selectedAssetIdRef = useRef(selectedAssetId);
  const refreshRequestIdRef = useRef(0);
  activeProjectIdRef.current = activeProjectId;
  selectedAssetIdRef.current = selectedAssetId;

  const selectedAsset = assets.find((a) => a.asset_id === selectedAssetId) ?? null;

  async function refreshProjectData(projectId: string) {
    if (!projectId) return;
    const refreshRequestId = ++refreshRequestIdRef.current;
    const [aRes, jRes, eRes, pkgRes, cRes, pRes] = await Promise.all([
      api.listAssets(projectId),
      api.listJobs(projectId),
      api.listExports(projectId),
      api.listPackages(projectId),
      api.listCharacters(projectId),
      api.getPlan(projectId),
    ]);
    if (
      !isCurrentRefresh(
        refreshRequestId,
        refreshRequestIdRef.current,
        projectId,
        activeProjectIdRef.current,
      )
    ) return;
    setAssets(aRes.assets);
    setJobs(jRes.jobs);
    setExportsList(eRes.exports);
    setPackagesList(pkgRes.packages);
    setCharacters(cRes.characters);
    setPlan(pRes);
    const curSel = selectedAssetIdRef.current;
    const stillExists = curSel ? aRes.assets.some((a) => a.asset_id === curSel) : false;
    if (!stillExists) {
      setSelectedAssetId(aRes.assets.length > 0 ? aRes.assets[aRes.assets.length - 1].asset_id : null);
    }
  }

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
    es.addEventListener("connected", () => setSseConnected(true));
    es.onerror = () => setSseConnected(false);
    const reloadOnEvent = () => {
      const cur = activeProjectIdRef.current;
      if (cur) {
        refreshProjectData(cur).catch(() => {});
      }
    };
    es.addEventListener("job_updated", reloadOnEvent);
    es.addEventListener("asset_created", reloadOnEvent);
    es.addEventListener("asset_approved", reloadOnEvent);
    es.addEventListener("asset_exported", reloadOnEvent);
    es.addEventListener("package_created", reloadOnEvent);
    return () => {
      window.clearInterval(healthTimer);
      es.close();
    };
  }, []);

  useEffect(() => {
    setSelectedAssetId(null);
    if (activeProjectId) {
      refreshProjectData(activeProjectId).catch((err) =>
        setNotice({ kind: "error", text: (err as Error).message })
      );
    }
  }, [activeProjectId]);

  async function handleCreateProject(e: FormEvent) {
    e.preventDefault();
    try {
      const created = await api.createProject({
        project_id: newProjId.trim(),
        name: newProjName.trim(),
        style_guide_id: hwStyle,
        style_keywords: hwStyle,
        target_engine: newEngine,
        cell_size: newCellSize,
        fps: newFps,
        expected_roster_size: newRosterSize,
        gpu_hour_budget: newGpuBudget,
        review_hour_budget: newReviewBudget,
      });
      setProjects((prev) => [...prev, created]);
      setActiveProjectId(created.project_id);
      setNotice({ kind: "info", text: `Đã tạo dự án ${created.project_id}.` });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  async function handleImportPng(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file || !activeProjectId) return;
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
        setNotice({ kind: "info", text: `Đã nhập nháp ${created.asset_id} (SHA-256: ${created.file_hash.slice(0, 10)}...).` });
      } catch (err) {
        setNotice({ kind: "error", text: (err as Error).message });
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

  async function handleExport(assetId: string) {
    try {
      const exp = await api.exportAsset(assetId);
      await refreshProjectData(activeProjectId);
      setNotice({
        kind: "info",
        text: `Đã xuất ${exp.export_id} (PNG RGBA nhúng provenance + manifest, SHA-256: ${exp.png_sha256.slice(0, 12)}...).`,
      });
    } catch (err) {
      setNotice({ kind: "error", text: (err as Error).message });
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 px-6 py-3">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-bold tracking-tight">AssetLoom — Phase 1 MVP Studio</h1>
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
                    {p.project_id} — {p.name} ({p.target_engine}, {p.cell_size}px)
                  </option>
                ))}
              </select>
            </div>

            <form onSubmit={handleCreateProject} className="flex flex-wrap items-end gap-2 text-xs">
              <div>
                <label className="block text-slate-400">Mã dự án</label>
                <input
                  value={newProjId}
                  onChange={(e) => setNewProjId(e.target.value)}
                  className="mt-1 w-32 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </div>
              <div>
                <label className="block text-slate-400">Tên dự án</label>
                <input
                  value={newProjName}
                  onChange={(e) => setNewProjName(e.target.value)}
                  className="mt-1 w-40 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </div>
              <div>
                <label className="block text-slate-400">Engine</label>
                <select
                  value={newEngine}
                  onChange={(e) => setNewEngine(e.target.value)}
                  className="mt-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                >
                  <option value="Godot 4">Godot 4</option>
                  <option value="Unity">Unity</option>
                  <option value="cocos2d-x">cocos2d-x</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-400">Ô (px)</label>
                <input
                  type="number"
                  min={64}
                  max={1024}
                  value={newCellSize}
                  onChange={(e) => setNewCellSize(Number(e.target.value))}
                  className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </div>
              <div>
                <label className="block text-slate-400">FPS</label>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={newFps}
                  onChange={(e) => setNewFps(Number(e.target.value))}
                  className="mt-1 w-14 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </div>
              <div>
                <label className="block text-slate-400">Số NV</label>
                <input
                  type="number"
                  min={1}
                  max={10000}
                  value={newRosterSize}
                  onChange={(e) => setNewRosterSize(Number(e.target.value))}
                  className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </div>
              <div>
                <label className="block text-slate-400">Trần GPU(h)</label>
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={newGpuBudget}
                  onChange={(e) => setNewGpuBudget(Number(e.target.value))}
                  className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </div>
              <div>
                <label className="block text-slate-400">Duyệt(h)</label>
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={newReviewBudget}
                  onChange={(e) => setNewReviewBudget(Number(e.target.value))}
                  className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </div>
              <button
                type="submit"
                className="rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
              >
                + Tạo dự án
              </button>
            </form>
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
                  <label className="block text-slate-400">Prompt</label>
                  <textarea
                    rows={2}
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-slate-100"
                  />
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-1.5 text-slate-400">
                    Mã NV
                    <input
                      value={activeCharacterId}
                      onChange={(e) => setActiveCharacterId(e.target.value)}
                      placeholder="vd: VN-029"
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
                    <option value="idle">idle</option>
                    <option value="attack">attack</option>
                    <option value="skill">skill</option>
                    <option value="hit">hit</option>
                    <option value="victory">victory</option>
                    <option value="death">death</option>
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
                      onClick={() => setFilterByCharacter((v) => !v)}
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
                {assets
                  .filter((a) => assetFilter === "all" || a.status === assetFilter)
                  .filter((a) => !filterByCharacter || !activeCharacterId.trim() || a.character_id === activeCharacterId.trim())
                  .length === 0 && (
                  <p className="text-slate-500">Không có asset nào trong mục này.</p>
                )}
                {assets
                  .filter((a) => assetFilter === "all" || a.status === assetFilter)
                  .filter((a) => !filterByCharacter || !activeCharacterId.trim() || a.character_id === activeCharacterId.trim())
                  .map((a) => (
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
              <h2 className="text-sm font-semibold text-slate-100">
                Hàng đợi Job Realtime ({jobs.length})
              </h2>
              <div className="mt-2 max-h-40 space-y-1.5 overflow-y-auto text-xs">
                {jobs.length === 0 && <p className="text-slate-500">Chưa có job nào.</p>}
                {jobs.map((j) => (
                  <div
                    key={j.job_id}
                    className="rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-1.5"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-slate-200">
                        {j.job_id} ({j.job_type})
                      </span>
                      <span
                        className={`font-semibold uppercase ${
                          j.status === "succeeded"
                            ? "text-emerald-400"
                            : j.status === "failed"
                            ? "text-rose-400"
                            : "text-sky-400"
                        }`}
                      >
                        {j.status}
                      </span>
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
          activeCharacterId={activeCharacterId}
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

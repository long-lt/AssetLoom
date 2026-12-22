import { FormEvent, useEffect, useState } from "react";
import {
  api,
  AssetVersion,
  CharacterBible,
  ExportRecord,
  ProductionPlan,
  ProjectProfile,
  QAReport,
  StudioPackageRecord,
} from "../api";
import { NEUTRAL_PROJECT_DEFAULTS } from "../projectPresets";
import type { MaskSelection } from "./MaskCanvas";

const DEFAULT_ACTIONS = ["idle", "attack", "skill", "hit", "victory", "death"];

interface Props {
  projectId: string;
  activeProject: ProjectProfile | null;
  activeCharacterId: string;
  pivotX: number;
  pivotY: number;
  selectedAsset: AssetVersion | null;
  assets: AssetVersion[];
  exportsList: ExportRecord[];
  packagesList: StudioPackageRecord[];
  characters: CharacterBible[];
  plan: ProductionPlan | null;
  maskSel: MaskSelection;
  featherPx: number;
  onApplyCharacter: (characterId: string, canonicalPrompt: string) => void;
  onRefresh: () => void;
  onNotify: (kind: "info" | "error", text: string) => void;
}

export function PhaseToolsPanel({
  projectId,
  activeProject,
  activeCharacterId,
  pivotX,
  pivotY,
  selectedAsset,
  assets,
  exportsList,
  packagesList,
  characters,
  plan,
  maskSel,
  featherPx,
  onApplyCharacter,
  onRefresh,
  onNotify,
}: Props) {
  const [qaReport, setQaReport] = useState<QAReport | null>(null);
  const [paletteText, setPaletteText] = useState("#2B4C7E,#D9A441,#8C2D19");

  const [charId, setCharId] = useState(NEUTRAL_PROJECT_DEFAULTS.characterId);
  const [charName, setCharName] = useState(NEUTRAL_PROJECT_DEFAULTS.characterName);
  const [charPrompt, setCharPrompt] = useState(NEUTRAL_PROJECT_DEFAULTS.characterPrompt);
  const [turnaroundIds, setTurnaroundIds] = useState<string[]>([]);
  const [atlasClipName, setAtlasClipName] = useState("idle");
  const [atlasClips, setAtlasClips] = useState<Record<string, string[]>>({});

  const [vfxSkill, setVfxSkill] = useState(NEUTRAL_PROJECT_DEFAULTS.vfxSkill);
  const [vfxMotif, setVfxMotif] = useState("wave");
  const [sliceLeft, setSliceLeft] = useState(16);
  const [sliceRight, setSliceRight] = useState(16);
  const [sliceTop, setSliceTop] = useState(16);
  const [sliceBottom, setSliceBottom] = useState(16);
  const [srcHex, setSrcHex] = useState("#2B4C7E");
  const [dstHex, setDstHex] = useState("#8C2D19");
  const [recolorTol, setRecolorTol] = useState(65);
  const [phaseOutput, setPhaseOutput] = useState<string>("");
  const [phaseLinks, setPhaseLinks] = useState<Array<{ label: string; url: string }>>([]);

  useEffect(() => {
    setQaReport(null);
    setPhaseOutput("");
    setPhaseLinks([]);
    setTurnaroundIds([]);
    setAtlasClips({});
  }, [projectId]);

  const approvedAssets = assets.filter((a) => a.status === "approved");
  const projectActions =
    activeProject && activeProject.actions.length > 0 ? activeProject.actions : DEFAULT_ACTIONS;
  const targetCellSize = activeProject?.cell_size ?? 320;

  useEffect(() => {
    if (!projectActions.includes(atlasClipName)) {
      setAtlasClipName(projectActions[0]);
    }
  }, [projectActions, atlasClipName]);

  async function handleRunQa() {
    if (!selectedAsset) return;
    try {
      const palette = paletteText
        .split(",")
        .map((s) => s.trim())
        .filter((s) => /^#?[0-9a-fA-F]{6}$/.test(s));
      const rep = await api.runQa(selectedAsset.asset_id, {
        reference_asset_id: selectedAsset.parent_version_id || undefined,
        locked_palette: palette,
        pivot_x: pivotX,
        pivot_y: pivotY,
      });
      setQaReport(rep);
      onNotify(
        rep.passed ? "info" : "error",
        rep.passed
          ? `QA tự động CPU đạt (${selectedAsset.asset_id}).`
          : `QA phát hiện ${rep.issues.length} cảnh báo cần kiểm tra.`
      );
    } catch (err) {
      onNotify("error", (err as Error).message);
    }
  }

  async function handleSaveBible(e: FormEvent) {
    e.preventDefault();
    if (!projectId) return;
    try {
      const palette = paletteText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const cid = charId.trim();
      const matchingApproved = approvedAssets.filter(
        (a) => !a.character_id || a.character_id === cid
      );
      const master =
        selectedAsset?.status === "approved" &&
        (!selectedAsset.character_id || selectedAsset.character_id === cid)
          ? selectedAsset.asset_id
          : matchingApproved[matchingApproved.length - 1]?.asset_id;
      await api.upsertCharacter(projectId, {
        character_id: cid,
        name: charName.trim(),
        canonical_prompt: charPrompt.trim(),
        locked_palette: palette,
        master_asset_id: master || null,
        turnaround_asset_ids: turnaroundIds,
      });
      onRefresh();
      onNotify("info", `Đã lưu Character Bible cho ${charId}.`);
    } catch (err) {
      onNotify("error", (err as Error).message);
    }
  }

  async function handlePackAtlas() {
    if (!projectId || !selectedAsset) return;
    try {
      const hasCustomClips = Object.values(atlasClips).some((ids) => ids.length > 0);
      const res = await api.packAtlas(projectId, {
        asset_id: selectedAsset.asset_id,
        character_id: selectedAsset.character_id || activeCharacterId.trim() || undefined,
        character_name: charName || selectedAsset.character_id || selectedAsset.asset_id,
        cell_size: targetCellSize,
        pivot_x: pivotX,
        pivot_y: pivotY,
        clip_asset_ids: hasCustomClips ? atlasClips : undefined,
      });
      onRefresh();
      setPhaseOutput(JSON.stringify(res.manifest, null, 2));
      setPhaseLinks([
        { label: `Tải Atlas PNG (${res.atlas_id})`, url: res.png_url },
        { label: "Tải Atlas Manifest JSON", url: res.manifest_url },
      ]);
      onNotify("info", `Đã đóng gói Animation Atlas ${res.atlas_id} (SHA-256: ${res.png_sha256.slice(0, 12)}...).`);
    } catch (err) {
      onNotify("error", (err as Error).message);
    }
  }

  async function handleGenerateVfx() {
    if (!projectId) return;
    try {
      const res = await api.generateVfx(projectId, {
        skill_name: vfxSkill,
        motif: vfxMotif,
      });
      onRefresh();
      setPhaseOutput(JSON.stringify(res.timing, null, 2));
      setPhaseLinks([
        { label: `Tải VFX PNG (${res.vfx_id})`, url: res.png_url },
        { label: "Tải timing.json", url: res.timing_url },
      ]);
      onNotify("info", `Đã tạo VFX Overlay ${res.vfx_id} (${vfxMotif}).`);
    } catch (err) {
      onNotify("error", (err as Error).message);
    }
  }

  async function handleRecolor() {
    if (!selectedAsset) return;
    try {
      const created = await api.recolorAsset(selectedAsset.asset_id, {
        source_hex: srcHex,
        target_hex: dstHex,
        tolerance: recolorTol,
        mask_box: maskSel.maskBox,
        mask_b64: maskSel.maskB64,
        feather_px: featherPx,
      });
      onRefresh();
      onNotify("info", `Đã đổi màu bằng code -> tạo nháp ${created.asset_id} (${srcHex} → ${dstHex}).`);
    } catch (err) {
      onNotify("error", (err as Error).message);
    }
  }

  async function handleCutout() {
    if (!selectedAsset) return;
    try {
      const created = await api.cutoutAsset(selectedAsset.asset_id, {
        tolerance: 42,
        despill_green: true,
      });
      onRefresh();
      onNotify("info", `Đã tách nền RGBA + khử viền xanh -> tạo nháp ${created.asset_id}.`);
    } catch (err) {
      onNotify("error", (err as Error).message);
    }
  }

  async function handleNineSlice() {
    if (!selectedAsset) return;
    try {
      const res = await api.sliceNine(selectedAsset.asset_id, {
        left: sliceLeft,
        right: sliceRight,
        top: sliceTop,
        bottom: sliceBottom,
      });
      onRefresh();
      setPhaseOutput(JSON.stringify(res.manifest, null, 2));
      setPhaseLinks([
        { label: `Tải 9-Slice Preview PNG (${res.slice_id})`, url: res.preview_url },
        { label: "Tải Source PNG", url: res.source_url },
        { label: "Tải 9-Slice Manifest JSON", url: res.manifest_url },
      ]);
      onNotify("info", `Đã xuất UI 9-Slice ${res.slice_id} (Godot StyleBoxTexture + Unity border).`);
    } catch (err) {
      onNotify("error", (err as Error).message);
    }
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
          <h2 className="text-sm font-semibold text-slate-100">
            Phase 3 · Character Bible ({characters.length})
          </h2>
          <form onSubmit={handleSaveBible} className="mt-3 space-y-2">
            <div className="grid grid-cols-2 gap-2">
              <input
                value={charId}
                onChange={(e) => setCharId(e.target.value)}
                placeholder="Mã nhân vật (vd: hero_01)"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
              />
              <input
                value={charName}
                onChange={(e) => setCharName(e.target.value)}
                placeholder="Tên nhân vật"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
              />
            </div>
            <input
              value={charPrompt}
              onChange={(e) => setCharPrompt(e.target.value)}
              placeholder="Mô tả chuẩn (canonical prompt)"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
            />
            <input
              value={paletteText}
              onChange={(e) => setPaletteText(e.target.value)}
              placeholder="Bảng màu khóa hex (ngăn cách dấu phẩy)"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono"
            />
            {approvedAssets.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400">
                <span>Turnaround:</span>
                {approvedAssets.map((a) => {
                  const checked = turnaroundIds.includes(a.asset_id);
                  return (
                    <button
                      key={a.asset_id}
                      type="button"
                      onClick={() =>
                        setTurnaroundIds((prev) =>
                          checked ? prev.filter((id) => id !== a.asset_id) : [...prev, a.asset_id]
                        )
                      }
                      className={`rounded border px-1.5 py-0.5 font-mono ${
                        checked
                          ? "border-emerald-500 bg-emerald-950/60 text-emerald-300"
                          : "border-slate-700 bg-slate-950 text-slate-400"
                      }`}
                    >
                      {a.asset_id.slice(-6)}
                    </button>
                  );
                })}
              </div>
            )}
            <button
              type="submit"
              disabled={!projectId}
              className="rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              Lưu Character Bible
            </button>
          </form>
          <div className="mt-3 space-y-1.5">
            {characters.map((c) => (
              <div key={c.character_id} className="rounded border border-slate-800 bg-slate-950/60 p-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-200">
                    {c.character_id} · {c.name}
                    {c.turnaround_asset_ids.length > 0 && (
                      <span className="ml-1.5 font-mono text-[10px] text-emerald-400">
                        ({c.turnaround_asset_ids.length} turnaround)
                      </span>
                    )}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setCharId(c.character_id);
                      setCharName(c.name);
                      setCharPrompt(c.canonical_prompt);
                      setPaletteText(c.locked_palette.join(","));
                      setTurnaroundIds(c.turnaround_asset_ids);
                      onApplyCharacter(c.character_id, c.canonical_prompt);
                    }}
                    className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-sky-300 hover:bg-slate-700"
                  >
                    Nạp Prompt &amp; QA
                  </button>
                </div>
                <div className="mt-0.5 text-slate-400">{c.canonical_prompt}</div>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">
              Phase 3 · CPU Auto-QA &amp; Máy tính kế hoạch
            </h2>
            <button
              type="button"
              disabled={!selectedAsset}
              onClick={handleRunQa}
              className="rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-40"
            >
              Chạy QA CPU
            </button>
          </div>

          {qaReport && (
            <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 font-mono text-[11px]">
              <div className={qaReport.passed ? "text-emerald-400" : "text-amber-300"}>
                Kết quả: {qaReport.passed ? "PASS" : "CẦN KIỂM TRA"} · Alpha:{" "}
                {(qaReport.alpha_coverage * 100).toFixed(1)}% · Green spill:{" "}
                {qaReport.green_spill_pixels}px · Lệch chân: {qaReport.foot_offset_px ?? "N/A"}px
              </div>
              {(qaReport.palette_distance !== null || qaReport.embedding_similarity !== null) && (
                <div className="text-slate-300">
                  Bảng màu: {qaReport.palette_distance ?? "N/A"} · Silhouette IoU:{" "}
                  {qaReport.silhouette_iou ?? "N/A"} · Embedding:{" "}
                  {qaReport.embedding_similarity ?? "N/A"}
                  {qaReport.outside_mask_preserved !== null && (
                    <>
                      {" "}
                      · Ngoài mask:{" "}
                      {qaReport.outside_mask_preserved
                        ? "100% nguyên vẹn"
                        : `Lệch (${qaReport.outside_mask_rgb_diff})`}
                    </>
                  )}
                </div>
              )}
              {qaReport.issues.length > 0 && (
                <ul className="mt-1 list-disc pl-4 text-amber-300">
                  {qaReport.issues.map((iss, i) => (
                    <li key={i}>{iss}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {plan && (
            <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-slate-300">
              <div className="font-semibold text-slate-100">
                Kế hoạch dự án ({plan.expected_roster_size} nhân vật · {plan.actions_count} hành động)
              </div>
              <div className="mt-1 font-mono text-[11px]">
                Tổng keyframe: {plan.total_keyframes} · Ước tính GPU: {plan.estimated_gpu_hours}h /{" "}
                {plan.gpu_hour_budget}h · Duyệt tay: {plan.estimated_review_hours}h /{" "}
                {plan.review_hour_budget}h · Lưu trữ PNG: ~{plan.estimated_png_storage_gb} GB
              </div>
              {plan.warnings.length > 0 && (
                <div className="mt-1 text-amber-300">{plan.warnings.join(" | ")}</div>
              )}
            </div>
          )}

          <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <div className="font-semibold text-slate-100">
              Đổi màu bằng code (CPU Palette Swap · tôn trọng Mask nếu có)
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-1 text-slate-300">
                Màu gốc
                <input
                  type="color"
                  value={srcHex}
                  onChange={(e) => setSrcHex(e.target.value)}
                  className="h-6 w-8 rounded border border-slate-700 bg-slate-950"
                />
              </label>
              <label className="flex items-center gap-1 text-slate-300">
                Màu đích
                <input
                  type="color"
                  value={dstHex}
                  onChange={(e) => setDstHex(e.target.value)}
                  className="h-6 w-8 rounded border border-slate-700 bg-slate-950"
                />
              </label>
              <label className="flex items-center gap-1 text-slate-300">
                Dung sai
                <input
                  type="number"
                  min={5}
                  max={250}
                  value={recolorTol}
                  onChange={(e) => setRecolorTol(Number(e.target.value))}
                  className="w-16 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5"
                />
              </label>
              <button
                type="button"
                disabled={!selectedAsset}
                onClick={handleRecolor}
                className="rounded-lg bg-cyan-600 px-2.5 py-1 font-medium text-white hover:bg-cyan-500 disabled:opacity-40"
              >
                Đổi màu tạo bản nháp
              </button>
              <button
                type="button"
                disabled={!selectedAsset}
                onClick={handleCutout}
                className="rounded-lg bg-emerald-700 px-2.5 py-1 font-medium text-white hover:bg-emerald-600 disabled:opacity-40"
              >
                Tách nền Sprite (CPU)
              </button>
            </div>
          </div>
        </section>
      </div>

      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
        <h2 className="text-sm font-semibold text-slate-100">
          Phase 4–6 · Animation Atlas · VFX Overlay · UI 9-Slice &amp; Tải gói Export
        </h2>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <select
            value={atlasClipName}
            onChange={(e) => setAtlasClipName(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
          >
            {projectActions.map((c) => (
              <option key={c} value={c}>
                clip: {c} ({(atlasClips[c] || []).length}f)
              </option>
            ))}
          </select>
          <button
            type="button"
            disabled={!selectedAsset || selectedAsset.status !== "approved"}
            onClick={() => {
              if (!selectedAsset) return;
              setAtlasClips((prev) => ({
                ...prev,
                [atlasClipName]: [...(prev[atlasClipName] || []), selectedAsset.asset_id],
              }));
            }}
            className="rounded-lg border border-indigo-500/40 bg-indigo-950/50 px-2.5 py-1.5 text-indigo-200 hover:bg-indigo-900/50 disabled:opacity-40"
          >
            + Thêm frame vào clip
          </button>
          {Object.keys(atlasClips).length > 0 && (
            <button
              type="button"
              onClick={() => setAtlasClips({})}
              className="rounded-lg border border-slate-700 bg-slate-800 px-2 py-1.5 text-slate-300 hover:bg-slate-700"
            >
              Xóa clip
            </button>
          )}
          <button
            type="button"
            disabled={!selectedAsset || selectedAsset.status !== "approved"}
            onClick={handlePackAtlas}
            className="rounded-lg bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
          >
            Đóng gói Animation Atlas ({targetCellSize}px)
          </button>

          <input
            value={vfxSkill}
            onChange={(e) => setVfxSkill(e.target.value)}
            className="w-40 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
          />
          <select
            value={vfxMotif}
            onChange={(e) => setVfxMotif(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
          >
            <option value="wave">wave</option>
            <option value="drum">drum</option>
            <option value="ink">ink</option>
            <option value="slash">slash</option>
            <option value="burst">burst</option>
          </select>
          <button
            type="button"
            disabled={!projectId}
            onClick={handleGenerateVfx}
            className="rounded-lg bg-teal-600 px-3 py-1.5 font-medium text-white hover:bg-teal-500 disabled:opacity-40"
          >
            Tạo VFX Overlay
          </button>

          <div className="flex flex-wrap items-center gap-1.5 text-slate-300">
            <span>Lề 9-slice (L/R/T/B):</span>
            {[
              { label: "L", val: sliceLeft, set: setSliceLeft },
              { label: "R", val: sliceRight, set: setSliceRight },
              { label: "T", val: sliceTop, set: setSliceTop },
              { label: "B", val: sliceBottom, set: setSliceBottom },
            ].map((m) => (
              <input
                key={m.label}
                type="number"
                min={0}
                title={m.label}
                value={m.val}
                onChange={(e) => m.set(Number(e.target.value))}
                className="w-12 rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-center"
              />
            ))}
          </div>
          <button
            type="button"
            disabled={!selectedAsset || selectedAsset.status !== "approved"}
            onClick={handleNineSlice}
            className="rounded-lg bg-amber-600 px-3 py-1.5 font-medium text-white hover:bg-amber-500 disabled:opacity-40"
          >
            Cắt UI 9-Slice
          </button>
        </div>

        {exportsList.length > 0 && (
          <div className="mt-3 space-y-1.5">
            <div className="font-semibold text-slate-300">Gói Export đã tạo ({exportsList.length}):</div>
            {exportsList.map((ex) => (
              <div
                key={ex.export_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 font-mono text-[11px]"
              >
                <span>
                  {ex.export_id} ({ex.asset_id}) · SHA-256: {ex.png_sha256.slice(0, 12)}...
                </span>
                <div className="flex gap-2">
                  <a href={ex.png_url} className="text-emerald-400 underline">
                    Tải PNG RGBA
                  </a>
                  <a href={ex.manifest_url} className="text-sky-400 underline">
                    Tải Manifest JSON
                  </a>
                </div>
              </div>
            ))}
          </div>
        )}

        {packagesList.length > 0 && (
          <div className="mt-3 space-y-1.5">
            <div className="font-semibold text-slate-300">
              Gói Studio Phase 4–6 đã lưu trong DB ({packagesList.length}):
            </div>
            {packagesList.map((pkg) => (
              <div
                key={pkg.package_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 font-mono text-[11px]"
              >
                <span>
                  <span className="mr-1.5 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-indigo-300">
                    {pkg.package_type}
                  </span>
                  {pkg.character_id && (
                    <span className="mr-1.5 rounded bg-emerald-950 px-1.5 py-0.5 text-[10px] text-emerald-300">
                      {pkg.character_id}
                    </span>
                  )}
                  {pkg.label} · SHA-256: {pkg.primary_sha256.slice(0, 12)}...
                </span>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(pkg.urls).map(([k, url]) => (
                    <a key={k} href={url} className="text-emerald-400 underline hover:text-emerald-300">
                      {k.replace("_url", "").toUpperCase()}
                    </a>
                  ))}
                  <button
                    type="button"
                    onClick={() => setPhaseOutput(JSON.stringify(pkg.manifest, null, 2))}
                    className="text-sky-400 underline hover:text-sky-300"
                  >
                    Xem JSON
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

        {phaseLinks.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-3 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-[11px]">
            {phaseLinks.map((link) => (
              <a key={link.url} href={link.url} className="text-emerald-400 underline hover:text-emerald-300">
                {link.label}
              </a>
            ))}
          </div>
        )}

        {phaseOutput && (
          <pre className="mt-3 max-h-48 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[11px] text-slate-300">
            {phaseOutput}
          </pre>
        )}
      </section>
    </div>
  );
}

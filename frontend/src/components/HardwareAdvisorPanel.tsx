import { HardwareReport, ModelRec } from "../api";

interface Props {
  report: HardwareReport | null;
  style: string;
  onStyleChange: (style: string) => void;
  onRefresh: () => void;
  onSelectModel: (rec: ModelRec) => void;
  selectedModelId: string;
}

const STYLE_OPTIONS = [
  { id: "cel_shading", label: "Cartoon Cel-Shading (viền dày)" },
  { id: "painterly", label: "Vẽ tay Painterly (SVHK)" },
  { id: "chibi", label: "Chibi (2–3 đầu)" },
  { id: "pixel_art", label: "Pixel Art / Retro" },
];

export function HardwareAdvisorPanel({
  report,
  style,
  onStyleChange,
  onRefresh,
  onSelectModel,
  selectedModelId,
}: Props) {
  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-sm font-semibold text-slate-100">
            Gợi ý Model AI theo cấu hình PC thật
          </h2>
          {report?.source && (
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                report.source === "gpu_worker"
                  ? "bg-emerald-950 text-emerald-300"
                  : "bg-slate-800 text-slate-300"
              }`}
            >
              Nguồn: {report.source === "gpu_worker" ? "GPU Worker" : "Local Backend"}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <select
            value={style}
            onChange={(e) => onStyleChange(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
          >
            {STYLE_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={onRefresh}
            className="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-700"
          >
            Quét lại
          </button>
        </div>
      </div>

      {!report ? (
        <p className="mt-2 text-xs text-slate-400">Đang đọc cấu hình phần cứng...</p>
      ) : (
        <>
          <div className="mt-2 rounded-lg bg-slate-950/80 px-3 py-2 font-mono text-xs text-slate-300">
            {report.hardware.os_name} ({report.hardware.arch}) · {report.hardware.cpu_name} (
            {report.hardware.cpu_cores} luồng) · {report.hardware.ram_gb ?? "?"} GB RAM · GPU:{" "}
            {report.hardware.gpu_name ?? "Không có GPU rời"} [
            {report.hardware.backend.toUpperCase()},{" "}
            {report.hardware.vram_gb !== null
              ? `${report.hardware.vram_gb} GB ${report.hardware.is_unified_memory ? "Unified" : "VRAM"}`
              : "N/A"}
            ] · Ổ trống: {report.hardware.free_disk_gb} GB
            <div className="mt-1 text-emerald-400">{report.tier.summary}</div>
          </div>

          {report.warnings.length > 0 && (
            <div className="mt-2 rounded-lg border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-300">
              {report.warnings.join(" | ")}
            </div>
          )}

          <div className="mt-3 grid gap-2 md:grid-cols-2">
            {report.recommendations.map((rec) => {
              const active = selectedModelId === rec.model_id;
              return (
                <div
                  key={rec.model_id + rec.precision}
                  className={`rounded-lg border p-3 text-xs transition ${
                    active
                      ? "border-sky-500 bg-sky-950/30"
                      : "border-slate-800 bg-slate-950/60"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <span className="mr-1.5 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-sky-300">
                        {rec.tier_fit}
                      </span>
                      <span className="font-semibold text-slate-100">{rec.display_name}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => onSelectModel(rec)}
                      className="shrink-0 rounded bg-sky-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-sky-500"
                    >
                      {active ? "Đang chọn" : "Dùng model"}
                    </button>
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-400">
                    {rec.model_id} · {rec.resolution[0]}×{rec.resolution[1]} · {rec.precision} ·{" "}
                    {rec.steps} steps
                  </div>
                  <p className="mt-1.5 text-slate-300">{rec.reason}</p>
                  <p className="mt-1 text-[11px] text-slate-400">
                    License: {rec.commercial_license}
                  </p>
                </div>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}

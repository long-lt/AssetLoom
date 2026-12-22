import { FormEvent } from "react";
import { PROJECT_STYLE_OPTIONS } from "../projectPresets";

interface Props {
  projectId: string;
  projectName: string;
  style: string;
  engine: string;
  cellSize: number;
  fps: number;
  rosterSize: number;
  gpuBudget: number;
  reviewBudget: number;
  onProjectIdChange: (value: string) => void;
  onProjectNameChange: (value: string) => void;
  onStyleChange: (value: string) => void;
  onEngineChange: (value: string) => void;
  onCellSizeChange: (value: number) => void;
  onFpsChange: (value: number) => void;
  onRosterSizeChange: (value: number) => void;
  onGpuBudgetChange: (value: number) => void;
  onReviewBudgetChange: (value: number) => void;
  onLoadSuVietSample: () => void;
  onSubmit: (e: FormEvent) => void;
}

export function ProjectCreateForm({
  projectId,
  projectName,
  style,
  engine,
  cellSize,
  fps,
  rosterSize,
  gpuBudget,
  reviewBudget,
  onProjectIdChange,
  onProjectNameChange,
  onStyleChange,
  onEngineChange,
  onCellSizeChange,
  onFpsChange,
  onRosterSizeChange,
  onGpuBudgetChange,
  onReviewBudgetChange,
  onLoadSuVietSample,
  onSubmit,
}: Props) {
  return (
    <form onSubmit={onSubmit} className="flex flex-wrap items-end gap-2 text-xs">
      <div>
        <label className="block text-slate-400">Mã dự án</label>
        <input
          value={projectId}
          onChange={(e) => onProjectIdChange(e.target.value)}
          className="mt-1 w-32 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        />
      </div>
      <div>
        <label className="block text-slate-400">Tên dự án</label>
        <input
          value={projectName}
          onChange={(e) => onProjectNameChange(e.target.value)}
          className="mt-1 w-40 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        />
      </div>
      <div>
        <label className="block text-slate-400">Phong cách</label>
        <select
          value={style}
          onChange={(e) => onStyleChange(e.target.value)}
          className="mt-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        >
          {PROJECT_STYLE_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>
      </div>
      <div>
        <label className="block text-slate-400">Engine</label>
        <select
          value={engine}
          onChange={(e) => onEngineChange(e.target.value)}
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
          value={cellSize}
          onChange={(e) => onCellSizeChange(Number(e.target.value))}
          className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        />
      </div>
      <div>
        <label className="block text-slate-400">FPS</label>
        <input
          type="number"
          min={1}
          max={60}
          value={fps}
          onChange={(e) => onFpsChange(Number(e.target.value))}
          className="mt-1 w-14 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        />
      </div>
      <div>
        <label className="block text-slate-400">Số NV</label>
        <input
          type="number"
          min={1}
          max={10000}
          value={rosterSize}
          onChange={(e) => onRosterSizeChange(Number(e.target.value))}
          className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        />
      </div>
      <div>
        <label className="block text-slate-400">Trần GPU(h)</label>
        <input
          type="number"
          min={0}
          step={1}
          value={gpuBudget}
          onChange={(e) => onGpuBudgetChange(Number(e.target.value))}
          className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        />
      </div>
      <div>
        <label className="block text-slate-400">Duyệt(h)</label>
        <input
          type="number"
          min={0}
          step={1}
          value={reviewBudget}
          onChange={(e) => onReviewBudgetChange(Number(e.target.value))}
          className="mt-1 w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
        />
      </div>
      <button
        type="button"
        onClick={onLoadSuVietSample}
        className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
      >
        Nạp mẫu Sử Việt
      </button>
      <button
        type="submit"
        className="rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
      >
        + Tạo dự án
      </button>
    </form>
  );
}

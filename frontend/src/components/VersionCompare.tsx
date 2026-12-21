import { useEffect, useRef, useState } from "react";
import { AssetVersion } from "../api";
import { reconcileComparisonSelection } from "../uiState";

interface Props {
  assets: AssetVersion[];
  selectedAsset: AssetVersion | null;
}

export function VersionCompare({ assets, selectedAsset }: Props) {
  const [leftId, setLeftId] = useState<string>("");
  const [rightId, setRightId] = useState<string>("");
  const [mode, setMode] = useState<"slider" | "side">("slider");
  const [splitPct, setSplitPct] = useState(50);
  const previousSelectedAssetId = useRef<string | null>(null);

  useEffect(() => {
    const selectedAssetId = selectedAsset?.asset_id ?? null;
    const next = reconcileComparisonSelection(
      assets,
      selectedAssetId,
      { leftId, rightId },
      previousSelectedAssetId.current,
    );
    previousSelectedAssetId.current = selectedAssetId;
    setLeftId(next.leftId);
    setRightId(next.rightId);
  }, [assets, selectedAsset?.asset_id]);

  if (assets.length < 2) {
    return null;
  }

  const leftAsset = assets.find((a) => a.asset_id === leftId) ?? null;
  const rightAsset = assets.find((a) => a.asset_id === rightId) ?? null;

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-100">
          Phase 2 · So sánh phiên bản (Version Compare)
        </h2>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={leftId}
            onChange={(e) => setLeftId(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
          >
            {assets.map((a) => (
              <option key={a.asset_id} value={a.asset_id}>
                Trước: {a.asset_id} ({a.kind}/{a.status})
              </option>
            ))}
          </select>
          <span className="text-slate-500">vs</span>
          <select
            value={rightId}
            onChange={(e) => setRightId(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
          >
            {assets.map((a) => (
              <option key={a.asset_id} value={a.asset_id}>
                Sau: {a.asset_id} ({a.kind}/{a.status})
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => setMode("slider")}
            className={`rounded px-2.5 py-1 ${mode === "slider" ? "bg-sky-600 text-white" : "bg-slate-800 text-slate-300"}`}
          >
            Trượt đối chiếu
          </button>
          <button
            type="button"
            onClick={() => setMode("side")}
            className={`rounded px-2.5 py-1 ${mode === "side" ? "bg-sky-600 text-white" : "bg-slate-800 text-slate-300"}`}
          >
            Song song
          </button>
        </div>
      </div>

      {leftAsset && rightAsset && (
        <div className="mt-3 space-y-3">
          {mode === "side" ? (
            <div className="grid gap-3 md:grid-cols-2">
              {[
                { label: "Bản A (Trước)", item: leftAsset },
                { label: "Bản B (Sau)", item: rightAsset },
              ].map(({ label, item }) => (
                <div key={label} className="rounded-lg border border-slate-800 bg-slate-950 p-2">
                  <div className="mb-1.5 flex items-center justify-between font-mono text-[11px] text-slate-400">
                    <span>
                      {label}: {item.asset_id}
                    </span>
                    <span>
                      {item.status} · {item.width}×{item.height}
                    </span>
                  </div>
                  <img
                    src={`/api/assets/${item.asset_id}/blob`}
                    alt={item.asset_id}
                    className="mx-auto max-h-72 object-contain"
                  />
                </div>
              ))}
            </div>
          ) : (
            <div className="space-y-2">
              <div className="relative mx-auto h-72 w-full max-w-md overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
                <img
                  src={`/api/assets/${rightAsset.asset_id}/blob`}
                  alt={rightAsset.asset_id}
                  className="absolute inset-0 h-full w-full object-contain"
                />
                <div
                  className="absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                >
                  <img
                    src={`/api/assets/${leftAsset.asset_id}/blob`}
                    alt={leftAsset.asset_id}
                    className="h-full w-full object-contain"
                  />
                </div>
                <div
                  className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-sky-400 shadow"
                  style={{ left: `${splitPct}%` }}
                />
              </div>
              <div className="mx-auto flex max-w-md items-center gap-2 text-[11px] text-slate-400">
                <span>{leftAsset.asset_id}</span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={splitPct}
                  onChange={(e) => setSplitPct(Number(e.target.value))}
                  className="flex-1"
                />
                <span>{rightAsset.asset_id}</span>
              </div>
            </div>
          )}

          <div className="grid gap-2 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 font-mono text-[11px] text-slate-300 md:grid-cols-2">
            <div>
              <span className="text-slate-500">Bản A:</span> {leftAsset.kind} ({leftAsset.status}) ·
              model={leftAsset.model} · seed={leftAsset.seed} · sha={leftAsset.file_hash.slice(0, 10)}
            </div>
            <div>
              <span className="text-slate-500">Bản B:</span> {rightAsset.kind} ({rightAsset.status}) ·
              model={rightAsset.model} · seed={rightAsset.seed} · sha={rightAsset.file_hash.slice(0, 10)}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

import { useEffect, useRef, useState } from "react";
import { Image as KonvaImage, Layer, Line, Rect, Stage } from "react-konva";
import type Konva from "konva";

export interface MaskSelection {
  mode: "rect" | "brush";
  maskBox: [number, number, number, number] | null;
  maskB64: string | null;
}

interface Props {
  imageUrl: string | null;
  imageWidth: number;
  imageHeight: number;
  featherPx: number;
  onFeatherChange: (v: number) => void;
  onMaskChange: (sel: MaskSelection) => void;
}

interface Stroke {
  points: number[];
  size: number;
}

const STAGE_SIZE = 384;

export function MaskCanvas({
  imageUrl,
  imageWidth,
  imageHeight,
  featherPx,
  onFeatherChange,
  onMaskChange,
}: Props) {
  const [imgEl, setImgEl] = useState<HTMLImageElement | null>(null);
  const [tool, setTool] = useState<"brush" | "rect">("brush");
  const [brushSize, setBrushSize] = useState(24);
  const [strokes, setStrokes] = useState<Stroke[]>([]);
  const [redoStack, setRedoStack] = useState<Stroke[]>([]);
  const [zoom, setZoom] = useState(1);
  const [rect, setRect] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const strokesRef = useRef<Stroke[]>([]);
  const rectRef = useRef<{ x: number; y: number; w: number; h: number } | null>(null);
  const drawingRef = useRef(false);
  const startRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    if (!imageUrl) {
      setImgEl(null);
      return;
    }
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => setImgEl(img);
    img.src = imageUrl;
    strokesRef.current = [];
    rectRef.current = null;
    setStrokes([]);
    setRedoStack([]);
    setZoom(1);
    setRect(null);
    onMaskChange({ mode: tool, maskBox: null, maskB64: null });
  }, [imageUrl]);

  // Preserve real image aspect ratio inside STAGE_SIZE x STAGE_SIZE bounding box
  const fitScale =
    imageWidth > 0 && imageHeight > 0
      ? Math.min(STAGE_SIZE / imageWidth, STAGE_SIZE / imageHeight)
      : 1;
  const baseStageW = imageWidth > 0 ? Math.max(1, Math.round(imageWidth * fitScale)) : STAGE_SIZE;
  const baseStageH = imageHeight > 0 ? Math.max(1, Math.round(imageHeight * fitScale)) : STAGE_SIZE;
  const stageW = Math.max(1, Math.round(baseStageW * zoom));
  const stageH = Math.max(1, Math.round(baseStageH * zoom));
  const scaleX = imageWidth > 0 ? imageWidth / baseStageW : 1;
  const scaleY = imageHeight > 0 ? imageHeight / baseStageH : 1;

  function exportBrushMask(nextStrokes: Stroke[]): string | null {
    if (!nextStrokes.length || imageWidth <= 0 || imageHeight <= 0) return null;
    const canvas = document.createElement("canvas");
    canvas.width = imageWidth;
    canvas.height = imageHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, imageWidth, imageHeight);
    ctx.strokeStyle = "#ffffff";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const s of nextStrokes) {
      if (s.points.length < 2) continue;
      ctx.lineWidth = s.size * ((scaleX + scaleY) / 2);
      ctx.beginPath();
      ctx.moveTo(s.points[0] * scaleX, s.points[1] * scaleY);
      for (let i = 2; i < s.points.length; i += 2) {
        ctx.lineTo(s.points[i] * scaleX, s.points[i + 1] * scaleY);
      }
      ctx.stroke();
    }
    return canvas.toDataURL("image/png").split(",")[1] || null;
  }

  function getLogicalPointer(e: Konva.KonvaEventObject<MouseEvent | TouchEvent>): { x: number; y: number } | null {
    const pos = e.target.getStage()?.getPointerPosition();
    if (!pos) return null;
    return { x: pos.x / zoom, y: pos.y / zoom };
  }

  function handlePointerDown(e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) {
    const pos = getLogicalPointer(e);
    if (!pos || !imgEl) return;
    drawingRef.current = true;
    if (tool === "brush") {
      const next = [...strokesRef.current, { points: [pos.x, pos.y, pos.x + 0.1, pos.y + 0.1], size: brushSize }];
      strokesRef.current = next;
      setStrokes(next);
      setRedoStack([]);
    } else {
      startRef.current = pos;
      const initialRect = { x: pos.x, y: pos.y, w: 0, h: 0 };
      rectRef.current = initialRect;
      setRect(initialRect);
    }
  }

  function handlePointerMove(e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) {
    if (!drawingRef.current) return;
    const pos = getLogicalPointer(e);
    if (!pos) return;
    if (tool === "brush") {
      const prev = strokesRef.current;
      if (!prev.length) return;
      const last = prev[prev.length - 1];
      const updated = { ...last, points: [...last.points, pos.x, pos.y] };
      const next = [...prev.slice(0, -1), updated];
      strokesRef.current = next;
      setStrokes(next);
    } else if (startRef.current) {
      const x = Math.min(startRef.current.x, pos.x);
      const y = Math.min(startRef.current.y, pos.y);
      const w = Math.abs(pos.x - startRef.current.x);
      const h = Math.abs(pos.y - startRef.current.y);
      const nextRect = { x, y, w, h };
      rectRef.current = nextRect;
      setRect(nextRect);
    }
  }

  function handlePointerUp() {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    if (tool === "brush") {
      onMaskChange({ mode: "brush", maskBox: null, maskB64: exportBrushMask(strokesRef.current) });
    } else if (rectRef.current && rectRef.current.w >= 4 && rectRef.current.h >= 4) {
      const r = rectRef.current;
      const x0 = Math.max(0, Math.round(r.x * scaleX));
      const y0 = Math.max(0, Math.round(r.y * scaleY));
      const x1 = Math.min(imageWidth, Math.round((r.x + r.w) * scaleX));
      const y1 = Math.min(imageHeight, Math.round((r.y + r.h) * scaleY));
      onMaskChange({ mode: "rect", maskBox: [x0, y0, x1, y1], maskB64: null });
    }
  }

  function undoStroke() {
    if (tool !== "brush" || strokesRef.current.length === 0) return;
    const popped = strokesRef.current[strokesRef.current.length - 1];
    const next = strokesRef.current.slice(0, -1);
    strokesRef.current = next;
    setStrokes(next);
    setRedoStack((prev) => [...prev, popped]);
    onMaskChange({ mode: "brush", maskBox: null, maskB64: exportBrushMask(next) });
  }

  function redoStroke() {
    if (tool !== "brush" || redoStack.length === 0) return;
    const restored = redoStack[redoStack.length - 1];
    const next = [...strokesRef.current, restored];
    strokesRef.current = next;
    setStrokes(next);
    setRedoStack((prev) => prev.slice(0, -1));
    onMaskChange({ mode: "brush", maskBox: null, maskB64: exportBrushMask(next) });
  }

  function clearMask() {
    strokesRef.current = [];
    rectRef.current = null;
    setStrokes([]);
    setRedoStack([]);
    setRect(null);
    onMaskChange({ mode: tool, maskBox: null, maskB64: null });
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-100">Canvas Vẽ Mask Inpaint (Konva)</h2>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => {
              setTool("brush");
              rectRef.current = null;
              setRect(null);
              onMaskChange({ mode: "brush", maskBox: null, maskB64: exportBrushMask(strokesRef.current) });
            }}
            className={`rounded px-2.5 py-1 ${tool === "brush" ? "bg-sky-600 text-white" : "bg-slate-800 text-slate-300"}`}
          >
            Cọ tự do
          </button>
          <button
            type="button"
            onClick={() => {
              setTool("rect");
              strokesRef.current = [];
              setStrokes([]);
              onMaskChange({ mode: "rect", maskBox: null, maskB64: null });
            }}
            className={`rounded px-2.5 py-1 ${tool === "rect" ? "bg-sky-600 text-white" : "bg-slate-800 text-slate-300"}`}
          >
            Hình chữ nhật
          </button>
          {tool === "brush" && (
            <label className="flex items-center gap-1 text-slate-300">
              Cỡ cọ
              <input
                type="range"
                min={6}
                max={64}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="w-20"
              />
            </label>
          )}
          <label className="flex items-center gap-1 text-slate-300">
            Feather ({featherPx}px)
            <input
              type="range"
              min={0}
              max={16}
              value={featherPx}
              onChange={(e) => onFeatherChange(Number(e.target.value))}
              className="w-20"
            />
          </label>
          <button
            type="button"
            disabled={tool !== "brush" || strokes.length === 0}
            onClick={undoStroke}
            className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-slate-300 hover:bg-slate-700 disabled:opacity-40"
          >
            Hoàn tác
          </button>
          <button
            type="button"
            disabled={tool !== "brush" || redoStack.length === 0}
            onClick={redoStroke}
            className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-slate-300 hover:bg-slate-700 disabled:opacity-40"
          >
            Làm lại
          </button>
          <div className="flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
              className="px-1 text-slate-300 hover:text-white"
            >
              -
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="font-mono text-[11px] text-slate-300"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
              className="px-1 text-slate-300 hover:text-white"
            >
              +
            </button>
          </div>
          <button
            type="button"
            onClick={clearMask}
            className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-slate-300 hover:bg-slate-700"
          >
            Xóa mask
          </button>
        </div>
      </div>

      <div className="flex max-h-[420px] justify-center overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2">
        {!imageUrl ? (
          <div className="flex h-[384px] w-[384px] items-center justify-center text-xs text-slate-500">
            Chọn hoặc nhập một ảnh Asset để vẽ mask sửa vùng
          </div>
        ) : (
          <Stage
            width={stageW}
            height={stageH}
            scaleX={zoom}
            scaleY={zoom}
            onMouseDown={handlePointerDown}
            onMouseMove={handlePointerMove}
            onMouseUp={handlePointerUp}
            onMouseLeave={handlePointerUp}
            onTouchStart={handlePointerDown}
            onTouchMove={handlePointerMove}
            onTouchEnd={handlePointerUp}
            className="cursor-crosshair"
          >
            <Layer>
              {imgEl && <KonvaImage image={imgEl} width={baseStageW} height={baseStageH} />}
            </Layer>
            <Layer>
              {strokes.map((s, idx) => (
                <Line
                  key={idx}
                  points={s.points}
                  stroke="rgba(239, 68, 68, 0.6)"
                  strokeWidth={s.size}
                  lineCap="round"
                  lineJoin="round"
                />
              ))}
              {rect && (
                <Rect
                  x={rect.x}
                  y={rect.y}
                  width={rect.w}
                  height={rect.h}
                  fill="rgba(239, 68, 68, 0.35)"
                  stroke="#ef4444"
                  strokeWidth={2}
                />
              )}
            </Layer>
          </Stage>
        )}
      </div>
    </div>
  );
}

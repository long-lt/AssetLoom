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
  const [rect, setRect] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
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
    setStrokes([]);
    setRect(null);
    onMaskChange({ mode: tool, maskBox: null, maskB64: null });
  }, [imageUrl]);

  const scaleX = imageWidth > 0 ? imageWidth / STAGE_SIZE : 1;
  const scaleY = imageHeight > 0 ? imageHeight / STAGE_SIZE : 1;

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

  function handlePointerDown(e: Konva.KonvaEventObject<MouseEvent>) {
    const pos = e.target.getStage()?.getPointerPosition();
    if (!pos || !imgEl) return;
    drawingRef.current = true;
    if (tool === "brush") {
      const next = [...strokes, { points: [pos.x, pos.y, pos.x + 0.1, pos.y + 0.1], size: brushSize }];
      setStrokes(next);
    } else {
      startRef.current = pos;
      setRect({ x: pos.x, y: pos.y, w: 0, h: 0 });
    }
  }

  function handlePointerMove(e: Konva.KonvaEventObject<MouseEvent>) {
    if (!drawingRef.current) return;
    const pos = e.target.getStage()?.getPointerPosition();
    if (!pos) return;
    if (tool === "brush") {
      setStrokes((prev) => {
        if (!prev.length) return prev;
        const last = prev[prev.length - 1];
        const updated = { ...last, points: [...last.points, pos.x, pos.y] };
        return [...prev.slice(0, -1), updated];
      });
    } else if (startRef.current) {
      const x = Math.min(startRef.current.x, pos.x);
      const y = Math.min(startRef.current.y, pos.y);
      const w = Math.abs(pos.x - startRef.current.x);
      const h = Math.abs(pos.y - startRef.current.y);
      setRect({ x, y, w, h });
    }
  }

  function handlePointerUp() {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    if (tool === "brush") {
      onMaskChange({ mode: "brush", maskBox: null, maskB64: exportBrushMask(strokes) });
    } else if (rect && rect.w >= 4 && rect.h >= 4) {
      const x0 = Math.max(0, Math.round(rect.x * scaleX));
      const y0 = Math.max(0, Math.round(rect.y * scaleY));
      const x1 = Math.min(imageWidth, Math.round((rect.x + rect.w) * scaleX));
      const y1 = Math.min(imageHeight, Math.round((rect.y + rect.h) * scaleY));
      onMaskChange({ mode: "rect", maskBox: [x0, y0, x1, y1], maskB64: null });
    }
  }

  function clearMask() {
    setStrokes([]);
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
              setRect(null);
            }}
            className={`rounded px-2.5 py-1 ${tool === "brush" ? "bg-sky-600 text-white" : "bg-slate-800 text-slate-300"}`}
          >
            Cọ tự do
          </button>
          <button
            type="button"
            onClick={() => {
              setTool("rect");
              setStrokes([]);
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
            onClick={clearMask}
            className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-slate-300 hover:bg-slate-700"
          >
            Xóa mask
          </button>
        </div>
      </div>

      <div className="flex justify-center rounded-lg border border-slate-800 bg-slate-950 p-2">
        {!imageUrl ? (
          <div className="flex h-[384px] w-[384px] items-center justify-center text-xs text-slate-500">
            Chọn hoặc nhập một ảnh Asset để vẽ mask sửa vùng
          </div>
        ) : (
          <Stage
            width={STAGE_SIZE}
            height={STAGE_SIZE}
            onMouseDown={handlePointerDown}
            onMouseMove={handlePointerMove}
            onMouseUp={handlePointerUp}
            className="cursor-crosshair"
          >
            <Layer>
              {imgEl && <KonvaImage image={imgEl} width={STAGE_SIZE} height={STAGE_SIZE} />}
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

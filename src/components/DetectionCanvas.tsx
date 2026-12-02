import React, { useEffect, useRef, useState } from 'react';
import type {
  FusedDetection,
  MaskRcnnDetection,
  Point2D,
  YoloDetection,
} from '../types/detection';
import { getSpeciesColor } from '../data/benchmarks';

export type ViewMode = 'hybrid' | 'yolo' | 'mask';

interface DetectionCanvasProps {
  imageUrl: string;
  imageAlt: string;
  mode: ViewMode;
  fused: FusedDetection[];
  yolo: YoloDetection[];
  mask: MaskRcnnDetection[];
  showBoxes: boolean;
  showMasks: boolean;
  showLabels: boolean;
  maskOpacity: number;
  selectedId: string | null;
  onSelectId: (id: string | null) => void;
}

function pointInPolygon(x: number, y: number, poly: Point2D[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function hexAlpha(hex: string, alpha: number): string {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16) || 6;
  const g = parseInt(clean.slice(2, 4), 16) || 182;
  const b = parseInt(clean.slice(4, 6), 16) || 212;
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, alpha)).toFixed(2)})`;
}

export const DetectionCanvas: React.FC<DetectionCanvasProps> = ({
  imageUrl,
  imageAlt,
  mode,
  fused,
  yolo,
  mask,
  showBoxes,
  showMasks,
  showLabels,
  maskOpacity,
  selectedId,
  onSelectId,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [imgError, setImgError] = useState(false);
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({
    w: 1344,
    h: 768,
  });
  const [cursorCoords, setCursorCoords] = useState<{ x: number; y: number } | null>(
    null
  );
  const [renderTick, setRenderTick] = useState(0);

  useEffect(() => {
    setImgLoaded(false);
    setImgError(false);
    const img = new Image();
    if (!imageUrl.startsWith('data:')) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => {
      imgRef.current = img;
      setNaturalSize({
        w: img.naturalWidth || 1344,
        h: img.naturalHeight || 768,
      });
      setImgLoaded(true);
    };
    img.onerror = () => {
      setImgError(true);
    };
    img.src = imageUrl;
  }, [imageUrl]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      setRenderTick((t) => t + 1);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [imgLoaded]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img || !imgLoaded) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));

    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);

    // Calibrated perimeter scale ticks
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.22)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 10; i++) {
      const tx = (width * i) / 10;
      const ty = (height * i) / 10;
      const len = i === 5 ? 7 : 4;
      ctx.beginPath();
      ctx.moveTo(tx, 0);
      ctx.lineTo(tx, len);
      ctx.moveTo(tx, height);
      ctx.lineTo(tx, height - len);
      ctx.moveTo(0, ty);
      ctx.lineTo(len, ty);
      ctx.moveTo(width, ty);
      ctx.lineTo(width - len, ty);
      ctx.stroke();
    }

    const drawLabel = (
      text: string,
      x: number,
      y: number,
      color: string,
      highlighted: boolean
    ) => {
      if (!showLabels) return;
      const isCompact = width < 480;
      ctx.font = isCompact
        ? '600 10px "IBM Plex Mono", monospace'
        : '600 11.5px "IBM Plex Mono", monospace';
      const padX = isCompact ? 5 : 7;
      const boxH = isCompact ? 18 : 21;
      const textWidth = ctx.measureText(text).width;
      const boxW = textWidth + padX * 2;
      const drawX = Math.max(4, Math.min(width - boxW - 4, x));
      const drawY = y - boxH - 3 >= 4 ? y - boxH - 3 : y + 4;

      ctx.fillStyle = highlighted ? 'rgba(6, 12, 22, 0.96)' : 'rgba(7, 11, 18, 0.88)';
      ctx.fillRect(drawX, drawY, boxW, boxH);
      ctx.fillStyle = color;
      ctx.fillRect(drawX, drawY, 2.5, boxH);
      ctx.strokeStyle = highlighted ? color : 'rgba(148, 163, 184, 0.35)';
      ctx.lineWidth = 1;
      ctx.strokeRect(drawX, drawY, boxW, boxH);

      ctx.fillStyle = '#F1F5F9';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, drawX + padX + 1, drawY + boxH / 2 + 0.5);
    };

    const drawCornerTicks = (
      x1: number,
      y1: number,
      bw: number,
      bh: number,
      highlighted: boolean
    ) => {
      const tick = Math.min(11, bw * 0.16, bh * 0.16);
      ctx.strokeStyle = highlighted ? '#F8FAFC' : 'rgba(241, 245, 249, 0.85)';
      ctx.lineWidth = highlighted ? 2 : 1.5;
      ctx.beginPath();
      ctx.moveTo(x1, y1 + tick);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x1 + tick, y1);
      ctx.moveTo(x1 + bw - tick, y1);
      ctx.lineTo(x1 + bw, y1);
      ctx.lineTo(x1 + bw, y1 + tick);
      ctx.moveTo(x1, y1 + bh - tick);
      ctx.lineTo(x1, y1 + bh);
      ctx.lineTo(x1 + tick, y1 + bh);
      ctx.moveTo(x1 + bw - tick, y1 + bh);
      ctx.lineTo(x1 + bw, y1 + bh);
      ctx.lineTo(x1 + bw, y1 + bh - tick);
      ctx.stroke();
    };

    const drawSmoothMask = (polygon: Point2D[], color: string, highlighted: boolean) => {
      if (polygon.length < 3) return;
      ctx.beginPath();
      const pts = polygon.map(([px, py]) => [px * width, py * height] as const);
      const last = pts[pts.length - 1];
      const first = pts[0];
      ctx.moveTo((last[0] + first[0]) / 2, (last[1] + first[1]) / 2);
      for (let i = 0; i < pts.length; i++) {
        const curr = pts[i];
        const next = pts[(i + 1) % pts.length];
        const mx = (curr[0] + next[0]) / 2;
        const my = (curr[1] + next[1]) / 2;
        ctx.quadraticCurveTo(curr[0], curr[1], mx, my);
      }
      ctx.closePath();

      const fillAlpha = highlighted ? Math.min(0.6, maskOpacity + 0.16) : maskOpacity;
      ctx.fillStyle = hexAlpha(color, fillAlpha);
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = highlighted ? 2.5 : 1.75;
      ctx.stroke();
    };

    if (mode === 'yolo') {
      for (const det of yolo) {
        const color = getSpeciesColor(det.species);
        const isSelected = selectedId === det.id;
        const x1 = det.bbox[0] * width;
        const y1 = det.bbox[1] * height;
        const bw = (det.bbox[2] - det.bbox[0]) * width;
        const bh = (det.bbox[3] - det.bbox[1]) * height;

        if (showBoxes) {
          ctx.strokeStyle = color;
          ctx.lineWidth = isSelected ? 2.5 : 1.75;
          ctx.strokeRect(x1, y1, bw, bh);
          if (isSelected) {
            ctx.fillStyle = hexAlpha(color, 0.16);
            ctx.fillRect(x1, y1, bw, bh);
          }
          drawCornerTicks(x1, y1, bw, bh, isSelected);
        }
        drawLabel(
          `${det.species} ${(det.confidence * 100).toFixed(0)}%`,
          x1,
          y1,
          color,
          isSelected
        );
      }
    } else if (mode === 'mask') {
      for (const det of mask) {
        const color = getSpeciesColor(det.species);
        const isSelected = selectedId === det.id;
        const x1 = det.bbox[0] * width;
        const y1 = det.bbox[1] * height;
        const bw = (det.bbox[2] - det.bbox[0]) * width;
        const bh = (det.bbox[3] - det.bbox[1]) * height;

        if (showMasks) {
          drawSmoothMask(det.polygon, color, isSelected);
        }

        if (showBoxes) {
          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = hexAlpha(color, 0.85);
          ctx.lineWidth = isSelected ? 2 : 1.25;
          ctx.strokeRect(x1, y1, bw, bh);
          ctx.restore();
        }

        drawLabel(
          `${det.species} ${(det.confidence * 100).toFixed(0)}%`,
          x1,
          y1,
          color,
          isSelected
        );
      }
    } else {
      for (const det of fused) {
        const color = getSpeciesColor(det.species);
        const isSelected = selectedId === det.id;
        const x1 = det.bbox[0] * width;
        const y1 = det.bbox[1] * height;
        const bw = (det.bbox[2] - det.bbox[0]) * width;
        const bh = (det.bbox[3] - det.bbox[1]) * height;

        if (showMasks) {
          drawSmoothMask(det.polygon, color, isSelected);
        }

        if (showBoxes) {
          ctx.save();
          if (det.source !== 'hybrid') {
            ctx.setLineDash([4, 4]);
          }
          ctx.strokeStyle = hexAlpha(color, isSelected ? 1 : 0.85);
          ctx.lineWidth = isSelected ? 2.5 : 1.5;
          ctx.strokeRect(x1, y1, bw, bh);
          ctx.restore();
          drawCornerTicks(x1, y1, bw, bh, isSelected);
        }

        if (isSelected) {
          const cx = x1 + bw / 2;
          const cy = y1 + bh / 2;
          ctx.strokeStyle = 'rgba(248, 250, 252, 0.65)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(cx - 8, cy);
          ctx.lineTo(cx + 8, cy);
          ctx.moveTo(cx, cy - 8);
          ctx.lineTo(cx, cy + 8);
          ctx.stroke();
        }

        const iouText =
          width >= 480 && det.source === 'hybrid'
            ? ` · IoU ${det.iou.toFixed(2)}`
            : '';
        drawLabel(
          `${det.species} ${(det.fusedConfidence * 100).toFixed(0)}%${iouText}`,
          x1,
          y1,
          color,
          isSelected
        );
      }
    }

    ctx.restore();
  }, [
    imgLoaded,
    mode,
    fused,
    yolo,
    mask,
    showBoxes,
    showMasks,
    showLabels,
    maskOpacity,
    selectedId,
    renderTick,
  ]);

  const handlePointerMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setCursorCoords({ x: nx, y: ny });
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;

    if (mode === 'hybrid') {
      const hit = fused.find(
        (d) =>
          (d.polygon.length >= 3 && pointInPolygon(nx, ny, d.polygon)) ||
          (nx >= d.bbox[0] && nx <= d.bbox[2] && ny >= d.bbox[1] && ny <= d.bbox[3])
      );
      onSelectId(hit ? hit.id : null);
    } else if (mode === 'yolo') {
      const hit = yolo.find(
        (d) => nx >= d.bbox[0] && nx <= d.bbox[2] && ny >= d.bbox[1] && ny <= d.bbox[3]
      );
      onSelectId(hit ? hit.id : null);
    } else {
      const hit = mask.find(
        (d) =>
          (d.polygon.length >= 3 && pointInPolygon(nx, ny, d.polygon)) ||
          (nx >= d.bbox[0] && nx <= d.bbox[2] && ny >= d.bbox[1] && ny <= d.bbox[3])
      );
      onSelectId(hit ? hit.id : null);
    }
  };

  return (
    <div
      className="relative w-full overflow-hidden bg-[#06090F]"
      style={{ aspectRatio: `${naturalSize.w} / ${naturalSize.h}` }}
    >
      {imgError ? (
        <div className="flex h-full w-full flex-col items-center justify-center bg-[#0B111B] p-6 text-center text-slate-300">
          <p className="text-sm font-medium text-slate-100">{imageAlt}</p>
          <p className="mt-1 text-xs text-slate-400">
            Unable to load aquaculture image frame.
          </p>
        </div>
      ) : (
        <canvas
          ref={canvasRef}
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setCursorCoords(null)}
          onClick={handleClick}
          aria-label={imageAlt}
          className="h-full w-full cursor-crosshair block"
        />
      )}

      {cursorCoords && (
        <div className="pointer-events-none hidden sm:block absolute right-3 bottom-3 rounded border border-slate-700/80 bg-[#06090F]/90 px-2 py-0.5 font-mono text-[11px] text-slate-200 tabular-nums">
          x {cursorCoords.x.toFixed(3)} · y {cursorCoords.y.toFixed(3)}
        </div>
      )}
    </div>
  );
};

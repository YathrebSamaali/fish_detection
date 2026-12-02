import React, { useState } from 'react';
import { YOLO_TRAINING_EPOCHS } from '../data/benchmarks';

export const TrainingChart: React.FC = () => {
  const [hoveredEpoch, setHoveredEpoch] = useState<number | null>(null);

  const width = 560;
  const height = 195;
  const padLeft = 42;
  const padRight = 18;
  const padTop = 14;
  const padBottom = 30;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const xForIndex = (idx: number) =>
    padLeft + (idx / Math.max(1, YOLO_TRAINING_EPOCHS.length - 1)) * plotW;
  const yForPct = (val: number) => padTop + (1 - val / 100) * plotH;

  const series = [
    { key: 'map50' as const, label: 'mAP@50', color: '#06B6D4', dashed: false },
    { key: 'recall' as const, label: 'Recall', color: '#3B82F6', dashed: false },
    { key: 'precision' as const, label: 'Precision', color: '#10B981', dashed: true },
    { key: 'map5095' as const, label: 'mAP@50-95', color: '#F59E0B', dashed: true },
  ];

  const activePoint =
    hoveredEpoch !== null
      ? YOLO_TRAINING_EPOCHS.find((e) => e.epoch === hoveredEpoch) ?? null
      : YOLO_TRAINING_EPOCHS[YOLO_TRAINING_EPOCHS.length - 1];

  const map50Line = YOLO_TRAINING_EPOCHS.map((pt, idx) => {
    const x = xForIndex(idx);
    const y = yForPct(pt.map50);
    return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`;
  }).join(' ');

  const map50Area = `${map50Line} L ${xForIndex(
    YOLO_TRAINING_EPOCHS.length - 1
  )} ${height - padBottom} L ${xForIndex(0)} ${height - padBottom} Z`;

  return (
    <div className="rounded-lg border border-slate-800/90 bg-[#0F172A] p-4 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.04)]">
      <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-slate-800 pb-2.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            YOLOv5l Validation Curve (Epochs 1–3)
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">
            403 val images · 961 instances · 640×640
          </p>
        </div>
        {activePoint && (
          <div className="flex items-center gap-3 font-mono text-xs text-slate-300 tabular-nums">
            <span className="font-semibold text-cyan-400">E{activePoint.epoch}</span>
            <span>mAP50 {activePoint.map50.toFixed(1)}%</span>
            <span>R {activePoint.recall.toFixed(1)}%</span>
            <span>P {activePoint.precision.toFixed(1)}%</span>
          </div>
        )}
      </div>

      <div className="mt-3">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto overflow-visible"
          role="img"
          aria-label="YOLOv5l training metric progression across epochs 1 to 3"
        >
          <defs>
            <linearGradient id="map50Fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#06B6D4" stopOpacity="0.24" />
              <stop offset="100%" stopColor="#06B6D4" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {[0, 25, 50, 75, 100].map((tick) => {
            const y = yForPct(tick);
            return (
              <g key={tick}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="#1E293B"
                  strokeWidth={1}
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-400 font-mono text-[10px]"
                >
                  {tick}%
                </text>
              </g>
            );
          })}

          {YOLO_TRAINING_EPOCHS.map((pt, idx) => {
            const x = xForIndex(idx);
            return (
              <g key={pt.epoch}>
                <line
                  x1={x}
                  y1={padTop}
                  x2={x}
                  y2={height - padBottom}
                  stroke={hoveredEpoch === pt.epoch ? '#38BDF8' : '#1E293B'}
                  strokeWidth={hoveredEpoch === pt.epoch ? 1.25 : 1}
                  strokeDasharray={hoveredEpoch === pt.epoch ? '3 3' : undefined}
                />
                <text
                  x={x}
                  y={height - 10}
                  textAnchor="middle"
                  className="fill-slate-400 font-mono text-[11px]"
                >
                  Epoch {pt.epoch}
                </text>
              </g>
            );
          })}

          <path d={map50Area} fill="url(#map50Fill)" />

          {series.map((s) => {
            const d = YOLO_TRAINING_EPOCHS.map((pt, idx) => {
              const x = xForIndex(idx);
              const y = yForPct(pt[s.key]);
              return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`;
            }).join(' ');
            return (
              <path
                key={s.key}
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={2.25}
                strokeDasharray={s.dashed ? '5 4' : undefined}
              />
            );
          })}

          {YOLO_TRAINING_EPOCHS.map((pt, idx) => {
            const x = xForIndex(idx);
            return (
              <g
                key={pt.epoch}
                onMouseEnter={() => setHoveredEpoch(pt.epoch)}
                onMouseLeave={() => setHoveredEpoch(null)}
                className="cursor-pointer"
              >
                <rect x={x - 36} y={padTop} width={72} height={plotH} fill="transparent" />
                {series.map((s) => (
                  <circle
                    key={s.key}
                    cx={x}
                    cy={yForPct(pt[s.key])}
                    r={hoveredEpoch === pt.epoch ? 4.5 : 3.5}
                    fill="#0F172A"
                    stroke={s.color}
                    strokeWidth={2}
                  />
                ))}
              </g>
            );
          })}
        </svg>
      </div>

      <div className="mt-2.5 flex flex-wrap items-center gap-4 text-xs text-slate-400">
        {series.map((s) => (
          <div key={s.key} className="flex items-center gap-1.5">
            <span
              className="inline-block h-0.5 w-3.5"
              style={{ backgroundColor: s.color }}
            />
            <span>{s.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

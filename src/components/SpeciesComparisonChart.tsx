import React from 'react';
import { SPECIES_PROFILES } from '../data/benchmarks';

export const SpeciesComparisonChart: React.FC = () => {
  return (
    <div className="rounded-lg border border-slate-800/90 bg-[#0F172A] p-4 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.04)]">
      <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-slate-800 pb-2.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Per-Species Accuracy: YOLOv5l vs. Mask R-CNN
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">
            YOLOv5l mAP@50 (%) vs. Detectron2 Segm AP (%)
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-xs bg-cyan-500" />
            YOLOv5l
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-xs bg-blue-500" />
            Mask R-CNN
          </span>
        </div>
      </div>

      <div className="mt-3.5 space-y-3">
        {SPECIES_PROFILES.map((sp) => (
          <div key={sp.id} className="space-y-1">
            <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5 text-xs">
              <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                <span className="font-medium text-slate-100">{sp.id}</span>
                <span className="text-slate-400 italic">{sp.scientificName}</span>
              </div>
              <span className="font-mono text-slate-400 tabular-nums shrink-0">
                {sp.valInstances} inst.
              </span>
            </div>

            <div className="space-y-1">
              <div className="flex items-center gap-2.5">
                <div className="h-2 flex-1 overflow-hidden rounded-xs bg-slate-800">
                  <div
                    className="h-full bg-cyan-500 transition-transform duration-200 origin-left"
                    style={{ width: `${sp.yoloMap50}%` }}
                  />
                </div>
                <span className="w-12 text-right font-mono text-[11px] text-slate-200 tabular-nums">
                  {sp.yoloMap50.toFixed(1)}%
                </span>
              </div>

              <div className="flex items-center gap-2.5">
                <div className="h-2 flex-1 overflow-hidden rounded-xs bg-slate-800">
                  <div
                    className="h-full bg-blue-500 transition-transform duration-200 origin-left"
                    style={{ width: `${sp.maskSegmAp}%` }}
                  />
                </div>
                <span className="w-12 text-right font-mono text-[11px] text-slate-400 tabular-nums">
                  {sp.maskSegmAp.toFixed(1)}%
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

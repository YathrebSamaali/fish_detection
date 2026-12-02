import React, { useMemo, useRef, useState } from 'react';
import { Eye, Loader2, RefreshCw, ScanLine, Upload, X } from 'lucide-react';
import { DetectionCanvas, type ViewMode } from './components/DetectionCanvas';
import { TrainingChart } from './components/TrainingChart';
import { SpeciesComparisonChart } from './components/SpeciesComparisonChart';
import {
  DATASET_SUMMARY,
  MODEL_BENCHMARKS,
  SPECIES_PROFILES,
  getSpeciesColor,
} from './data/benchmarks';
import { fuseDetections } from './lib/iouFusion';
import { detectFishLocally } from './lib/localDetector';
import type { MaskRcnnDetection, YoloDetection } from './types/detection';

type WorkspaceTab = 'workbench' | 'matrix' | 'benchmarks';

interface UploadedScene {
  id: string;
  title: string;
  imageUrl: string;
  resolution: string;
  yoloDetections: YoloDetection[];
  maskDetections: MaskRcnnDetection[];
}

const DEFAULT_FUSION_OPTIONS = {
  iouThreshold: 0.45,
  yoloConfThreshold: 0.25,
  maskConfThreshold: 0.25,
  requireMutualMatch: false,
};

function ConfidenceMeter({ value }: { value: number }) {
  const pct = Math.max(0, Math.min(100, Math.round(value * 100)));
  return (
    <div className="inline-flex items-center justify-end gap-2">
      <div className="hidden sm:block h-1 w-11 overflow-hidden rounded-full bg-slate-800">
        <div
          className="h-full rounded-full bg-cyan-400 transition-all duration-300"
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="font-mono font-semibold text-cyan-300 tabular-nums w-9 text-right">
        {pct}%
      </span>
    </div>
  );
}

export function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [activeTab, setActiveTab] = useState<WorkspaceTab>('workbench');
  const [uploadedScene, setUploadedScene] = useState<UploadedScene | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>('hybrid');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [isDetecting, setIsDetecting] = useState<boolean>(false);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [detectError, setDetectError] = useState<string | null>(null);
  const [lightboxImage, setLightboxImage] = useState<{
    title: string;
    subtitle: string;
    imageUrl: string;
  } | null>(null);
  const [brokenBenchImages, setBrokenBenchImages] = useState<Record<string, boolean>>({});

  const fusionResult = useMemo(() => {
    if (!uploadedScene) {
      return fuseDetections([], [], DEFAULT_FUSION_OPTIONS);
    }
    return fuseDetections(
      uploadedScene.yoloDetections,
      uploadedScene.maskDetections,
      DEFAULT_FUSION_OPTIONS
    );
  }, [uploadedScene]);

  const runLocalDetection = async (
    sceneId: string,
    sourceUrl: string,
    fileName: string
  ) => {
    setIsDetecting(true);
    setDetectError(null);
    setSelectedId(null);
    try {
      const { yoloDetections, maskDetections } = await detectFishLocally(
        sourceUrl,
        fileName
      );

      if (yoloDetections.length === 0 && maskDetections.length === 0) {
        setDetectError(
          'No fish or marine specimens were detected in this image.'
        );
      }

      setUploadedScene((prev) =>
        prev && prev.id === sceneId
          ? {
              ...prev,
              yoloDetections,
              maskDetections,
            }
          : prev
      );
    } catch (err) {
      setDetectError(
        err instanceof Error ? err.message : 'Unable to analyze uploaded image.'
      );
    } finally {
      setIsDetecting(false);
    }
  };

  const processUploadedFile = (file: File) => {
    if (!file.type.startsWith('image/')) return;
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      if (!result) return;

      const img = new Image();
      img.onload = () => {
        const sceneId = `upload-${Date.now()}`;
        setActiveTab('workbench');
        setUploadedScene({
          id: sceneId,
          title: file.name,
          imageUrl: result,
          resolution: `${img.naturalWidth} × ${img.naturalHeight}`,
          yoloDetections: [],
          maskDetections: [],
        });
        void runLocalDetection(sceneId, result, file.name);
      };
      img.src = result;
    };
    reader.readAsDataURL(file);
  };

  const handleFileSelected = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      processUploadedFile(file);
    }
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      processUploadedFile(file);
    }
  };

  const modeCounts = {
    hybrid: fusionResult.fused.length,
    yolo: fusionResult.activeYolo.length,
    mask: fusionResult.activeMask.length,
  };

  return (
    <div className="relative min-h-screen flex flex-col bg-[#05080F] text-slate-100">
      {/* Subtle studio top ambient light */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-x-0 top-0 h-72 bg-[radial-gradient(ellipse_75%_55%_at_50%_-15%,rgba(6,182,212,0.11),transparent)]"
      />

      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        onChange={handleFileSelected}
        className="hidden"
      />

      {/* Top Navigation Bar — Responsive Desktop & Mobile */}
      <header className="sticky top-0 z-30 border-b border-white/[0.07] bg-[#070B13]/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-3 px-4 py-2.5 sm:px-6 sm:py-3">
          <a
            href="#workbench"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('workbench');
            }}
            className="inline-flex items-center gap-2 text-sm font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0"
          >
            <span className="flex h-6 w-6 items-center justify-center rounded-md border border-cyan-500/35 bg-cyan-500/10 text-cyan-400">
              <ScanLine className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
            <span>Fish Species Detection</span>
          </a>

          <nav className="hidden md:flex items-center gap-8 text-xs font-medium">
            {(
              [
                { id: 'workbench', label: 'Inference Studio' },
                { id: 'matrix', label: 'IoU Fusion Matrix' },
                { id: 'benchmarks', label: 'Model Benchmarks' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`relative py-1.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === tab.id
                    ? 'text-cyan-300 font-semibold'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {tab.label}
                {activeTab === tab.id && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 -bottom-[13px] h-0.5 bg-cyan-400 shadow-[0_0_10px_rgba(34,211,238,0.8)]"
                  />
                )}
              </button>
            ))}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md bg-cyan-400 px-3 py-1.5 sm:px-3.5 text-xs font-semibold text-slate-950 shadow-[0_0_20px_-4px_rgba(34,211,238,0.55)] hover:bg-cyan-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400 transition-all whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Upload Image</span>
            </button>
          </div>
        </div>

        {/* Mobile Bottom Tab Strip inside Sticky Header */}
        <nav
          aria-label="Mobile sections"
          className="grid grid-cols-3 border-t border-white/[0.06] bg-[#05080F]/95 px-2 md:hidden"
        >
          {(
            [
              { id: 'workbench', label: 'Inference Studio' },
              { id: 'matrix', label: 'IoU Matrix' },
              { id: 'benchmarks', label: 'Benchmarks' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`relative py-2.5 text-center text-[11px] font-medium transition-colors whitespace-nowrap cursor-pointer ${
                activeTab === tab.id
                  ? 'text-cyan-300 font-semibold'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              {tab.label}
              {activeTab === tab.id && (
                <span
                  aria-hidden="true"
                  className="absolute inset-x-3 bottom-0 h-0.5 bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.8)]"
                />
              )}
            </button>
          ))}
        </nav>
      </header>

      <main className="relative z-10 mx-auto w-full max-w-[1440px] flex-1 px-3 py-3.5 sm:px-6 sm:py-5">
        {/* TAB 1: Minimal Precision Workbench — Uploaded Image + Hybrid / YOLO / Mask Table */}
        {activeTab === 'workbench' && (
          <section id="workbench">
            <div className="grid grid-cols-1 gap-3.5 sm:gap-5 lg:grid-cols-[minmax(0,1.38fr)_minmax(0,1fr)] lg:items-start">
              {/* Uploaded Image Viewport */}
              <div className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#0B111C] shadow-[0_24px_48px_-16px_rgba(0,0,0,0.7),inset_0_1px_0_0_rgba(255,255,255,0.06)]">
                {uploadedScene ? (
                  <>
                    <div className="flex items-center justify-between gap-2 border-b border-white/[0.07] bg-[#080D16] px-3 sm:px-4 py-2 text-xs">
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        <span className="font-semibold text-slate-100 truncate">
                          {uploadedScene.title}
                        </span>
                        <span className="hidden xs:inline text-slate-600" aria-hidden="true">
                          /
                        </span>
                        <span className="hidden sm:inline font-mono text-[11px] text-slate-400 tabular-nums shrink-0">
                          {uploadedScene.resolution}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="inline-flex items-center gap-1.5 rounded-md border border-white/10 bg-[#111927] px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-cyan-500/40 hover:bg-[#162032] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <RefreshCw className="h-3 w-3 text-slate-400" aria-hidden="true" />
                        Replace
                      </button>
                    </div>

                    {detectError && (
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-500/30 bg-amber-950/45 px-4 py-2 text-xs text-amber-200">
                        <span>{detectError}</span>
                        <button
                          type="button"
                          onClick={() =>
                            void runLocalDetection(
                              uploadedScene.id,
                              uploadedScene.imageUrl,
                              uploadedScene.title
                            )
                          }
                          className="rounded border border-amber-400/50 bg-amber-500/15 px-2.5 py-1 font-medium text-amber-100 hover:bg-amber-500/25 cursor-pointer"
                        >
                          Retry
                        </button>
                      </div>
                    )}

                    <div className="relative bg-[#05080F]">
                      <DetectionCanvas
                        imageUrl={uploadedScene.imageUrl}
                        imageAlt={uploadedScene.title}
                        mode={viewMode}
                        fused={fusionResult.fused}
                        yolo={fusionResult.activeYolo}
                        mask={fusionResult.activeMask}
                        showBoxes={true}
                        showMasks={true}
                        showLabels={true}
                        maskOpacity={0.28}
                        selectedId={selectedId}
                        onSelectId={setSelectedId}
                      />

                      {isDetecting && (
                        <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-[#05080F]/65 backdrop-blur-[2px]">
                          <div className="inline-flex items-center gap-2.5 rounded-lg border border-cyan-500/40 bg-[#080D16]/95 px-4 py-2.5 text-xs font-medium text-cyan-200 shadow-[0_12px_32px_rgba(0,0,0,0.65)]">
                            <Loader2
                              className="h-3.5 w-3.5 animate-spin text-cyan-400"
                              aria-hidden="true"
                            />
                            Running fish detection and segmentation...
                          </div>
                        </div>
                      )}
                    </div>
                  </>
                ) : (
                  <div className="p-2.5 sm:p-3">
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setIsDragOver(true);
                      }}
                      onDragLeave={() => setIsDragOver(false)}
                      onDrop={handleDrop}
                      onClick={() => fileInputRef.current?.click()}
                      className={`relative optical-grid-bg flex min-h-[240px] sm:min-h-[360px] lg:min-h-[460px] flex-col items-center justify-center rounded-lg border border-dashed p-5 sm:p-8 text-center transition-all cursor-pointer ${
                        isDragOver
                          ? 'border-cyan-400 bg-cyan-950/20 shadow-[inset_0_0_40px_rgba(6,182,212,0.12)]'
                          : 'border-slate-700/80 bg-[#070B13] hover:border-cyan-500/50 hover:bg-[#090F1A]'
                      }`}
                    >
                      {/* Precision optical corner brackets */}
                      <span
                        aria-hidden="true"
                        className="pointer-events-none absolute top-4 left-4 h-4 w-4 border-t border-l border-cyan-500/45"
                      />
                      <span
                        aria-hidden="true"
                        className="pointer-events-none absolute top-4 right-4 h-4 w-4 border-t border-r border-cyan-500/45"
                      />
                      <span
                        aria-hidden="true"
                        className="pointer-events-none absolute bottom-4 left-4 h-4 w-4 border-b border-l border-cyan-500/45"
                      />
                      <span
                        aria-hidden="true"
                        className="pointer-events-none absolute bottom-4 right-4 h-4 w-4 border-b border-r border-cyan-500/45"
                      />

                      <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-white/10 bg-[#0E1626] text-cyan-400 shadow-[0_8px_24px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.08)]">
                        <Upload className="h-5 w-5" aria-hidden="true" />
                      </div>
                      <p className="mt-4 font-display text-sm font-semibold tracking-tight text-slate-100">
                        Upload aquaculture or underwater image
                      </p>
                      <p className="mt-1.5 text-xs text-slate-400">
                        Drag and drop a frame here, or click to select from disk
                      </p>
                      <p className="mt-4 font-mono text-[11px] text-slate-500 tracking-wide">
                        PNG · JPG · WEBP
                      </p>
                    </div>
                  </div>
                )}
              </div>

              {/* Hybrid / YOLOv5 / Mask R-CNN Results Table */}
              <div className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#0B111C] shadow-[0_24px_48px_-16px_rgba(0,0,0,0.7),inset_0_1px_0_0_rgba(255,255,255,0.06)]">
                <div className="border-b border-white/[0.07] bg-[#080D16] p-2 sm:p-2.5">
                  <div className="grid grid-cols-3 gap-1 rounded-lg border border-white/[0.06] bg-[#05080F] p-1">
                    {(
                      [
                        { id: 'hybrid', label: 'Hybrid IoU', count: modeCounts.hybrid },
                        { id: 'yolo', label: 'YOLOv5', count: modeCounts.yolo },
                        { id: 'mask', label: 'Mask R-CNN', count: modeCounts.mask },
                      ] as const
                    ).map((item) => {
                      const active = viewMode === item.id;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => {
                            setViewMode(item.id);
                            setSelectedId(null);
                          }}
                          className={`flex items-center justify-center gap-1 sm:gap-1.5 rounded-md px-1.5 py-2 sm:px-2.5 sm:py-1.5 text-[11px] sm:text-xs font-medium transition-all whitespace-nowrap shrink-0 cursor-pointer ${
                            active
                              ? 'border border-cyan-500/30 bg-[#121D30] text-cyan-300 shadow-[0_2px_10px_rgba(6,182,212,0.12),inset_0_1px_0_rgba(255,255,255,0.06)]'
                              : 'border border-transparent text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          <span>{item.label}</span>
                          {uploadedScene && !isDetecting && (
                            <span
                              className={`font-mono text-[10px] sm:text-[11px] tabular-nums ${
                                active ? 'text-cyan-400/90' : 'text-slate-500'
                              }`}
                            >
                              {item.count}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Mobile Compact List View (< sm) */}
                <div className="sm:hidden divide-y divide-white/[0.05]">
                  {!uploadedScene ? (
                    <div className="px-4 py-10 text-center">
                      <p className="text-xs font-medium text-slate-300">
                        Awaiting image input
                      </p>
                      <p className="mt-1 text-[11px] text-slate-500">
                        Upload an image to populate Hybrid, YOLOv5, and Mask R-CNN detections.
                      </p>
                    </div>
                  ) : isDetecting ? (
                    <div className="px-4 py-10 text-center text-xs text-cyan-300">
                      <span className="inline-flex items-center gap-2">
                        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        Analyzing uploaded image...
                      </span>
                    </div>
                  ) : viewMode === 'hybrid' ? (
                    fusionResult.fused.length === 0 ? (
                      <div className="px-4 py-10 text-center text-xs text-slate-400">
                        No detections found for this image.
                      </div>
                    ) : (
                      fusionResult.fused.map((det) => {
                        const isSelected = selectedId === det.id;
                        const color = getSpeciesColor(det.species);
                        return (
                          <button
                            key={det.id}
                            type="button"
                            onClick={() => setSelectedId(isSelected ? null : det.id)}
                            className={`w-full px-4 py-3 text-left transition-colors cursor-pointer ${
                              isSelected ? 'bg-cyan-500/[0.11]' : 'hover:bg-white/[0.025]'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-2 text-xs font-medium text-slate-100">
                                <span
                                  className="inline-block h-2 w-2 rounded-xs shrink-0"
                                  style={{ backgroundColor: color }}
                                />
                                <span>{det.species}</span>
                                <span className="text-[11px] font-normal text-slate-400">
                                  · {det.source === 'hybrid' ? 'Hybrid' : det.source === 'yolo-only' ? 'YOLO' : 'Mask'}
                                </span>
                              </span>
                              <ConfidenceMeter value={det.fusedConfidence} />
                            </div>
                            <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-slate-400 tabular-nums">
                              <span>
                                YOLO {det.yoloConfidence !== null ? `${(det.yoloConfidence * 100).toFixed(0)}%` : '—'} · Mask {det.maskConfidence !== null ? `${(det.maskConfidence * 100).toFixed(0)}%` : '—'}
                              </span>
                              <span className="text-slate-300">
                                IoU {det.source === 'hybrid' ? det.iou.toFixed(3) : '—'}
                              </span>
                            </div>
                          </button>
                        );
                      })
                    )
                  ) : viewMode === 'yolo' ? (
                    fusionResult.activeYolo.length === 0 ? (
                      <div className="px-4 py-10 text-center text-xs text-slate-400">
                        No YOLOv5 detections found.
                      </div>
                    ) : (
                      fusionResult.activeYolo.map((det) => {
                        const isSelected = selectedId === det.id;
                        const color = getSpeciesColor(det.species);
                        return (
                          <button
                            key={det.id}
                            type="button"
                            onClick={() => setSelectedId(isSelected ? null : det.id)}
                            className={`w-full px-4 py-3 text-left transition-colors cursor-pointer ${
                              isSelected ? 'bg-cyan-500/[0.11]' : 'hover:bg-white/[0.025]'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-2 text-xs font-medium text-slate-100">
                                <span
                                  className="inline-block h-2 w-2 rounded-xs shrink-0"
                                  style={{ backgroundColor: color }}
                                />
                                <span>{det.species}</span>
                              </span>
                              <ConfidenceMeter value={det.confidence} />
                            </div>
                            <p className="mt-1.5 font-mono text-[11px] text-slate-400 tabular-nums">
                              BBox [{det.bbox.map((v) => v.toFixed(2)).join(', ')}]
                            </p>
                          </button>
                        );
                      })
                    )
                  ) : fusionResult.activeMask.length === 0 ? (
                    <div className="px-4 py-10 text-center text-xs text-slate-400">
                      No Mask R-CNN detections found.
                    </div>
                  ) : (
                    fusionResult.activeMask.map((det) => {
                      const isSelected = selectedId === det.id;
                      const color = getSpeciesColor(det.species);
                      return (
                        <button
                          key={det.id}
                          type="button"
                          onClick={() => setSelectedId(isSelected ? null : det.id)}
                          className={`w-full px-4 py-3 text-left transition-colors cursor-pointer ${
                            isSelected ? 'bg-cyan-500/[0.11]' : 'hover:bg-white/[0.025]'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-2 text-xs font-medium text-slate-100">
                              <span
                                className="inline-block h-2 w-2 rounded-xs shrink-0"
                                style={{ backgroundColor: color }}
                              />
                              <span>{det.species}</span>
                            </span>
                            <ConfidenceMeter value={det.confidence} />
                          </div>
                          <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-slate-400 tabular-nums">
                            <span>{det.polygon.length} pts</span>
                            <span>[{det.bbox.map((v) => v.toFixed(2)).join(', ')}]</span>
                          </div>
                        </button>
                      );
                    })
                  )}
                </div>

                {/* Desktop Data Table (>= sm) */}
                <div className="hidden sm:block overflow-x-auto">
                  {viewMode === 'hybrid' && (
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-white/[0.07] bg-[#090F1A] text-[11px] uppercase tracking-[0.06em] text-slate-400">
                        <tr>
                          <th className="px-4 py-3 font-semibold">Species</th>
                          <th className="px-3 py-3 font-semibold">Model</th>
                          <th className="px-3 py-3 font-semibold text-right">YOLO</th>
                          <th className="px-3 py-3 font-semibold text-right">Mask</th>
                          <th className="px-3 py-3 font-semibold text-right">Hybrid</th>
                          <th className="px-4 py-3 font-semibold text-right">IoU</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {!uploadedScene ? (
                          <tr>
                            <td colSpan={6} className="px-6 py-16 text-center">
                              <p className="text-xs font-medium text-slate-300">
                                Awaiting image input
                              </p>
                              <p className="mt-1 text-[11px] text-slate-500">
                                Upload an image to populate Hybrid, YOLOv5, and Mask R-CNN detections.
                              </p>
                            </td>
                          </tr>
                        ) : isDetecting ? (
                          <tr>
                            <td colSpan={6} className="px-6 py-16 text-center text-xs text-cyan-300">
                              <span className="inline-flex items-center gap-2">
                                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                                Analyzing uploaded image...
                              </span>
                            </td>
                          </tr>
                        ) : fusionResult.fused.length === 0 ? (
                          <tr>
                            <td colSpan={6} className="px-6 py-16 text-center text-xs text-slate-400">
                              No detections found for this image.
                            </td>
                          </tr>
                        ) : (
                          fusionResult.fused.map((det) => {
                            const isSelected = selectedId === det.id;
                            const color = getSpeciesColor(det.species);
                            return (
                              <tr
                                key={det.id}
                                onClick={() => setSelectedId(isSelected ? null : det.id)}
                                className={`cursor-pointer transition-colors ${
                                  isSelected
                                    ? 'bg-cyan-500/[0.11]'
                                    : 'hover:bg-white/[0.025]'
                                }`}
                              >
                                <td className="px-4 py-3 font-medium text-slate-100">
                                  <span className="inline-flex items-center gap-2.5">
                                    <span
                                      className={`inline-block h-2 w-2 rounded-xs shrink-0 transition-transform ${
                                        isSelected ? 'scale-125 ring-2 ring-cyan-300/60' : ''
                                      }`}
                                      style={{ backgroundColor: color }}
                                    />
                                    <span>{det.species}</span>
                                  </span>
                                </td>
                                <td className="px-3 py-3 text-slate-300 whitespace-nowrap">
                                  {det.source === 'hybrid'
                                    ? 'Hybrid'
                                    : det.source === 'yolo-only'
                                      ? 'YOLO'
                                      : 'Mask'}
                                </td>
                                <td className="px-3 py-3 text-right font-mono text-slate-400 tabular-nums">
                                  {det.yoloConfidence !== null
                                    ? `${(det.yoloConfidence * 100).toFixed(0)}%`
                                    : '—'}
                                </td>
                                <td className="px-3 py-3 text-right font-mono text-slate-400 tabular-nums">
                                  {det.maskConfidence !== null
                                    ? `${(det.maskConfidence * 100).toFixed(0)}%`
                                    : '—'}
                                </td>
                                <td className="px-3 py-3 text-right">
                                  <ConfidenceMeter value={det.fusedConfidence} />
                                </td>
                                <td className="px-4 py-3 text-right font-mono text-slate-300 tabular-nums">
                                  {det.source === 'hybrid' ? det.iou.toFixed(3) : '—'}
                                </td>
                              </tr>
                            );
                          })
                        )}
                      </tbody>
                    </table>
                  )}

                  {viewMode === 'yolo' && (
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-white/[0.07] bg-[#090F1A] text-[11px] uppercase tracking-[0.06em] text-slate-400">
                        <tr>
                          <th className="px-4 py-3 font-semibold">Species</th>
                          <th className="px-3 py-3 font-semibold text-right">Confidence</th>
                          <th className="px-4 py-3 font-semibold text-right">BBox [x1, y1, x2, y2]</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {!uploadedScene ? (
                          <tr>
                            <td colSpan={3} className="px-6 py-16 text-center">
                              <p className="text-xs font-medium text-slate-300">
                                Awaiting image input
                              </p>
                              <p className="mt-1 text-[11px] text-slate-500">
                                Upload an image to inspect YOLOv5 bounding boxes.
                              </p>
                            </td>
                          </tr>
                        ) : isDetecting ? (
                          <tr>
                            <td colSpan={3} className="px-6 py-16 text-center text-xs text-cyan-300">
                              <span className="inline-flex items-center gap-2">
                                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                                Analyzing uploaded image...
                              </span>
                            </td>
                          </tr>
                        ) : fusionResult.activeYolo.length === 0 ? (
                          <tr>
                            <td colSpan={3} className="px-6 py-16 text-center text-xs text-slate-400">
                              No YOLOv5 detections found.
                            </td>
                          </tr>
                        ) : (
                          fusionResult.activeYolo.map((det) => {
                            const isSelected = selectedId === det.id;
                            const color = getSpeciesColor(det.species);
                            return (
                              <tr
                                key={det.id}
                                onClick={() => setSelectedId(isSelected ? null : det.id)}
                                className={`cursor-pointer transition-colors ${
                                  isSelected
                                    ? 'bg-cyan-500/[0.11]'
                                    : 'hover:bg-white/[0.025]'
                                }`}
                              >
                                <td className="px-4 py-3 font-medium text-slate-100">
                                  <span className="inline-flex items-center gap-2.5">
                                    <span
                                      className={`inline-block h-2 w-2 rounded-xs shrink-0 transition-transform ${
                                        isSelected ? 'scale-125 ring-2 ring-cyan-300/60' : ''
                                      }`}
                                      style={{ backgroundColor: color }}
                                    />
                                    <span>{det.species}</span>
                                  </span>
                                </td>
                                <td className="px-3 py-3 text-right">
                                  <ConfidenceMeter value={det.confidence} />
                                </td>
                                <td className="px-4 py-3 text-right font-mono text-[11px] text-slate-300 tabular-nums">
                                  [{det.bbox.map((v) => v.toFixed(2)).join(', ')}]
                                </td>
                              </tr>
                            );
                          })
                        )}
                      </tbody>
                    </table>
                  )}

                  {viewMode === 'mask' && (
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-white/[0.07] bg-[#090F1A] text-[11px] uppercase tracking-[0.06em] text-slate-400">
                        <tr>
                          <th className="px-4 py-3 font-semibold">Species</th>
                          <th className="px-3 py-3 font-semibold text-right">Score</th>
                          <th className="px-3 py-3 font-semibold text-right">Vertices</th>
                          <th className="px-4 py-3 font-semibold text-right">BBox [x1, y1, x2, y2]</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {!uploadedScene ? (
                          <tr>
                            <td colSpan={4} className="px-6 py-16 text-center">
                              <p className="text-xs font-medium text-slate-300">
                                Awaiting image input
                              </p>
                              <p className="mt-1 text-[11px] text-slate-500">
                                Upload an image to inspect Mask R-CNN segmentation.
                              </p>
                            </td>
                          </tr>
                        ) : isDetecting ? (
                          <tr>
                            <td colSpan={4} className="px-6 py-16 text-center text-xs text-cyan-300">
                              <span className="inline-flex items-center gap-2">
                                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                                Analyzing uploaded image...
                              </span>
                            </td>
                          </tr>
                        ) : fusionResult.activeMask.length === 0 ? (
                          <tr>
                            <td colSpan={4} className="px-6 py-16 text-center text-xs text-slate-400">
                              No Mask R-CNN detections found.
                            </td>
                          </tr>
                        ) : (
                          fusionResult.activeMask.map((det) => {
                            const isSelected = selectedId === det.id;
                            const color = getSpeciesColor(det.species);
                            return (
                              <tr
                                key={det.id}
                                onClick={() => setSelectedId(isSelected ? null : det.id)}
                                className={`cursor-pointer transition-colors ${
                                  isSelected
                                    ? 'bg-cyan-500/[0.11]'
                                    : 'hover:bg-white/[0.025]'
                                }`}
                              >
                                <td className="px-4 py-3 font-medium text-slate-100">
                                  <span className="inline-flex items-center gap-2.5">
                                    <span
                                      className={`inline-block h-2 w-2 rounded-xs shrink-0 transition-transform ${
                                        isSelected ? 'scale-125 ring-2 ring-cyan-300/60' : ''
                                      }`}
                                      style={{ backgroundColor: color }}
                                    />
                                    <span>{det.species}</span>
                                  </span>
                                </td>
                                <td className="px-3 py-3 text-right">
                                  <ConfidenceMeter value={det.confidence} />
                                </td>
                                <td className="px-3 py-3 text-right font-mono text-slate-300 tabular-nums">
                                  {det.polygon.length} pts
                                </td>
                                <td className="px-4 py-3 text-right font-mono text-[11px] text-slate-300 tabular-nums">
                                  [{det.bbox.map((v) => v.toFixed(2)).join(', ')}]
                                </td>
                              </tr>
                            );
                          })
                        )}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            </div>
          </section>
        )}

        {/* TAB 2: IoU Matrix & Bounding Coordinates */}
        {activeTab === 'matrix' && (
          <section id="iou-matrix" className="space-y-4">
            {!uploadedScene ? (
              <div className="rounded-xl border border-white/[0.08] bg-[#0B111C] p-10 text-center shadow-[0_24px_48px_-16px_rgba(0,0,0,0.7),inset_0_1px_0_0_rgba(255,255,255,0.06)]">
                <p className="font-display text-sm font-semibold text-slate-100">
                  No uploaded image selected
                </p>
                <p className="mt-1.5 text-xs text-slate-400">
                  Upload an image in Inference Studio to compute the pairwise YOLOv5 × Mask R-CNN IoU matrix.
                </p>
                <button
                  type="button"
                  onClick={() => setActiveTab('workbench')}
                  className="mt-4 rounded-md bg-cyan-400 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-300 cursor-pointer"
                >
                  Open Inference Studio
                </button>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-white/[0.07] pb-3">
                  <div className="min-w-0 flex-1">
                    <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-100 break-words">
                      Pairwise IoU Fusion Matrix
                    </h1>
                    <p className="mt-0.5 text-xs text-slate-400 truncate">
                      {uploadedScene.title} · IoU ≥ {DEFAULT_FUSION_OPTIONS.iouThreshold.toFixed(2)} · {fusionResult.stats.hybridMatched} matched
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setActiveTab('workbench')}
                    className="text-xs font-medium text-cyan-400 hover:text-cyan-300 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Back to Inference Studio
                  </button>
                </div>

                <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]">
                  <div className="rounded-xl border border-white/[0.08] bg-[#0B111C] p-3.5 sm:p-4 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]">
                    <h2 className="text-sm font-semibold text-slate-100">
                      YOLOv5 × Mask R-CNN IoU Heatmap
                    </h2>
                    <p className="mt-0.5 text-xs text-slate-400">
                      Cells highlighted in cyan exceed IoU ≥ {DEFAULT_FUSION_OPTIONS.iouThreshold.toFixed(2)} and merge into hybrid masks.
                    </p>

                    {fusionResult.activeYolo.length === 0 ||
                    fusionResult.activeMask.length === 0 ? (
                      <p className="py-10 text-center text-xs text-slate-400">
                        Both YOLOv5 and Mask R-CNN detections are required for pairwise IoU computation.
                      </p>
                    ) : (
                      <div className="mt-4 overflow-x-auto">
                        <table className="w-full border-separate border-spacing-1 text-center font-mono text-xs tabular-nums">
                          <thead>
                            <tr>
                              <th className="p-1.5 text-left font-sans text-[11px] font-medium text-slate-400">
                                YOLO \ Mask
                              </th>
                              {fusionResult.activeMask.map((m, idx) => (
                                <th
                                  key={m.id}
                                  className="p-1.5 text-[11px] font-medium text-slate-300"
                                >
                                  M{idx + 1} ({m.species.slice(0, 6)})
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {fusionResult.activeYolo.map((y, yIdx) => (
                              <tr key={y.id}>
                                <td className="p-1.5 text-left text-[11px] font-medium text-slate-300 whitespace-nowrap">
                                  Y{yIdx + 1} ({y.species.slice(0, 6)})
                                </td>
                                {fusionResult.activeMask.map((m) => {
                                  const pair = fusionResult.iouMatrix.find(
                                    (p) => p.yoloId === y.id && p.maskId === m.id
                                  );
                                  const val = pair?.iou ?? 0;
                                  const matched = pair?.matched ?? false;
                                  return (
                                    <td
                                      key={m.id}
                                      style={{
                                        backgroundColor: matched
                                          ? `rgba(6, 182, 212, ${Math.max(0.18, val * 0.42).toFixed(2)})`
                                          : '#070B13',
                                      }}
                                      className={`rounded px-2 py-2 border ${
                                        matched
                                          ? 'border-cyan-500/70 font-semibold text-cyan-200'
                                          : val >= DEFAULT_FUSION_OPTIONS.iouThreshold
                                            ? 'border-slate-700 text-slate-200'
                                            : 'border-slate-800 text-slate-500'
                                      }`}
                                    >
                                      {val.toFixed(2)}
                                    </td>
                                  );
                                })}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  <div className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#0B111C] shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]">
                    {/* Mobile IoU Coordinates Cards */}
                    <div className="sm:hidden divide-y divide-white/[0.05]">
                      {fusionResult.fused.map((det) => (
                        <div key={det.id} className="px-4 py-3 space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-medium text-slate-100">
                              {det.species}
                            </span>
                            <span className="font-mono font-semibold text-cyan-400 tabular-nums">
                              IoU {det.source === 'hybrid' ? det.iou.toFixed(3) : '—'}
                            </span>
                          </div>
                          <div className="flex items-center justify-between font-mono text-[11px] text-slate-400 tabular-nums">
                            <span>Aspect {det.aspectRatio.toFixed(2)} · Area {(det.areaRatio * 100).toFixed(1)}%</span>
                          </div>
                          <p className="font-mono text-[11px] text-slate-300 tabular-nums">
                            [{det.bbox.map((v) => v.toFixed(3)).join(', ')}]
                          </p>
                        </div>
                      ))}
                    </div>

                    {/* Desktop IoU Coordinates Table */}
                    <div className="hidden sm:block overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="border-b border-white/[0.07] bg-[#080D16] text-[11px] uppercase tracking-[0.06em] text-slate-400">
                          <tr>
                            <th className="px-4 py-3 font-semibold">Species</th>
                            <th className="px-4 py-3 font-semibold">Box [xmin, ymin, xmax, ymax]</th>
                            <th className="px-4 py-3 font-semibold text-right">Aspect</th>
                            <th className="px-4 py-3 font-semibold text-right">Area</th>
                            <th className="px-4 py-3 font-semibold text-right">IoU</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-white/[0.05]">
                          {fusionResult.fused.map((det) => (
                            <tr key={det.id} className="hover:bg-white/[0.025]">
                              <td className="px-4 py-2.5 font-medium text-slate-100">
                                {det.species}
                              </td>
                              <td className="px-4 py-2.5 font-mono text-[11px] text-slate-300 tabular-nums whitespace-nowrap">
                                [{det.bbox.map((v) => v.toFixed(3)).join(', ')}]
                              </td>
                              <td className="px-4 py-2.5 text-right font-mono text-slate-300 tabular-nums">
                                {det.aspectRatio.toFixed(2)}
                              </td>
                              <td className="px-4 py-2.5 text-right font-mono text-slate-300 tabular-nums">
                                {(det.areaRatio * 100).toFixed(1)}%
                              </td>
                              <td className="px-4 py-2.5 text-right font-mono text-cyan-400 tabular-nums">
                                {det.source === 'hybrid' ? det.iou.toFixed(3) : '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              </>
            )}
          </section>
        )}

        {/* TAB 3: Benchmarks, Colab Figures & Species Evaluation */}
        {activeTab === 'benchmarks' && (
          <section id="benchmarks" className="space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-white/[0.07] pb-3">
              <div>
                <h1 className="text-lg font-bold tracking-tight text-slate-100">
                  Model Benchmarks &amp; Species Evaluation
                </h1>
                <p className="text-xs text-slate-400">
                  Roboflow Fish_Species-1 · {DATASET_SUMMARY.hybridAccuracyLift} hybrid accuracy lift · up to {DATASET_SUMMARY.hybridMaxSegmIoU} segmentation IoU
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-white/[0.08] bg-[#0B111C] p-4 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]">
                <div className="flex items-baseline justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-100">
                    {MODEL_BENCHMARKS.yolov5.name}
                  </h2>
                  <span className="font-mono text-xs text-slate-400 tabular-nums">
                    {MODEL_BENCHMARKS.yolov5.inferenceSpeed}
                  </span>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  {MODEL_BENCHMARKS.yolov5.architecture}
                </p>
                <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-3 sm:gap-2 border-t border-white/[0.07] pt-3 font-mono tabular-nums">
                  <div>
                    <p className="text-[11px] text-slate-400">Precision</p>
                    <p className="text-base font-semibold text-slate-100">
                      {MODEL_BENCHMARKS.yolov5.precision}%
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400">Recall</p>
                    <p className="text-base font-semibold text-slate-100">
                      {MODEL_BENCHMARKS.yolov5.recall}%
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400">mAP@50</p>
                    <p className="text-base font-semibold text-cyan-400">
                      {MODEL_BENCHMARKS.yolov5.map50}%
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400">mAP@50-95</p>
                    <p className="text-base font-semibold text-slate-100">
                      {MODEL_BENCHMARKS.yolov5.map5095}%
                    </p>
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-white/[0.08] bg-[#0B111C] p-4 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]">
                <div className="flex items-baseline justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-100">
                    {MODEL_BENCHMARKS.maskRcnn.name}
                  </h2>
                  <span className="font-mono text-xs text-slate-400 tabular-nums">
                    {MODEL_BENCHMARKS.maskRcnn.inferenceSpeed}
                  </span>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  {MODEL_BENCHMARKS.maskRcnn.architecture}
                </p>
                <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-3 sm:gap-2 border-t border-white/[0.07] pt-3 font-mono tabular-nums">
                  <div>
                    <p className="text-[11px] text-slate-400">Box AP</p>
                    <p className="text-base font-semibold text-slate-100">
                      {MODEL_BENCHMARKS.maskRcnn.boxAp}
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400">Box AP50</p>
                    <p className="text-base font-semibold text-slate-100">
                      {MODEL_BENCHMARKS.maskRcnn.boxAp50}
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400">Segm AP</p>
                    <p className="text-base font-semibold text-cyan-400">
                      {MODEL_BENCHMARKS.maskRcnn.segmAp}
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-400">Segm AP50</p>
                    <p className="text-base font-semibold text-slate-100">
                      {MODEL_BENCHMARKS.maskRcnn.segmAp50}
                    </p>
                  </div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <TrainingChart />
              <SpeciesComparisonChart />
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              {MODEL_BENCHMARKS.colabs.map((fig) => (
                <div
                  key={fig.id}
                  className="flex flex-col overflow-hidden rounded-xl border border-white/[0.08] bg-[#0B111C] shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]"
                >
                  <div className="relative aspect-16/9 bg-[#070B13]">
                    {brokenBenchImages[fig.id] ? (
                      <div className="flex h-full w-full items-center justify-center bg-[#070B13] p-4 text-xs text-slate-400">
                        {fig.title}
                      </div>
                    ) : (
                      <img
                        src={fig.imageUrl}
                        alt={fig.title}
                        referrerPolicy="no-referrer"
                        onError={() =>
                          setBrokenBenchImages((prev) => ({ ...prev, [fig.id]: true }))
                        }
                        className="h-full w-full object-cover"
                      />
                    )}
                    <button
                      type="button"
                      onClick={() => setLightboxImage(fig)}
                      aria-label={`Inspect ${fig.title}`}
                      className="absolute right-2 bottom-2 inline-flex items-center gap-1 rounded border border-slate-700 bg-[#05080F]/90 px-2 py-1 text-[11px] font-medium text-slate-100 hover:bg-slate-800 cursor-pointer"
                    >
                      <Eye className="h-3 w-3" aria-hidden="true" />
                      Inspect
                    </button>
                  </div>
                  <div className="px-3.5 py-2.5">
                    <h3 className="text-xs font-semibold text-slate-100">{fig.title}</h3>
                    <p className="mt-0.5 text-[11px] text-slate-400 line-clamp-2">
                      {fig.subtitle}
                    </p>
                  </div>
                </div>
              ))}
            </div>

            <div className="overflow-x-auto rounded-xl border border-white/[0.08] bg-[#0B111C] shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/[0.07] bg-[#080D16] text-[11px] uppercase tracking-[0.06em] text-slate-400">
                  <tr>
                    <th className="px-4 py-3 font-semibold">Class ID</th>
                    <th className="px-4 py-3 font-semibold">Taxonomy</th>
                    <th className="px-4 py-3 font-semibold text-right">Val</th>
                    <th className="px-4 py-3 font-semibold text-right">YOLO P / R</th>
                    <th className="px-4 py-3 font-semibold text-right">YOLO mAP50</th>
                    <th className="px-4 py-3 font-semibold text-right">Mask Box AP</th>
                    <th className="px-4 py-3 font-semibold text-right">Mask Segm AP</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {SPECIES_PROFILES.map((sp) => (
                    <tr key={sp.id} className="hover:bg-white/[0.025]">
                      <td className="px-4 py-2.5 font-medium text-slate-100 whitespace-nowrap">
                        <span className="inline-flex items-center gap-2">
                          <span
                            className="inline-block h-2 w-2 rounded-xs"
                            style={{ backgroundColor: sp.color }}
                          />
                          {sp.id}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-slate-300">
                        <span className="italic">{sp.scientificName}</span>
                        <span className="mx-1.5 text-slate-600">·</span>
                        <span className="text-slate-400">{sp.habitat}</span>
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-slate-300 tabular-nums">
                        {sp.valInstances}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-slate-400 tabular-nums whitespace-nowrap">
                        {sp.yoloPrecision.toFixed(1)}% / {sp.yoloRecall.toFixed(1)}%
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono font-semibold text-cyan-400 tabular-nums">
                        {sp.yoloMap50.toFixed(1)}%
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-slate-300 tabular-nums">
                        {sp.maskBoxAp.toFixed(2)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono font-semibold text-slate-100 tabular-nums">
                        {sp.maskSegmAp.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>

      <footer className="relative z-10 border-t border-white/[0.06] bg-[#070B13]">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 py-2.5 sm:gap-4 sm:px-6 text-[11px] text-slate-500">
          <p>Fish Species Detection · Hybrid YOLOv5 + Mask R-CNN</p>
          <p className="font-mono tabular-nums">
            Fish_Species-1 · {DATASET_SUMMARY.trainImages.toLocaleString()} Train / {DATASET_SUMMARY.validImages} Val · {DATASET_SUMMARY.activeClasses} Classes
          </p>
        </div>
      </footer>

      {/* Image Inspection Lightbox */}
      {lightboxImage && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-xs"
          onClick={() => setLightboxImage(null)}
        >
          <div
            className="w-full max-w-4xl overflow-hidden rounded-xl border border-white/10 bg-[#0B111C] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-white/[0.07] bg-[#080D16] px-5 py-3">
              <div>
                <h4 className="text-sm font-semibold text-slate-100">
                  {lightboxImage.title}
                </h4>
                <p className="text-xs text-slate-400">{lightboxImage.subtitle}</p>
              </div>
              <button
                type="button"
                onClick={() => setLightboxImage(null)}
                aria-label="Close modal"
                className="rounded p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 cursor-pointer"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
            <div className="bg-[#05080F] p-4">
              <img
                src={lightboxImage.imageUrl}
                alt={lightboxImage.title}
                referrerPolicy="no-referrer"
                className="mx-auto max-h-[75vh] w-auto object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;

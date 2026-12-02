export type FishSpeciesId =
  | 'Talipia'
  | 'seabass-AMWd'
  | 'seabream'
  | 'shrimp'
  | 'tuna'
  | string;

export type BoundingBox = [number, number, number, number]; // [xmin, ymin, xmax, ymax] normalized 0..1
export type Point2D = [number, number]; // [x, y] normalized 0..1

export interface YoloDetection {
  id: string;
  species: FishSpeciesId;
  confidence: number;
  bbox: BoundingBox;
}

export interface MaskRcnnDetection {
  id: string;
  species: FishSpeciesId;
  confidence: number;
  bbox: BoundingBox;
  polygon: Point2D[];
}

export type DetectionSource = 'hybrid' | 'yolo-only' | 'mask-only';

export interface FusedDetection {
  id: string;
  species: FishSpeciesId;
  fusedConfidence: number;
  yoloConfidence: number | null;
  maskConfidence: number | null;
  iou: number;
  source: DetectionSource;
  bbox: BoundingBox;
  polygon: Point2D[];
  areaRatio: number; // fraction of frame covered by mask/box (0..1)
  aspectRatio: number; // width / height
}

export interface IoUPairMatch {
  yoloId: string;
  maskId: string;
  yoloSpecies: FishSpeciesId;
  maskSpecies: FishSpeciesId;
  iou: number;
  matched: boolean;
}

export interface FusionResult {
  fused: FusedDetection[];
  activeYolo: YoloDetection[];
  activeMask: MaskRcnnDetection[];
  iouMatrix: IoUPairMatch[];
  stats: {
    totalDetected: number;
    hybridMatched: number;
    yoloOnly: number;
    maskOnly: number;
    meanIoU: number;
    meanConfidence: number;
    speciesCounts: Record<string, number>;
  };
}

export interface FusionParams {
  iouThreshold: number;
  yoloConfThreshold: number;
  maskConfThreshold: number;
  requireMutualMatch: boolean;
}

export interface SampleScene {
  id: string;
  title: string;
  habitat: string;
  imageUrl: string;
  resolution: string;
  description: string;
  yoloDetections: YoloDetection[];
  maskDetections: MaskRcnnDetection[];
}

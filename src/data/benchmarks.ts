export interface SpeciesProfile {
  id: string;
  label: string;
  scientificName: string;
  habitat: string;
  color: string;
  valInstances: number;
  yoloPrecision: number;
  yoloRecall: number;
  yoloMap50: number;
  yoloMap5095: number;
  maskBoxAp: number;
  maskSegmAp: number;
  notes: string;
}

export const SPECIES_PROFILES: SpeciesProfile[] = [
  {
    id: 'Talipia',
    label: 'Tilapia (Talipia)',
    scientificName: 'Oreochromis niloticus',
    habitat: 'Freshwater & brackish ponds',
    color: '#06B6D4', // Cyan
    valInstances: 304,
    yoloPrecision: 71.6,
    yoloRecall: 73.4,
    yoloMap50: 80.2,
    yoloMap5095: 60.8,
    maskBoxAp: 48.56,
    maskSegmAp: 50.62,
    notes: 'High instance density in training set; vertical banding aids silhouette segmentation.',
  },
  {
    id: 'seabass-AMWd',
    label: 'Seabass (seabass-AMWd)',
    scientificName: 'Dicentrarchus labrax',
    habitat: 'Coastal marine cages',
    color: '#3B82F6', // Cobalt
    valInstances: 154,
    yoloPrecision: 67.1,
    yoloRecall: 62.3,
    yoloMap50: 69.3,
    yoloMap5095: 52.9,
    maskBoxAp: 63.6,
    maskSegmAp: 67.87,
    notes: 'Strong Mask R-CNN segmentation score (67.87 AP) compensates for lower single-stage recall.',
  },
  {
    id: 'seabream',
    label: 'Gilthead Seabream',
    scientificName: 'Sparus aurata',
    habitat: 'Mediterranean sea cages',
    color: '#10B981', // Emerald
    valInstances: 167,
    yoloPrecision: 62.0,
    yoloRecall: 67.3,
    yoloMap50: 72.4,
    yoloMap5095: 52.1,
    maskBoxAp: 57.19,
    maskSegmAp: 61.6,
    notes: 'Reflective silver flanks benefit from IoU-based fusion in overlapping schools.',
  },
  {
    id: 'shrimp',
    label: 'Tiger Shrimp',
    scientificName: 'Penaeus monodon',
    habitat: 'Benthic coastal aquaculture',
    color: '#F59E0B', // Amber
    valInstances: 23,
    yoloPrecision: 80.2,
    yoloRecall: 95.7,
    yoloMap50: 96.9,
    yoloMap5095: 81.5,
    maskBoxAp: 84.91,
    maskSegmAp: 72.0,
    notes: 'Highest detection accuracy across both YOLOv5 (96.9% mAP50) and Mask R-CNN (84.91 Box AP).',
  },
  {
    id: 'tuna',
    label: 'Bluefin Tuna',
    scientificName: 'Thunnus thynnus',
    habitat: 'Offshore pelagic pens',
    color: '#6366F1', // Indigo
    valInstances: 313,
    yoloPrecision: 63.1,
    yoloRecall: 89.8,
    yoloMap50: 83.8,
    yoloMap5095: 60.0,
    maskBoxAp: 55.89,
    maskSegmAp: 56.59,
    notes: 'Largest validation sample count (313); fast swimming motion resolved with hybrid fusion.',
  },
];

export const SPECIES_COLOR_MAP: Record<string, string> = Object.fromEntries(
  SPECIES_PROFILES.map((s) => [s.id.toLowerCase(), s.color])
);

export function getSpeciesColor(species: string): string {
  return SPECIES_COLOR_MAP[species.toLowerCase()] ?? '#06B6D4';
}

export const DATASET_SUMMARY = {
  project: 'Roboflow Fish_Species-1 (COCO + YOLOv5)',
  trainImages: 3576,
  validImages: 403,
  validInstances: 961,
  activeClasses: 5,
  hybridAccuracyLift: '+12%',
  hybridMaxSegmIoU: '78%',
};

export const YOLO_TRAINING_EPOCHS = [
  {
    epoch: 1,
    boxLoss: 0.06302,
    objLoss: 0.03799,
    clsLoss: 0.04232,
    precision: 31.4,
    recall: 52.3,
    map50: 34.6,
    map5095: 18.2,
  },
  {
    epoch: 2,
    boxLoss: 0.04094,
    objLoss: 0.02753,
    clsLoss: 0.02949,
    precision: 52.3,
    recall: 69.6,
    map50: 59.6,
    map5095: 37.6,
  },
  {
    epoch: 3,
    boxLoss: 0.03282,
    objLoss: 0.02451,
    clsLoss: 0.02304,
    precision: 68.7,
    recall: 77.5,
    map50: 80.5,
    map5095: 61.6,
  },
];

export const MODEL_BENCHMARKS = {
  yolov5: {
    name: 'YOLOv5l',
    architecture: '368 layers · 46.16M params · 108.3 GFLOPs',
    inputSize: '640 × 640 px',
    precision: 68.8,
    recall: 77.7,
    map50: 80.5,
    map5095: 61.5,
    inferenceSpeed: '57.7 ms / image',
  },
  maskRcnn: {
    name: 'Mask R-CNN (Detectron2)',
    architecture: 'ResNet-50 FPN 3x · 3,300 iterations',
    inputSize: '800–1333 px',
    boxAp: 62.03,
    boxAp50: 76.48,
    boxAp75: 72.67,
    segmAp: 61.74,
    segmAp50: 76.89,
    segmAp75: 72.02,
    inferenceSpeed: '88.3 ms / image',
  },
  colabs: [
    {
      id: 'yolo-ref',
      title: 'YOLOv5 Detection Output',
      subtitle: 'Single-pass bounding boxes and confidence labels across seabream, shrimp, and tilapia scenes.',
      imageUrl: '/images/yolo_detection.png',
    },
    {
      id: 'mask-ref',
      title: 'Mask R-CNN Instance Segmentation',
      subtitle: 'Pixel-level Detectron2 instance masks isolating overlapping fish silhouettes.',
      imageUrl: '/images/mask_rcnn_segmentation.png',
    },
    {
      id: 'hybrid-ref',
      title: 'Hybrid YOLOv5 + Mask R-CNN Fusion',
      subtitle: 'IoU-merged predictions combining YOLO localization with Mask R-CNN pixel contours.',
      imageUrl: '/images/hybrid_result.png',
    },
  ],
};

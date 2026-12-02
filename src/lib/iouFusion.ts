import type {
  BoundingBox,
  FusedDetection,
  FusionParams,
  FusionResult,
  IoUPairMatch,
  MaskRcnnDetection,
  Point2D,
  YoloDetection,
} from '../types/detection.ts';

export function computeBoxIoU(a: BoundingBox, b: BoundingBox): number {
  const xA = Math.max(a[0], b[0]);
  const yA = Math.max(a[1], b[1]);
  const xB = Math.min(a[2], b[2]);
  const yB = Math.min(a[3], b[3]);

  const interWidth = Math.max(0, xB - xA);
  const interHeight = Math.max(0, yB - yA);
  const interArea = interWidth * interHeight;

  if (interArea <= 0) return 0;

  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const unionArea = areaA + areaB - interArea;

  if (unionArea <= 0) return 0;
  return interArea / unionArea;
}

export function computePolygonArea(polygon: Point2D[]): number {
  if (polygon.length < 3) return 0;
  let area = 0;
  for (let i = 0; i < polygon.length; i++) {
    const [x1, y1] = polygon[i];
    const [x2, y2] = polygon[(i + 1) % polygon.length];
    area += x1 * y2 - x2 * y1;
  }
  return Math.abs(area) / 2;
}

export function boxToEllipsePolygon(bbox: BoundingBox, steps = 16): Point2D[] {
  const cx = (bbox[0] + bbox[2]) / 2;
  const cy = (bbox[1] + bbox[3]) / 2;
  const rx = Math.max(0.005, (bbox[2] - bbox[0]) / 2);
  const ry = Math.max(0.005, (bbox[3] - bbox[1]) / 2);
  const pts: Point2D[] = [];
  for (let i = 0; i < steps; i++) {
    const theta = (2 * Math.PI * i) / steps;
    pts.push([cx + rx * Math.cos(theta), cy + ry * Math.sin(theta)]);
  }
  return pts;
}

export function fuseDetections(
  yoloDetections: YoloDetection[],
  maskDetections: MaskRcnnDetection[],
  params: FusionParams
): FusionResult {
  const activeYolo = yoloDetections.filter((d) => d.confidence >= params.yoloConfThreshold);
  const activeMask = maskDetections.filter((d) => d.confidence >= params.maskConfThreshold);

  const pairs: IoUPairMatch[] = [];
  for (const y of activeYolo) {
    for (const m of activeMask) {
      pairs.push({
        yoloId: y.id,
        maskId: m.id,
        yoloSpecies: y.species,
        maskSpecies: m.species,
        iou: computeBoxIoU(y.bbox, m.bbox),
        matched: false,
      });
    }
  }

  // Greedy bipartite matching ordered by IoU + class agreement bonus
  const sortedCandidates = [...pairs].sort((a, b) => {
    const scoreA = a.iou + (a.yoloSpecies === a.maskSpecies ? 0.08 : 0);
    const scoreB = b.iou + (b.yoloSpecies === b.maskSpecies ? 0.08 : 0);
    return scoreB - scoreA;
  });

  const usedYolo = new Set<string>();
  const usedMask = new Set<string>();
  const fused: FusedDetection[] = [];

  for (const candidate of sortedCandidates) {
    if (candidate.iou < params.iouThreshold) continue;
    if (usedYolo.has(candidate.yoloId) || usedMask.has(candidate.maskId)) continue;

    const y = activeYolo.find((item) => item.id === candidate.yoloId);
    const m = activeMask.find((item) => item.id === candidate.maskId);
    if (!y || !m) continue;

    usedYolo.add(y.id);
    usedMask.add(m.id);
    candidate.matched = true;

    const wY = y.confidence;
    const wM = m.confidence;
    const wSum = wY + wM || 1;
    const fusedBox: BoundingBox = [
      (y.bbox[0] * wY + m.bbox[0] * wM) / wSum,
      (y.bbox[1] * wY + m.bbox[1] * wM) / wSum,
      (y.bbox[2] * wY + m.bbox[2] * wM) / wSum,
      (y.bbox[3] * wY + m.bbox[3] * wM) / wSum,
    ];

    const sameSpecies = y.species.toLowerCase() === m.species.toLowerCase();
    const chosenSpecies = y.confidence >= m.confidence ? y.species : m.species;
    const fusedConfidence = Math.min(
      0.99,
      0.55 * Math.max(y.confidence, m.confidence) +
        0.45 * Math.min(y.confidence, m.confidence) +
        0.08 * candidate.iou +
        (sameSpecies ? 0.04 : 0)
    );

    const polygon = m.polygon.length >= 3 ? m.polygon : boxToEllipsePolygon(fusedBox);
    const areaRatio = computePolygonArea(polygon);
    const width = Math.max(0.001, fusedBox[2] - fusedBox[0]);
    const height = Math.max(0.001, fusedBox[3] - fusedBox[1]);

    fused.push({
      id: `hybrid-${y.id}-${m.id}`,
      species: chosenSpecies,
      fusedConfidence,
      yoloConfidence: y.confidence,
      maskConfidence: m.confidence,
      iou: candidate.iou,
      source: 'hybrid',
      bbox: fusedBox,
      polygon,
      areaRatio,
      aspectRatio: width / height,
    });
  }

  if (!params.requireMutualMatch) {
    for (const y of activeYolo) {
      if (usedYolo.has(y.id)) continue;
      const width = Math.max(0.001, y.bbox[2] - y.bbox[0]);
      const height = Math.max(0.001, y.bbox[3] - y.bbox[1]);
      const fallbackPoly = boxToEllipsePolygon(y.bbox);
      fused.push({
        id: `yolo-${y.id}`,
        species: y.species,
        fusedConfidence: y.confidence,
        yoloConfidence: y.confidence,
        maskConfidence: null,
        iou: 0,
        source: 'yolo-only',
        bbox: y.bbox,
        polygon: fallbackPoly,
        areaRatio: computePolygonArea(fallbackPoly),
        aspectRatio: width / height,
      });
    }

    for (const m of activeMask) {
      if (usedMask.has(m.id)) continue;
      const width = Math.max(0.001, m.bbox[2] - m.bbox[0]);
      const height = Math.max(0.001, m.bbox[3] - m.bbox[1]);
      const polygon = m.polygon.length >= 3 ? m.polygon : boxToEllipsePolygon(m.bbox);
      fused.push({
        id: `mask-${m.id}`,
        species: m.species,
        fusedConfidence: m.confidence,
        yoloConfidence: null,
        maskConfidence: m.confidence,
        iou: 0,
        source: 'mask-only',
        bbox: m.bbox,
        polygon,
        areaRatio: computePolygonArea(polygon),
        aspectRatio: width / height,
      });
    }
  }

  fused.sort((a, b) => b.fusedConfidence - a.fusedConfidence);

  const speciesCounts: Record<string, number> = {};
  for (const item of fused) {
    speciesCounts[item.species] = (speciesCounts[item.species] || 0) + 1;
  }

  const hybridItems = fused.filter((d) => d.source === 'hybrid');
  const meanIoU =
    hybridItems.length > 0
      ? hybridItems.reduce((acc, d) => acc + d.iou, 0) / hybridItems.length
      : 0;
  const meanConfidence =
    fused.length > 0
      ? fused.reduce((acc, d) => acc + d.fusedConfidence, 0) / fused.length
      : 0;

  return {
    fused,
    activeYolo,
    activeMask,
    iouMatrix: pairs,
    stats: {
      totalDetected: fused.length,
      hybridMatched: hybridItems.length,
      yoloOnly: fused.filter((d) => d.source === 'yolo-only').length,
      maskOnly: fused.filter((d) => d.source === 'mask-only').length,
      meanIoU,
      meanConfidence,
      speciesCounts,
    },
  };
}

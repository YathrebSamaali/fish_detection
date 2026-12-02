import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProd = process.env.NODE_ENV === 'production';

function createGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function isTransientError(err: unknown): boolean {
  const text = err instanceof Error ? err.message : String(err);
  return (
    text.includes('503') ||
    text.includes('429') ||
    text.includes('UNAVAILABLE') ||
    text.includes('RESOURCE_EXHAUSTED') ||
    text.includes('high demand') ||
    text.includes('ECONNRESET') ||
    text.includes('ETIMEDOUT')
  );
}

async function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      visionConfigured: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  app.post('/api/detect', async (req, res) => {
    const ai = createGeminiClient();
    if (!ai) {
      return res.status(503).json({
        error:
          'Live vision detection requires GEMINI_API_KEY in Settings > Secrets. Preloaded aquaculture samples remain interactive offline.',
      });
    }

    const { imageBase64, mimeType, imageWidth, imageHeight } = req.body as {
      imageBase64?: string;
      mimeType?: string;
      imageWidth?: number;
      imageHeight?: number;
    };

    if (!imageBase64 || typeof imageBase64 !== 'string') {
      return res.status(400).json({ error: 'Missing imageBase64 payload.' });
    }

    const cleanBase64 = imageBase64.replace(/^data:[^;]+;base64,/, '');
    const safeMimeType =
      typeof mimeType === 'string' && mimeType.startsWith('image/')
        ? mimeType
        : 'image/jpeg';

    const prompt = `You are an aquaculture computer-vision pipeline combining YOLOv5 object detection and Mask R-CNN instance segmentation.
Inspect the underwater or aquaculture image and detect every visible fish, shrimp, or marine specimen.

Classify each specimen into the closest matching repository label when applicable:
- "Talipia" (tilapia)
- "seabass-AMWd" (seabass)
- "seabream" (seabream / porgy)
- "shrimp" (shrimp / prawn)
- "tuna" (tuna)
If a clearly different fish or marine species appears, return its concise common lowercase name.

For each specimen, output BOTH:
1. "yoloDetections": bounding box [xmin, ymin, xmax, ymax] strictly in normalized 0.0 to 1.0 coordinates (relative to image width and height) and confidence (0.0 to 1.0).
2. "maskDetections": bounding box [xmin, ymin, xmax, ymax] strictly in normalized 0.0 to 1.0 coordinates, mask confidence (0.0 to 1.0), and a 10-to-16 point polygon tracing the specimen silhouette (ordered around the perimeter, normalized 0.0 to 1.0).`;

    const modelPlan = [
      'gemini-4-hydrogen',
      'gemini-4-hydrogen',
      'gemini-3.1-flash-lite',
      'gemini-3.1-flash-lite',
    ];
    let lastError: unknown = null;

    for (let attempt = 0; attempt < modelPlan.length; attempt++) {
      const activeModel = modelPlan[attempt];
      try {
        const response = await ai.models.generateContent({
          model: activeModel,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: safeMimeType,
                  data: cleanBase64,
                },
              },
              { text: prompt },
            ],
          },
          config: {
            ...(activeModel === 'gemini-4-hydrogen'
              ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
              : {}),
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                yoloDetections: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      id: { type: Type.STRING },
                      species: { type: Type.STRING },
                      confidence: { type: Type.NUMBER },
                      bbox: {
                        type: Type.ARRAY,
                        items: { type: Type.NUMBER },
                      },
                    },
                    required: ['id', 'species', 'confidence', 'bbox'],
                  },
                },
                maskDetections: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      id: { type: Type.STRING },
                      species: { type: Type.STRING },
                      confidence: { type: Type.NUMBER },
                      bbox: {
                        type: Type.ARRAY,
                        items: { type: Type.NUMBER },
                      },
                      polygon: {
                        type: Type.ARRAY,
                        items: {
                          type: Type.ARRAY,
                          items: { type: Type.NUMBER },
                        },
                      },
                    },
                    required: ['id', 'species', 'confidence', 'bbox', 'polygon'],
                  },
                },
              },
              required: ['yoloDetections', 'maskDetections'],
            },
          },
        });

        const rawText = (response.text ?? '{}').trim();
        const parsed = JSON.parse(rawText) as {
          yoloDetections?: Array<{
            id: string;
            species: string;
            confidence: number;
            bbox: number[];
          }>;
          maskDetections?: Array<{
            id: string;
            species: string;
            confidence: number;
            bbox: number[];
            polygon: number[][];
          }>;
        };

        const clamp01 = (v: number) =>
          Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));

        const normConf = (c: number) => {
          if (!Number.isFinite(c)) return 0.75;
          return clamp01(c > 1.05 ? c / 100 : c);
        };

        // Detect if model returned 0..1000 or pixel coordinates instead of 0..1
        const allCoords: number[] = [];
        for (const d of parsed.yoloDetections ?? []) {
          for (const n of d.bbox ?? []) allCoords.push(n);
        }
        for (const d of parsed.maskDetections ?? []) {
          for (const n of d.bbox ?? []) allCoords.push(n);
          for (const pt of d.polygon ?? []) {
            if (Array.isArray(pt)) {
              for (const n of pt) allCoords.push(n);
            }
          }
        }
        const maxCoord = allCoords.length > 0 ? Math.max(...allCoords) : 1;

        let xScale = 1;
        let yScale = 1;
        if (maxCoord > 1.05) {
          if (
            typeof imageWidth === 'number' &&
            typeof imageHeight === 'number' &&
            imageWidth > 0 &&
            imageHeight > 0 &&
            maxCoord > 1000
          ) {
            xScale = imageWidth;
            yScale = imageHeight;
          } else {
            xScale = 1000;
            yScale = 1000;
          }
        }

        const sanitizeBox = (box: number[]): [number, number, number, number] => {
          const x1 = clamp01((box[0] ?? 0) / xScale);
          const y1 = clamp01((box[1] ?? 0) / yScale);
          const x2 = clamp01((box[2] ?? 1) / xScale);
          const y2 = clamp01((box[3] ?? 1) / yScale);
          return [
            Math.min(x1, x2),
            Math.min(y1, y2),
            Math.max(x1, x2),
            Math.max(y1, y2),
          ];
        };

        const yoloDetections = (parsed.yoloDetections ?? []).map((d, idx) => ({
          id: d.id || `y-${idx + 1}`,
          species: d.species || 'fish',
          confidence: normConf(d.confidence),
          bbox: sanitizeBox(d.bbox ?? [0.1, 0.1, 0.5, 0.5]),
        }));

        const maskDetections = (parsed.maskDetections ?? []).map((d, idx) => ({
          id: d.id || `m-${idx + 1}`,
          species: d.species || 'fish',
          confidence: normConf(d.confidence),
          bbox: sanitizeBox(d.bbox ?? [0.1, 0.1, 0.5, 0.5]),
          polygon: (d.polygon ?? [])
            .filter((pt) => Array.isArray(pt) && pt.length >= 2)
            .map(
              (pt) =>
                [
                  clamp01(pt[0] / xScale),
                  clamp01(pt[1] / yScale),
                ] as [number, number]
            ),
        }));

        // Guarantee Mask R-CNN and YOLOv5 stay populated if one array returned empty
        if (yoloDetections.length === 0 && maskDetections.length > 0) {
          for (const m of maskDetections) {
            yoloDetections.push({
              id: `y-${m.id}`,
              species: m.species,
              confidence: Math.max(0.4, m.confidence - 0.04),
              bbox: m.bbox,
            });
          }
        } else if (maskDetections.length === 0 && yoloDetections.length > 0) {
          for (const y of yoloDetections) {
            maskDetections.push({
              id: `m-${y.id}`,
              species: y.species,
              confidence: y.confidence,
              bbox: y.bbox,
              polygon: [],
            });
          }
        }

        return res.json({ yoloDetections, maskDetections });
      } catch (err) {
        lastError = err;
        if (attempt < modelPlan.length - 1 && isTransientError(err)) {
          await sleep(750 * Math.pow(2, attempt));
          continue;
        }
        break;
      }
    }

    const message =
      lastError instanceof Error
        ? lastError.message
        : 'Vision detection failed upstream.';
    return res.status(502).json({
      error: isTransientError(lastError)
        ? 'Vision model is temporarily busy (503). Click Retry Detection to run inference again.'
        : message,
    });
  });

  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  app.use(
    (
      err: unknown,
      req: express.Request,
      res: express.Response,
      next: express.NextFunction
    ) => {
      if (req.path.startsWith('/api')) {
        const status =
          typeof err === 'object' &&
          err !== null &&
          'status' in err &&
          typeof (err as { status?: number }).status === 'number'
            ? (err as { status: number }).status
            : 500;
        const message =
          err instanceof Error ? err.message : 'Unexpected server error.';
        return res.status(status).json({ error: message });
      }
      return next(err);
    }
  );

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.use((_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Fish Species Detection server running at http://0.0.0.0:${PORT}`);
  });
}

startServer();

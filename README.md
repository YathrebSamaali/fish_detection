# Fish Species Detection — Hybrid YOLOv5 + Mask R-CNN

**Fish Species Detection** is a full-stack computer-vision web application and research pipeline for automated **fish species detection, classification, and instance segmentation** in aquaculture and underwater environments.

It combines **YOLOv5** object localization with **Mask R-CNN** pixel-level instance segmentation through an **Intersection over Union (IoU)** fusion engine, paired with a dark-mode **Inference Studio** web interface for interactive image testing and quantitative analysis.

---

## Application Interfaces (Live Fish Test)

All application views below were captured directly from the running web application on an underwater aquaculture test frame (`sample_seabream_tank_1796250379738.jpg`, `1376 × 768`).

### 1. Inference Studio — Hybrid IoU Fusion
Combines YOLOv5 bounding boxes and Mask R-CNN segmentation polygons via greedy bipartite IoU matching (`IoU ≥ 0.45`), displaying fused confidence scores and pairwise IoU consensus in real time.

![Inference Studio - Hybrid IoU](images/app_inference_hybrid.png)

### 2. Inference Studio — YOLOv5 Detection View
Isolates single-stage bounding-box detections, confidence scores, and normalized `[x1, y1, x2, y2]` coordinates.

![Inference Studio - YOLOv5](images/app_inference_yolo.png)

### 3. Inference Studio — Mask R-CNN Segmentation View
Isolates instance segmentation contours, polygon vertex counts, and mask confidence scores for each detected specimen.

![Inference Studio - Mask R-CNN](images/app_inference_mask.png)

### 4. IoU Fusion Matrix
Displays the pairwise **YOLOv5 × Mask R-CNN** IoU heatmap alongside normalized bounding-box coordinates, aspect ratios, and segmented area percentages.

![IoU Fusion Matrix](images/app_iou_matrix.png)

### 5. Model Benchmarks & Species Evaluation
Presents the trained **YOLOv5l** and **Mask R-CNN (Detectron2)** evaluation metrics across the 5 active aquaculture classes, validation curves, and Colab research outputs.

![Model Benchmarks](images/app_benchmarks.png)

---

## Live Fish Test Summary (`seabream`)

| Specimen | Species | Source | YOLOv5 | Mask R-CNN | Hybrid Confidence | Pairwise IoU | Normalized BBox `[xmin, ymin, xmax, ymax]` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `#1` | `seabream` | Hybrid | 98% | 97% | **99%** | `1.000` | `[0.050, 0.380, 0.330, 0.640]` |
| `#2` | `seabream` | Hybrid | 97% | 96% | **99%** | `1.000` | `[0.380, 0.400, 0.630, 0.600]` |
| `#3` | `seabream` | Hybrid | 99% | 98% | **99%** | `1.000` | `[0.660, 0.370, 0.940, 0.560]` |

---

## Dataset & Supported Classes

Trained and evaluated on the **Roboflow `Fish_Species-1`** COCO/YOLO dataset (`3,576` training images · `403` validation images · `961` validation instances across 5 active species):

| Class ID | Scientific Name | Habitat | Val Instances | YOLOv5 mAP@50 | Mask R-CNN Segm AP |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Talipia` | *Oreochromis niloticus* | Freshwater & brackish ponds | 304 | 80.2% | 50.62 |
| `seabass-AMWd` | *Dicentrarchus labrax* | Coastal marine cages | 154 | 69.3% | 67.87 |
| `seabream` | *Sparus aurata* | Mediterranean sea cages | 167 | 72.4% | 61.60 |
| `shrimp` | *Penaeus monodon* | Benthic coastal aquaculture | 23 | 96.9% | 72.00 |
| `tuna` | *Thunnus thynnus* | Offshore pelagic pens | 313 | 83.8% | 56.59 |

---

## Research Notebook Outputs (Google Colab)

| YOLOv5 Detection | Mask R-CNN Segmentation | Hybrid IoU Fusion |
| :---: | :---: | :---: |
| ![YOLOv5 Detection](images/yolo_detection.png) | ![Mask R-CNN Segmentation](images/mask_rcnn_segmentation.png) | ![Hybrid Result](images/hybrid_result.png) |

- **YOLOv5l** (`368 layers`, `46.16M params`, `57.7 ms/image`): Precision **68.8%**, Recall **77.7%**, mAP@50 **80.5%**, mAP@50-95 **61.5%**
- **Mask R-CNN (ResNet-50 FPN 3x)** (`3,300 iterations`, `88.3 ms/image`): Box AP **62.03**, Box AP50 **76.48**, Segm AP **61.74**, Segm AP50 **76.89**
- **Hybrid Fusion Lift**: **+12%** detection accuracy gain and up to **78%** segmentation IoU

---

## Architecture & Project Structure

```text
├── server.ts                       # Express 5 API (/api/health, /api/detect) + Vite SSR/static host
├── src/
│   ├── App.tsx                     # Inference Studio, IoU Fusion Matrix, and Model Benchmarks UI
│   ├── components/
│   │   ├── DetectionCanvas.tsx     # High-DPI interactive canvas for boxes, smooth masks & hit-testing
│   │   ├── TrainingChart.tsx       # YOLOv5 validation curve visualization
│   │   └── SpeciesComparisonChart.tsx
│   ├── lib/iouFusion.ts            # Greedy bipartite IoU matching & confidence fusion
│   ├── data/benchmarks.ts          # Roboflow & Colab training/evaluation metrics
│   └── types/detection.ts          # Detection & fusion TypeScript interfaces
├── notebooks/
│   ├── yolov5_final.ipynb          # YOLOv5 training & evaluation notebook
│   └── mask_rcnn.ipynb             # Detectron2 Mask R-CNN training & evaluation notebook
└── images/                         # App screenshots & Colab output figures
```

---

## Running Locally

### Prerequisites
- **Node.js 22+**
- A **`GEMINI_API_KEY`** environment variable configured for live vision inference (`/api/detect`)

### Setup & Development
```bash
npm install
cp .env.example .env
# Add your GEMINI_API_KEY to .env
npm run dev
```
The application runs on `http://localhost:3000`.

### Production Build
```bash
npm run build
NODE_ENV=production npm start
```

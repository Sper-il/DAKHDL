import {
  Classifications,
  FaceDetector,
  FaceLandmarker,
  FilesetResolver,
  NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web';
import {
  BoundingBox,
  EMOTION_KEYS,
  EmotionKey,
  EmotionProbabilities,
  FacialContours,
  FacialFeatureMetrics,
  Point2D,
} from '../types/emotion';
import { normalizeProbabilities, softmax, topEmotion } from '../utils/fusionMath';
import {
  FACE_INPUT_SIZE,
  FACE_MEAN,
  FACE_STD,
  MODEL_NUM_CLASSES,
  MODEL_TO_UI_INDEX,
} from '../config/runtimeModel';

const RUNS_FACE_SIZE = FACE_INPUT_SIZE;
const RUNS_FACE_PIXELS = RUNS_FACE_SIZE * RUNS_FACE_SIZE;
const RUNS_FACE_MEAN = FACE_MEAN;
const RUNS_FACE_STD = FACE_STD;

// Chỉ số giải phẫu chuẩn trên lưới 478 điểm MediaPipe FaceMesh
const IDX_LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
const IDX_RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];
const IDX_LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33];
const IDX_RIGHT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263];
const IDX_NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1, 98, 2, 327];
const IDX_OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61];
const IDX_INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78];

export interface RawDetectedFaceEmotion {
  bbox: BoundingBox;
  detectorScore: number;
  probabilities: EmotionProbabilities;
  className: EmotionKey;
  confidence: number;
  cnnClassName: EmotionKey;
  cnnConfidence: number;
  contours?: FacialContours;
  features?: FacialFeatureMetrics;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function dist2D(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function extractContours(lms: NormalizedLandmark[], w: number, h: number): FacialContours {
  const mapIdx = (arr: number[]): Point2D[] =>
    arr
      .filter((i) => i < lms.length)
      .map((i) => ({ x: lms[i].x * w, y: lms[i].y * h }));

  return {
    leftEyebrow: mapIdx(IDX_LEFT_EYEBROW),
    rightEyebrow: mapIdx(IDX_RIGHT_EYEBROW),
    leftEye: mapIdx(IDX_LEFT_EYE),
    rightEye: mapIdx(IDX_RIGHT_EYE),
    noseBridge: mapIdx(IDX_NOSE_BRIDGE),
    outerLips: mapIdx(IDX_OUTER_LIPS),
    innerLips: mapIdx(IDX_INNER_LIPS),
  };
}

function extractBlendshapeMap(blendshapes?: Classifications): Record<string, number> {
  const out: Record<string, number> = {};
  if (!blendshapes?.categories) return out;
  for (const c of blendshapes.categories) {
    out[c.categoryName] = c.score;
  }
  return out;
}

function computeFacialFeatureMetrics(
  lms: NormalizedLandmark[],
  w: number,
  h: number,
  blendshapes?: Classifications,
): FacialFeatureMetrics {
  const bs = extractBlendshapeMap(blendshapes);
  const pt = (idx: number): Point2D => ({ x: lms[idx].x * w, y: lms[idx].y * h });

  // Trục hai mắt để đo góc nghiêng đầu (Head Roll) & chuẩn hóa khoảng cách theo kích thước mặt
  const lEyeOuter = pt(33);
  const lEyeInner = pt(133);
  const rEyeInner = pt(362);
  const rEyeOuter = pt(263);

  const lEyeCenter = { x: (lEyeOuter.x + lEyeInner.x) / 2, y: (lEyeOuter.y + lEyeInner.y) / 2 };
  const rEyeCenter = { x: (rEyeOuter.x + rEyeInner.x) / 2, y: (rEyeOuter.y + rEyeInner.y) / 2 };
  const interOcular = Math.max(8, dist2D(lEyeCenter, rEyeCenter));
  const headRollDeg = (Math.atan2(rEyeCenter.y - lEyeCenter.y, rEyeCenter.x - lEyeCenter.x) * 180) / Math.PI;

  // Hình học mở mắt (Eye Aspect Ratio - EAR)
  const lEyeH = dist2D(pt(159), pt(145));
  const lEyeW = Math.max(4, dist2D(lEyeOuter, lEyeInner));
  const rEyeH = dist2D(pt(386), pt(374));
  const rEyeW = Math.max(4, dist2D(rEyeOuter, rEyeInner));
  const ear = (lEyeH / lEyeW + rEyeH / rEyeW) * 0.5; // thông thường ~0.24 - 0.30
  const eyeAperture = clamp01((ear - 0.12) / 0.24);

  // Hình học mở miệng (Mouth Aspect Ratio - MAR)
  const mouthOpenPx = dist2D(pt(13), pt(14));
  const mouthWidthPx = Math.max(6, dist2D(pt(61), pt(291)));
  const mar = mouthOpenPx / mouthWidthPx;

  // Kết hợp 52 FACS Blendshapes + Hình học 478 điểm
  const browDown = 0.5 * ((bs.browDownLeft ?? 0) + (bs.browDownRight ?? 0));
  const innerBrowDistRatio = dist2D(pt(107), pt(336)) / interOcular;
  const geomFurrow = clamp01((0.46 - innerBrowDistRatio) / 0.14);
  const browFurrow = clamp01(Math.max(browDown, 0.7 * browDown + 0.3 * geomFurrow));

  const browRaise = clamp01(
    Math.max(
      bs.browInnerUp ?? 0,
      0.5 * ((bs.browOuterUpLeft ?? 0) + (bs.browOuterUpRight ?? 0)),
    ),
  );

  const eyeSquint = clamp01(
    Math.max(
      0.5 * ((bs.eyeSquintLeft ?? 0) + (bs.eyeSquintRight ?? 0)),
      0.5 * ((bs.cheekSquintLeft ?? 0) + (bs.cheekSquintRight ?? 0)),
    ),
  );
  const eyeWide = clamp01(
    Math.max(
      0.5 * ((bs.eyeWideLeft ?? 0) + (bs.eyeWideRight ?? 0)),
      clamp01((ear - 0.31) / 0.12),
    ),
  );

  const smileL = bs.mouthSmileLeft ?? 0;
  const smileR = bs.mouthSmileRight ?? 0;
  const mouthSmile = clamp01(0.5 * (smileL + smileR));

  const frownAvg = 0.5 * ((bs.mouthFrownLeft ?? 0) + (bs.mouthFrownRight ?? 0));
  const sneerAvg = 0.5 * ((bs.noseSneerLeft ?? 0) + (bs.noseSneerRight ?? 0));
  const mouthFrown = clamp01(Math.max(frownAvg, sneerAvg * 0.85));

  const jawOpen = clamp01(Math.max(bs.jawOpen ?? 0, clamp01((mar - 0.08) / 0.48)));

  const dimpleDiff = Math.abs((bs.mouthDimpleLeft ?? 0) - (bs.mouthDimpleRight ?? 0));
  const smileDiff = Math.abs(smileL - smileR);
  const lipAsymmetry = clamp01(Math.max(smileDiff * 1.4, dimpleDiff * 1.4));

  // Mô tả tiếng Việt trực quan từng bộ phận
  let browStateVi = 'Thả lỏng tự nhiên';
  if (browFurrow >= 0.42) browStateVi = 'Nhíu mày / Chau mày rõ';
  else if (browRaise >= 0.42) browStateVi = 'Nhướn cao lông mày';
  else if (browFurrow >= 0.24) browStateVi = 'Hơi nhíu mày';
  else if (browRaise >= 0.24) browStateVi = 'Hơi nhướn mày';

  let eyeStateVi = 'Mở tự nhiên';
  if (eyeWide >= 0.38 || eyeAperture >= 0.78) eyeStateVi = 'Mở to tròn';
  else if (eyeSquint >= 0.42) eyeStateVi = 'Nheo mắt rõ';
  else if (eyeAperture <= 0.32) eyeStateVi = 'Mí mắt trĩu / Khép hờ';
  else if (eyeSquint >= 0.25) eyeStateVi = 'Hơi nheo mắt';

  let mouthStateVi = 'Khép tự nhiên';
  if (mouthSmile >= 0.45 && jawOpen >= 0.32) mouthStateVi = 'Cười rạng rỡ + Mở miệng';
  else if (mouthSmile >= 0.38) mouthStateVi = 'Khóe miệng cười';
  else if (lipAsymmetry >= 0.32) mouthStateVi = 'Nhếch lệch một bên mép';
  else if (jawOpen >= 0.42) mouthStateVi = 'Miệng há rộng';
  else if (mouthFrown >= 0.32) mouthStateVi = 'Trễ khóe môi / Nhăn mũi';
  else if (jawOpen >= 0.20) mouthStateVi = 'Hé môi nhẹ';

  return {
    hasMesh: true,
    headRollDeg: Math.round(headRollDeg * 10) / 10,
    browFurrow,
    browRaise,
    browStateVi,
    eyeSquint,
    eyeWide,
    eyeAperture,
    eyeStateVi,
    mouthSmile,
    mouthFrown,
    jawOpen,
    lipAsymmetry,
    mouthStateVi,
  };
}

/**
 * Tinh chỉnh nhẹ hậu nghiệm của `FaceCNN` bằng tín hiệu cơ mặt giải phẫu (FACS Action Units:
 * lông mày nhíu/nhướn, mắt nheo/mở to/lờ đờ, miệng cười/trễ/há/nhếch lệch) khi quét khuôn mặt thực tế.
 */
function fuseCnnWithFacialActionUnits(
  cnnProbs: EmotionProbabilities,
  feat: FacialFeatureMetrics,
  strength = 0.18,
): EmotionProbabilities {
  if (!feat.hasMesh || strength <= 0) return cnnProbs;

  const auBoost: Record<EmotionKey, number> = {
    angry: 0,
    disgust: 0,
    fear: 0,
    happy: 0,
    sad: 0,
    surprise: 0,
    neutral: 0,
    contempt: 0,
    boredom: 0,
    excited: 0,
  };

  // 1. Lông mày nhíu + mắt nheo -> Giận dữ / Ghê tởm
  if (feat.browFurrow > 0.30) {
    auBoost.angry += feat.browFurrow * 0.9;
    auBoost.disgust += feat.browFurrow * 0.55;
    auBoost.neutral -= 0.25;
  }
  // 2. Lông mày nhướn cao + mắt mở to + miệng há -> Ngạc nhiên / Sợ hãi / Hào hứng
  if (feat.browRaise > 0.28 || feat.eyeWide > 0.30) {
    const openFactor = 0.5 * (feat.browRaise + feat.eyeWide);
    if (feat.jawOpen > 0.30) {
      auBoost.surprise += openFactor * 1.0 + feat.jawOpen * 0.5;
    } else {
      auBoost.fear += openFactor * 0.75;
      auBoost.surprise += openFactor * 0.45;
    }
  }
  // 3. Cười + Mở miệng + Mắt nheo cười -> Hào hứng vs Vui vẻ
  if (feat.mouthSmile > 0.32) {
    if (feat.jawOpen > 0.28) {
      auBoost.excited += feat.mouthSmile * 0.95 + feat.jawOpen * 0.45;
      auBoost.happy += feat.mouthSmile * 0.65;
    } else {
      auBoost.happy += feat.mouthSmile * 0.95;
      auBoost.excited += feat.mouthSmile * 0.35;
    }
    auBoost.sad -= 0.35;
    auBoost.angry -= 0.35;
  }
  // 4. Nhếch lệch một bên mép -> Khinh bỉ (Contempt - AU12 Unilateral / AU14 Dimpler)
  if (feat.lipAsymmetry > 0.26 && feat.jawOpen < 0.25) {
    auBoost.contempt += feat.lipAsymmetry * 1.15;
  }
  // 5. Nheo mắt mạnh + nhăn mũi/môi trên -> Ghê tởm (Disgust)
  if (feat.eyeSquint > 0.36 && feat.mouthFrown > 0.24 && feat.mouthSmile < 0.2) {
    auBoost.disgust += 0.55 * (feat.eyeSquint + feat.mouthFrown);
  }
  // 6. Trễ khóe môi + nhướn đầu lông mày trong -> Buồn (Sad)
  if (feat.mouthFrown > 0.26 && feat.mouthSmile < 0.18) {
    auBoost.sad += feat.mouthFrown * 0.85;
  }
  // 7. Mí mắt trĩu thấp + cơ mặt ít biến động -> Chán nản (Boredom)
  if (
    feat.eyeAperture < 0.34 &&
    feat.mouthSmile < 0.15 &&
    feat.browRaise < 0.18 &&
    feat.jawOpen < 0.20
  ) {
    auBoost.boredom += 0.65;
  }

  const out: Partial<Record<EmotionKey, number>> = {};
  for (const k of EMOTION_KEYS) {
    out[k] = cnnProbs[k] * Math.exp(strength * auBoost[k]);
  }
  return normalizeProbabilities(out);
}

class FaceEmotionEngine {
  private landmarker: FaceLandmarker | null = null;
  private fallbackDetector: FaceDetector | null = null;
  private faceCnnSession: ort.InferenceSession | null = null;
  private initPromise: Promise<void> | null = null;

  private crop96Canvas: HTMLCanvasElement | null = null;
  private crop96Ctx: CanvasRenderingContext2D | null = null;
  private buf96 = new Float32Array(RUNS_FACE_PIXELS);

  private lastTimestampMs = 0;
  private mutex: Promise<unknown> = Promise.resolve();

  async init(): Promise<void> {
    if (this.landmarker && this.faceCnnSession) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      const vision = await FilesetResolver.forVisionTasks('/wasm/mediapipe');

      const landmarkerTask = (async () => {
        try {
          return await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/face_landmarker.task',
              delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numFaces: 3,
            minFaceDetectionConfidence: 0.45,
            minFacePresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
            outputFaceBlendshapes: true,
          });
        } catch {
          return await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/face_landmarker.task',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numFaces: 3,
            minFaceDetectionConfidence: 0.45,
            minFacePresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
            outputFaceBlendshapes: true,
          });
        }
      })();

      const detectorTask = (async () => {
        try {
          return await FaceDetector.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/models/blaze_face_short_range.tflite',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            minDetectionConfidence: 0.45,
          });
        } catch {
          return null;
        }
      })();

      const cnnTask = ort.InferenceSession
        .create('/models/face_cnn_runs.onnx', {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        })
        .catch((err) => {
          throw new Error(
            `Không đọc được file ONNX của FaceCNN (/models/face_cnn_runs.onnx). ` +
              `Hãy chạy: python web/scripts/export_runs_to_onnx.py  — ${err?.message ?? err}`,
          );
        });

      const [landmarker, detector, cnnSession] = await Promise.all([
        landmarkerTask,
        detectorTask,
        cnnTask,
      ]);

      this.landmarker = landmarker;
      this.fallbackDetector = detector;
      this.faceCnnSession = cnnSession;

      const c96 = document.createElement('canvas');
      c96.width = RUNS_FACE_SIZE;
      c96.height = RUNS_FACE_SIZE;
      this.crop96Canvas = c96;
      this.crop96Ctx = c96.getContext('2d', { willReadFrequently: true });
    })();

    try {
      await this.initPromise;
    } catch (err) {
      this.initPromise = null;
      throw err;
    }
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.mutex.then(fn, fn);
    this.mutex = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }

  private nextMonotonicTs(): number {
    const now = Math.round(performance.now());
    this.lastTimestampMs = Math.max(now, this.lastTimestampMs + 1);
    return this.lastTimestampMs;
  }

  /**
   * Căn chỉnh góc nghiêng đầu (Eye-Aligned De-skewing) và đưa vào mô hình `FaceCNN` duy nhất (`[1, 1, 96, 96]`).
   */
  private async runSingleFaceCnn(
    source: CanvasImageSource,
    sx: number,
    sy: number,
    sw: number,
    sh: number,
    rollDeg: number,
    equalizeLight: boolean,
  ): Promise<EmotionProbabilities> {
    if (!this.faceCnnSession || !this.crop96Ctx || !this.crop96Canvas) {
      return normalizeProbabilities({ neutral: 1 });
    }

    const ctx = this.crop96Ctx;
    ctx.save();
    ctx.clearRect(0, 0, RUNS_FACE_SIZE, RUNS_FACE_SIZE);

    if (Math.abs(rollDeg) > 1.5 && Math.abs(rollDeg) < 42) {
      const rad = (-rollDeg * Math.PI) / 180;
      const cx = sx + sw / 2;
      const cy = sy + sh / 2;
      const scale = RUNS_FACE_SIZE / Math.max(sw, sh);
      ctx.translate(RUNS_FACE_SIZE / 2, RUNS_FACE_SIZE / 2);
      ctx.rotate(rad);
      ctx.scale(scale, scale);
      ctx.drawImage(source, -cx, -cy);
    } else {
      ctx.drawImage(source, sx, sy, sw, sh, 0, 0, RUNS_FACE_SIZE, RUNS_FACE_SIZE);
    }
    ctx.restore();

    const rgba = ctx.getImageData(0, 0, RUNS_FACE_SIZE, RUNS_FACE_SIZE).data;
    const gray = new Float32Array(RUNS_FACE_PIXELS);
    let gMin = 255;
    let gMax = 0;

    for (let i = 0; i < RUNS_FACE_PIXELS; i++) {
      const p = i * 4;
      const lum = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
      gray[i] = lum;
      if (lum < gMin) gMin = lum;
      if (lum > gMax) gMax = lum;
    }

    const span = gMax - gMin;
    for (let i = 0; i < RUNS_FACE_PIXELS; i++) {
      let v = gray[i];
      if (equalizeLight && span > 25 && span < 170) {
        const stretched = ((v - gMin) / span) * 230 + 12;
        v = 0.65 * v + 0.35 * stretched;
      }
      this.buf96[i] = (v / 255.0 - RUNS_FACE_MEAN) / RUNS_FACE_STD;
    }

    const inTensor = new ort.Tensor('float32', this.buf96, [
      1,
      1,
      RUNS_FACE_SIZE,
      RUNS_FACE_SIZE,
    ]);
    const outMap = await this.faceCnnSession.run({
      [this.faceCnnSession.inputNames[0]]: inTensor,
    });
    const outTensor = outMap[this.faceCnnSession.outputNames[0]];
    const pRuns = softmax(outTensor.data as Float32Array);
    outTensor.dispose?.();

    // Model có thể có SỐ LỚP KHÁC 10 (checkpoint thực tế hiện là 7 lớp).
    // Ánh xạ index của model -> vị trí trong EMOTION_KEYS (10 lớp);
    // các lớp không có model sẽ giữ xác suất 0.
    const raw: Partial<Record<EmotionKey, number>> = {};
    for (const k of EMOTION_KEYS) raw[k] = 0;
    const nModel = Math.min(pRuns.length, MODEL_NUM_CLASSES, MODEL_TO_UI_INDEX.length);
    for (let i = 0; i < nModel; i++) {
      const uiIdx = MODEL_TO_UI_INDEX[i];
      if (uiIdx >= 0 && uiIdx < EMOTION_KEYS.length) {
        raw[EMOTION_KEYS[uiIdx]] = pRuns[i] ?? 0;
      }
    }
    return normalizeProbabilities(raw);
  }

  private landmarksToBbox(lms: NormalizedLandmark[], vw: number, vh: number): BoundingBox {
    let minX = vw;
    let minY = vh;
    let maxX = 0;
    let maxY = 0;
    for (const lm of lms) {
      const x = lm.x * vw;
      const y = lm.y * vh;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
    const w = Math.max(16, maxX - minX);
    const h = Math.max(16, maxY - minY);
    const padX = w * 0.05;
    const padY = h * 0.07;
    const bx = Math.max(0, minX - padX);
    const by = Math.max(0, minY - padY);
    return {
      x: bx,
      y: by,
      width: Math.min(vw - bx, w + 2 * padX),
      height: Math.min(vh - by, h + 2 * padY),
    };
  }

  /**
   * Quét luồng Video trực tiếp: 478 điểm đường nét (Mày, Mắt, Mũi, Miệng) + Căn chỉnh mặt + FaceCNN 10 lớp.
   */
  detectVideoFrame(
    video: HTMLVideoElement,
    maxFaces = 3,
  ): Promise<RawDetectedFaceEmotion[]> {
    return this.enqueue(async () => {
      if (!this.landmarker) return [];
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (vw === 0 || vh === 0) return [];

      const res = this.landmarker.detectForVideo(video, this.nextMonotonicTs());
      const faceLandmarksList = res.faceLandmarks ?? [];
      const blendshapesList = res.faceBlendshapes ?? [];

      if (faceLandmarksList.length > 0) {
        const items = faceLandmarksList
          .map((lms, idx) => ({
            lms,
            bs: blendshapesList[idx],
            bbox: this.landmarksToBbox(lms, vw, vh),
          }))
          .sort((a, b) => b.bbox.width * b.bbox.height - a.bbox.width * a.bbox.height)
          .slice(0, maxFaces);

        const out: RawDetectedFaceEmotion[] = [];
        for (const item of items) {
          const contours = extractContours(item.lms, vw, vh);
          const features = computeFacialFeatureMetrics(item.lms, vw, vh, item.bs);
          const cnnProbs = await this.runSingleFaceCnn(
            video,
            item.bbox.x,
            item.bbox.y,
            item.bbox.width,
            item.bbox.height,
            features.headRollDeg,
            true,
          );
          const cnnTop = topEmotion(cnnProbs);
          const finalProbs = fuseCnnWithFacialActionUnits(cnnProbs, features, 0.16);
          const finalTop = topEmotion(finalProbs);

          out.push({
            bbox: item.bbox,
            detectorScore: 0.98,
            probabilities: finalProbs,
            className: finalTop.className,
            confidence: finalTop.confidence,
            cnnClassName: cnnTop.className,
            cnnConfidence: cnnTop.confidence,
            contours,
            features,
          });
        }
        return out;
      }

      // Fallback nếu mặt quá xa hoặc che khuất nửa mặt
      if (this.fallbackDetector) {
        const dets = (
          this.fallbackDetector.detectForVideo(video, this.nextMonotonicTs()).detections ?? []
        )
          .filter((d) => d.boundingBox)
          .slice(0, maxFaces);
        const out: RawDetectedFaceEmotion[] = [];
        for (const det of dets) {
          const bb = det.boundingBox!;
          const sx = Math.max(0, bb.originX - bb.width * 0.06);
          const sy = Math.max(0, bb.originY - bb.height * 0.06);
          const sw = Math.min(vw - sx, bb.width * 1.12);
          const sh = Math.min(vh - sy, bb.height * 1.12);
          if (sw < 16 || sh < 16) continue;
          const cnnProbs = await this.runSingleFaceCnn(video, sx, sy, sw, sh, 0, true);
          const top = topEmotion(cnnProbs);
          out.push({
            bbox: {
              x: Math.max(0, bb.originX),
              y: Math.max(0, bb.originY),
              width: Math.min(vw - Math.max(0, bb.originX), bb.width),
              height: Math.min(vh - Math.max(0, bb.originY), bb.height),
            },
            detectorScore: det.categories?.[0]?.score ?? 0.9,
            probabilities: cnnProbs,
            className: top.className,
            confidence: top.confidence,
            cnnClassName: top.className,
            cnnConfidence: top.confidence,
          });
        }
        return out;
      }

      return [];
    });
  }

  /**
   * Phân tích ảnh tĩnh (từ tập `data/` hoặc ảnh tải lên): trích xuất cả lưới 478 điểm đường nét (nếu có) + FaceCNN.
   */
  analyzeStaticImage(
    img: HTMLImageElement,
    isDatasetCrop = false,
  ): Promise<RawDetectedFaceEmotion[]> {
    return this.enqueue(async () => {
      const iw = img.naturalWidth || img.width;
      const ih = img.naturalHeight || img.height;
      if (iw === 0 || ih === 0) return [];

      const tmpCanvas = document.createElement('canvas');
      tmpCanvas.width = iw;
      tmpCanvas.height = ih;
      const tCtx = tmpCanvas.getContext('2d');
      tCtx?.drawImage(img, 0, 0, iw, ih);

      const meshRes = this.landmarker
        ? this.landmarker.detectForVideo(tmpCanvas, this.nextMonotonicTs())
        : null;
      const lmsList = meshRes?.faceLandmarks ?? [];
      const bsList = meshRes?.faceBlendshapes ?? [];

      // Với ảnh mẫu cắt sát 48x48->192x192 từ tập `data/`, giữ đúng khung gốc cho FaceCNN nhưng vẫn vẽ đường nét 478 điểm nếu tìm thấy!
      if (isDatasetCrop) {
        const cnnProbs = await this.runSingleFaceCnn(img, 0, 0, iw, ih, 0, false);
        const cnnTop = topEmotion(cnnProbs);
        const contours = lmsList[0] ? extractContours(lmsList[0], iw, ih) : undefined;
        const features = lmsList[0]
          ? computeFacialFeatureMetrics(lmsList[0], iw, ih, bsList[0])
          : undefined;
        return [
          {
            bbox: {
              x: iw * 0.04,
              y: ih * 0.04,
              width: iw * 0.92,
              height: ih * 0.92,
            },
            detectorScore: 0.99,
            probabilities: cnnProbs,
            className: cnnTop.className,
            confidence: cnnTop.confidence,
            cnnClassName: cnnTop.className,
            cnnConfidence: cnnTop.confidence,
            contours,
            features,
          },
        ];
      }

      if (lmsList.length > 0) {
        const out: RawDetectedFaceEmotion[] = [];
        for (let i = 0; i < Math.min(4, lmsList.length); i++) {
          const lms = lmsList[i];
          const bbox = this.landmarksToBbox(lms, iw, ih);
          const contours = extractContours(lms, iw, ih);
          const features = computeFacialFeatureMetrics(lms, iw, ih, bsList[i]);
          const cnnProbs = await this.runSingleFaceCnn(
            img,
            bbox.x,
            bbox.y,
            bbox.width,
            bbox.height,
            features.headRollDeg,
            true,
          );
          const cnnTop = topEmotion(cnnProbs);
          const finalProbs = fuseCnnWithFacialActionUnits(cnnProbs, features, 0.16);
          const finalTop = topEmotion(finalProbs);
          out.push({
            bbox,
            detectorScore: 0.98,
            probabilities: finalProbs,
            className: finalTop.className,
            confidence: finalTop.confidence,
            cnnClassName: cnnTop.className,
            cnnConfidence: cnnTop.confidence,
            contours,
            features,
          });
        }
        return out;
      }

      const cnnProbs = await this.runSingleFaceCnn(img, 0, 0, iw, ih, 0, false);
      const cnnTop = topEmotion(cnnProbs);
      return [
        {
          bbox: {
            x: iw * 0.06,
            y: ih * 0.06,
            width: iw * 0.88,
            height: ih * 0.88,
          },
          detectorScore: 0.95,
          probabilities: cnnProbs,
          className: cnnTop.className,
          confidence: cnnTop.confidence,
          cnnClassName: cnnTop.className,
          cnnConfidence: cnnTop.confidence,
        },
      ];
    });
  }
}

export const faceEmotionEngine = new FaceEmotionEngine();

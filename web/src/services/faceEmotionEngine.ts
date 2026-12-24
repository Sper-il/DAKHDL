import {
  Classifications,
  FaceDetector,
  FaceLandmarker,
  FilesetResolver,
  NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web/wasm';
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
import { createFastOnnxSession } from '../utils/onnxLoader';
import {
  FACE_INPUT_SIZE,
  FACE_MEAN,
  FACE_STD,
  MODEL_NUM_CLASSES,
  MODEL_TO_UI_INDEX,
} from '../config/runtimeModel';

const FACE_PIXELS = FACE_INPUT_SIZE * FACE_INPUT_SIZE;
const INV_255 = 1.0 / 255.0;
const INV_FACE_STD = 1.0 / FACE_STD;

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
 * Tinh chỉnh hậu nghiệm của `FaceCNN` bằng tín hiệu cơ mặt giải phẫu (52 FACS Blendshapes)
 * khi quét khuôn mặt thực tế — hỗ trợ nhận rõ các biểu cảm khó trên webcam (Giận dữ, Buồn, Sợ hãi)
 * và không ép các biểu cảm nhẹ về Trung tính.
 */
function fuseCnnWithFacialActionUnits(
  cnnProbs: EmotionProbabilities,
  feat: FacialFeatureMetrics,
  blendshapes?: Classifications,
  strength = 0.26,
): EmotionProbabilities {
  if (!feat.hasMesh || strength <= 0) return cnnProbs;

  const bs = extractBlendshapeMap(blendshapes);
  const browInnerUp = bs.browInnerUp ?? 0;
  const mouthStretch = 0.5 * ((bs.mouthStretchLeft ?? 0) + (bs.mouthStretchRight ?? 0));
  const mouthPress = 0.5 * ((bs.mouthPressLeft ?? 0) + (bs.mouthPressRight ?? 0));
  const noseSneerL = bs.noseSneerLeft ?? 0;
  const noseSneerR = bs.noseSneerRight ?? 0;
  const noseSneer = Math.max(0.5 * (noseSneerL + noseSneerR), 0.78 * Math.max(noseSneerL, noseSneerR));
  const mouthUpperUpL = bs.mouthUpperUpLeft ?? 0;
  const mouthUpperUpR = bs.mouthUpperUpRight ?? 0;
  const mouthUpperUp = Math.max(
    0.5 * (mouthUpperUpL + mouthUpperUpR),
    0.78 * Math.max(mouthUpperUpL, mouthUpperUpR),
  );
  const eyeSquintDiff = Math.abs((bs.eyeSquintLeft ?? 0) - (bs.eyeSquintRight ?? 0));
  const mouthShrugUpper = bs.mouthShrugUpper ?? 0;
  const mouthShrugLower = bs.mouthShrugLower ?? 0;

  const auBoost: Record<EmotionKey, number> = {
    angry: 0,
    disgust: 0,
    fear: 0,
    happy: 0,
    sad: 0,
    surprise: 0,
    neutral: 0,
  };

  // 1b. Ghê tởm (Disgust): nhăn mũi (AU9) + nhếch môi trên (AU10, kể cả lệch 1 bên) + đẩy môi / nheo lệch 1 mắt
  const disgustSignal =
    noseSneer * 1.45 +
    mouthUpperUp * 1.1 +
    mouthShrugUpper * 0.55 +
    feat.mouthFrown * 0.45 +
    (feat.lipAsymmetry > 0.14 ? feat.lipAsymmetry * 0.55 : 0) +
    (eyeSquintDiff > 0.14 && feat.mouthSmile < 0.25 ? eyeSquintDiff * 0.45 : 0) +
    (noseSneer > 0.1 ? mouthShrugLower * 0.4 : 0);
  const isClearDisgust =
    disgustSignal > 0.2 && feat.mouthSmile < 0.32 && feat.jawOpen < 0.48;

  // 1. Giận dữ (Angry): chau mày (AU4) + mím môi (AU24) + nheo mắt (AU7)
  // Không cộng boost Giận dữ nếu mặt đang có tín hiệu Ghê tởm rõ (AU9 + AU10)
  const angrySignal =
    feat.browFurrow * 1.2 +
    (feat.browFurrow > 0.16 ? noseSneer * 0.25 : 0) +
    mouthPress * 0.6 +
    (feat.browFurrow > 0.14 ? feat.eyeSquint * 0.45 : 0);
  if (angrySignal > 0.22 && feat.mouthSmile < 0.22 && !isClearDisgust) {
    auBoost.angry += Math.min(1.8, angrySignal * 1.15);
    auBoost.happy -= 0.45;
    auBoost.neutral -= 0.4;
  }

  if (isClearDisgust) {
    auBoost.disgust += Math.min(4.5, disgustSignal * 3.0);
    auBoost.happy -= 0.5;
    auBoost.neutral -= 0.7;
    auBoost.angry -= 1.5;
  }

  // 2. Buồn (Sad): trễ khóe môi (AU15) + nhướn đầu lông mày trong (AU1) + cằm đẩy lên (AU17)
  const sadSignal =
    feat.mouthFrown * 1.1 +
    (browInnerUp > 0.15 && feat.eyeWide < 0.28 ? browInnerUp * 0.9 : 0) +
    mouthShrugLower * 0.5;
  if (sadSignal > 0.18 && feat.mouthSmile < 0.18) {
    auBoost.sad += Math.min(1.6, sadSignal * 1.15);
    auBoost.happy -= 0.45;
    auBoost.neutral -= 0.35;
  }

  // 3. Sợ hãi (Fear) vs Ngạc nhiên (Surprise):
  // - Sợ hãi: mắt mở to (AU5) + đầu mày nhướn (AU1) + kéo căng khóe miệng ngang (AU20)
  // - Ngạc nhiên: nhướn mày + mắt mở to + miệng há dọc rộng (AU26/27)
  const fearSignal =
    feat.eyeWide * 0.95 +
    browInnerUp * 0.75 +
    mouthStretch * 1.15 +
    (feat.jawOpen > 0.12 && feat.jawOpen < 0.42 ? feat.jawOpen * 0.4 : 0);
  if (
    (feat.eyeWide > 0.18 || mouthStretch > 0.18 || browInnerUp > 0.22) &&
    feat.mouthSmile < 0.25
  ) {
    if (feat.jawOpen > 0.34 && mouthStretch < 0.24) {
      auBoost.surprise += Math.min(1.6, (feat.browRaise + feat.eyeWide) * 0.65 + feat.jawOpen * 0.75);
      auBoost.neutral -= 0.35;
    } else if (fearSignal > 0.28) {
      auBoost.fear += Math.min(1.6, fearSignal * 1.05);
      auBoost.neutral -= 0.35;
    }
  }

  // 4. Vui vẻ (Happy): kéo khóe miệng cười rõ (AU12)
  if (feat.mouthSmile > 0.28) {
    auBoost.happy += Math.min(1.6, feat.mouthSmile * 1.25 + (feat.jawOpen > 0.25 ? feat.jawOpen * 0.25 : 0));
    auBoost.sad -= 0.5;
    auBoost.angry -= 0.45;
    auBoost.neutral -= 0.35;
  }

  const out: Partial<Record<EmotionKey, number>> = {};
  for (const k of EMOTION_KEYS) {
    out[k] = cnnProbs[k] * Math.exp(strength * auBoost[k]);
  }
  if (isClearDisgust) {
    out.disgust = Math.max(
      out.disgust ?? 0,
      (out.angry ?? 0) * 1.15,
      (out.neutral ?? 0) * 1.15,
      Math.min(0.85, disgustSignal * 1.25),
    );
  }
  return normalizeProbabilities(out);
}

class FaceEmotionEngine {
  private landmarker: FaceLandmarker | null = null;
  private visionFileset: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null = null;
  private fallbackDetector: FaceDetector | null = null;
  private fallbackDetectorPromise: Promise<FaceDetector | null> | null = null;
  private faceCnnSession: ort.InferenceSession | null = null;
  private initPromise: Promise<void> | null = null;

  private crop96Canvas: HTMLCanvasElement | null = null;
  private crop96Ctx: CanvasRenderingContext2D | null = null;
  private staticCanvas: HTMLCanvasElement | null = null;
  private staticCtx: CanvasRenderingContext2D | null = null;
  private buf96 = new Float32Array(FACE_PIXELS);

  private lastTimestampMs = 0;
  private mutex: Promise<unknown> = Promise.resolve();

  /**
   * Nạp lười bộ phát hiện dự phòng BlazeFace — chỉ tải khi FaceLandmarker không thấy mặt,
   * giúp không làm chậm thời gian khởi tạo CNN lúc mở trang.
   */
  private async ensureFallbackDetector(): Promise<FaceDetector | null> {
    if (this.fallbackDetector) return this.fallbackDetector;
    if (this.fallbackDetectorPromise) return this.fallbackDetectorPromise;
    if (!this.visionFileset) return null;

    this.fallbackDetectorPromise = FaceDetector.createFromOptions(this.visionFileset, {
      baseOptions: {
        modelAssetPath: '/models/blaze_face_short_range.tflite',
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      minDetectionConfidence: 0.45,
    })
      .then((det) => {
        this.fallbackDetector = det;
        return det;
      })
      .catch(() => null);

    return this.fallbackDetectorPromise;
  }

  async init(): Promise<void> {
    if (this.landmarker && this.faceCnnSession) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      // Khởi tạo song song FaceCNN (Cache API + graphOptimizationLevel='basic' + local WASM)
      // và MediaPipe FaceLandmarker (bỏ qua BlazeFace fallback lúc khởi động để giảm thời gian nạp)
      const cnnTask = createFastOnnxSession('/models/face_cnn_runs.onnx')
        .then((res) => res.session)
        .catch((err) => {
          throw new Error(
            `Không đọc được file ONNX của FaceCNN (/models/face_cnn_runs.onnx). ` +
              `Hãy chạy: python scripts/export_runs_to_onnx.py  — ${err?.message ?? err}`,
          );
        });

      const landmarkerTask = (async () => {
        const vision = await FilesetResolver.forVisionTasks('/wasm/mediapipe');
        this.visionFileset = vision;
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

      const [landmarker, cnnSession] = await Promise.all([
        landmarkerTask,
        cnnTask,
      ]);

      this.landmarker = landmarker;
      this.faceCnnSession = cnnSession;

      const c96 = document.createElement('canvas');
      c96.width = FACE_INPUT_SIZE;
      c96.height = FACE_INPUT_SIZE;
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
   * Căn chỉnh góc nghiêng đầu (Eye-Aligned De-skewing) và đưa vào mô hình `FaceCNN` (`[1, 1, 96, 96]`).
   * Tái sử dụng trực tiếp `buf96` không cấp phát rác; bật cân bằng sáng nhẹ (`equalizeLight`) cho webcam thiếu sáng.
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
    ctx.clearRect(0, 0, FACE_INPUT_SIZE, FACE_INPUT_SIZE);

    if (Math.abs(rollDeg) > 1.5 && Math.abs(rollDeg) < 42) {
      const rad = (-rollDeg * Math.PI) / 180;
      const cx = sx + sw / 2;
      const cy = sy + sh / 2;
      const scale = FACE_INPUT_SIZE / Math.max(sw, sh);
      ctx.translate(FACE_INPUT_SIZE / 2, FACE_INPUT_SIZE / 2);
      ctx.rotate(rad);
      ctx.scale(scale, scale);
      ctx.drawImage(source, -cx, -cy);
    } else {
      ctx.drawImage(source, sx, sy, sw, sh, 0, 0, FACE_INPUT_SIZE, FACE_INPUT_SIZE);
    }
    ctx.restore();

    const rgba = ctx.getImageData(0, 0, FACE_INPUT_SIZE, FACE_INPUT_SIZE).data;
    const buf = this.buf96;

    if (equalizeLight) {
      let gMin = 255;
      let gMax = 0;
      for (let i = 0, p = 0; i < FACE_PIXELS; i++, p += 4) {
        const lum = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
        buf[i] = lum;
        if (lum < gMin) gMin = lum;
        if (lum > gMax) gMax = lum;
      }
      const span = gMax - gMin;
      if (span > 25 && span < 175) {
        const invSpan = 230 / span;
        for (let i = 0; i < FACE_PIXELS; i++) {
          const v = 0.65 * buf[i] + 0.35 * ((buf[i] - gMin) * invSpan + 12);
          buf[i] = (v * INV_255 - FACE_MEAN) * INV_FACE_STD;
        }
      } else {
        for (let i = 0; i < FACE_PIXELS; i++) {
          buf[i] = (buf[i] * INV_255 - FACE_MEAN) * INV_FACE_STD;
        }
      }
    } else {
      for (let i = 0, p = 0; i < FACE_PIXELS; i++, p += 4) {
        const lum = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
        buf[i] = (lum * INV_255 - FACE_MEAN) * INV_FACE_STD;
      }
    }

    const inTensor = new ort.Tensor('float32', buf, [
      1,
      1,
      FACE_INPUT_SIZE,
      FACE_INPUT_SIZE,
    ]);
    const outMap = await this.faceCnnSession.run({
      [this.faceCnnSession.inputNames[0]]: inTensor,
    });
    const outTensor = outMap[this.faceCnnSession.outputNames[0]];
    const pRuns = softmax(outTensor.data as Float32Array);
    outTensor.dispose?.();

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

  /**
   * Khung cắt sát khuôn mặt khớp phân bố FER2013/face_10k (giữ rõ mày, mắt, miệng ở trung tâm).
   */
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
   * Quét luồng Video trực tiếp: 478 điểm đường nét (Mày, Mắt, Mũi, Miệng) + Căn chỉnh mặt + FaceCNN.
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
          const finalProbs = fuseCnnWithFacialActionUnits(cnnProbs, features, item.bs, 0.26);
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

      // Fallback nếu mặt quá xa hoặc che khuất nửa mặt (nạp lười để không làm chậm lúc mở trang)
      const fallback = await this.ensureFallbackDetector();
      if (fallback) {
        const dets = (
          fallback.detectForVideo(video, this.nextMonotonicTs()).detections ?? []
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
    img: HTMLImageElement | HTMLCanvasElement,
    isDatasetCrop = false,
  ): Promise<RawDetectedFaceEmotion[]> {
    return this.enqueue(async () => {
      const iw = 'naturalWidth' in img ? img.naturalWidth || img.width : img.width;
      const ih = 'naturalHeight' in img ? img.naturalHeight || img.height : img.height;
      if (iw === 0 || ih === 0) return [];

      if (!this.staticCanvas) {
        this.staticCanvas = document.createElement('canvas');
        this.staticCtx = this.staticCanvas.getContext('2d');
      }
      const tmpCanvas = this.staticCanvas;
      if (tmpCanvas.width !== iw || tmpCanvas.height !== ih) {
        tmpCanvas.width = iw;
        tmpCanvas.height = ih;
      }
      this.staticCtx?.drawImage(img, 0, 0, iw, ih);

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
          const finalProbs = fuseCnnWithFacialActionUnits(cnnProbs, features, bsList[i], 0.26);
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

import {
  BoundingBox,
  EMOTION_KEYS,
  EmotionKey,
  EmotionProbabilities,
  FusionMethod,
} from '../types/emotion';

export function uniformProbabilities(): EmotionProbabilities {
  const v = 1 / EMOTION_KEYS.length;
  const out = {} as EmotionProbabilities;
  for (const k of EMOTION_KEYS) {
    out[k] = v;
  }
  return out;
}

export function normalizeProbabilities(
  input: Partial<Record<EmotionKey, number>>,
): EmotionProbabilities {
  const out = {} as EmotionProbabilities;
  let total = 0;
  for (const k of EMOTION_KEYS) {
    const val = Math.max(0, Number.isFinite(input[k]) ? (input[k] as number) : 0);
    out[k] = val;
    total += val;
  }
  if (total <= 1e-9) {
    return uniformProbabilities();
  }
  for (const k of EMOTION_KEYS) {
    out[k] /= total;
  }
  return out;
}

export function softmax(logits: Float32Array | number[]): number[] {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  const exps = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxLogit);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < exps.length; i++) {
    exps[i] /= sum || 1;
  }
  return exps;
}

export function topEmotion(probs: EmotionProbabilities): {
  className: EmotionKey;
  confidence: number;
} {
  let bestKey: EmotionKey = 'neutral';
  let bestScore = -1;
  for (const k of EMOTION_KEYS) {
    if (probs[k] > bestScore) {
      bestScore = probs[k];
      bestKey = k;
    }
  }
  return { className: bestKey, confidence: Math.max(0, bestScore) };
}

/**
 * Exponential Moving Average (EMA) cho xác suất cảm xúc (Mục 3).
 */
export function emaProbabilities(
  prev: EmotionProbabilities | null,
  next: EmotionProbabilities,
  alpha: number,
): EmotionProbabilities {
  if (!prev) return next;
  const out = {} as EmotionProbabilities;
  for (const k of EMOTION_KEYS) {
    out[k] = alpha * next[k] + (1 - alpha) * prev[k];
  }
  return normalizeProbabilities(out);
}

/**
 * Exponential Moving Average (EMA) cho Bounding Box (giữ khung ổn định trên màn hình 60 FPS).
 */
export function emaBoundingBox(
  prev: BoundingBox | null,
  next: BoundingBox,
  alpha = 0.45,
): BoundingBox {
  if (!prev) return next;
  return {
    x: alpha * next.x + (1 - alpha) * prev.x,
    y: alpha * next.y + (1 - alpha) * prev.y,
    width: alpha * next.width + (1 - alpha) * prev.width,
    height: alpha * next.height + (1 - alpha) * prev.height,
  };
}

/**
 * Tính IoU giữa 2 Bounding Box để theo dõi đa khuôn mặt mượt mà giữa các frame.
 */
export function computeBoxIoU(a: BoundingBox, b: BoundingBox): number {
  const xA = Math.max(a.x, b.x);
  const yA = Math.max(a.y, b.y);
  const xB = Math.min(a.x + a.width, b.x + b.width);
  const yB = Math.min(a.y + a.height, b.y + b.height);

  const interW = Math.max(0, xB - xA);
  const interH = Math.max(0, yB - yA);
  const interArea = interW * interH;
  if (interArea <= 0) return 0;

  const unionArea = a.width * a.height + b.width * b.height - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

/**
 * Dynamic Late Fusion hỗ trợ cả Geometric (Product of Experts - độ chính xác cao nhất)
 * và Arithmetic (Weighted Linear Average), tự động chuyển chế độ khi 1 nguồn nghỉ.
 */
export function fuseMultimodalEmotions(params: {
  faceProbs: EmotionProbabilities | null;
  voiceProbs: EmotionProbabilities | null;
  faceActive: boolean;
  voiceActive: boolean;
  wFace: number;
  method: FusionMethod;
}): {
  probabilities: EmotionProbabilities;
  className: EmotionKey;
  confidence: number;
  mode: 'fusion' | 'face' | 'voice' | 'idle';
} {
  const { faceProbs, voiceProbs, faceActive, voiceActive, wFace, method } = params;

  if (faceActive && faceProbs && voiceActive && voiceProbs) {
    const wVoice = 1 - wFace;
    const raw: Partial<Record<EmotionKey, number>> = {};

    if (method === 'geometric') {
      // Log-space Product of Experts: log p = w * log(p_face) + (1 - w) * log(p_voice)
      const logProbs: Record<EmotionKey, number> = {} as Record<EmotionKey, number>;
      let maxLog = -Infinity;
      for (const k of EMOTION_KEYS) {
        const lf = Math.log(Math.max(1e-6, faceProbs[k]));
        const lv = Math.log(Math.max(1e-6, voiceProbs[k]));
        const lp = wFace * lf + wVoice * lv;
        logProbs[k] = lp;
        if (lp > maxLog) maxLog = lp;
      }
      for (const k of EMOTION_KEYS) {
        raw[k] = Math.exp(logProbs[k] - maxLog);
      }
    } else {
      for (const k of EMOTION_KEYS) {
        raw[k] = wFace * faceProbs[k] + wVoice * voiceProbs[k];
      }
    }

    const probabilities = normalizeProbabilities(raw);
    return {
      probabilities,
      ...topEmotion(probabilities),
      mode: 'fusion',
    };
  }

  if (faceActive && faceProbs) {
    return {
      probabilities: faceProbs,
      ...topEmotion(faceProbs),
      mode: 'face',
    };
  }

  if (voiceActive && voiceProbs) {
    return {
      probabilities: voiceProbs,
      ...topEmotion(voiceProbs),
      mode: 'voice',
    };
  }

  const idle = uniformProbabilities();
  return {
    probabilities: idle,
    className: 'neutral',
    confidence: 0,
    mode: 'idle',
  };
}

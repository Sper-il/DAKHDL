/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web';
import {
  EMOTION_KEYS,
  EmotionKey,
  EmotionProbabilities,
  VoicePitchMetrics,
  VoiceSegmentPrediction,
} from '../types/emotion';
import { normalizeProbabilities, softmax, topEmotion } from '../utils/fusionMath';
import { computeMel128ForAudioCnn } from '../utils/melSpectrogram128';
import {
  analyzeVoicePitchAndTone,
  refineVoiceProbabilitiesWithPitch,
} from '../utils/pitchProsody';
import { MODEL_NUM_CLASSES, MODEL_TO_UI_INDEX } from '../config/runtimeModel';

ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

let audioCnnSession: ort.InferenceSession | null = null;
let sessionPromise: Promise<ort.InferenceSession> | null = null;

async function ensureAudioCnn(): Promise<ort.InferenceSession> {
  if (audioCnnSession) return audioCnnSession;
  if (sessionPromise) return sessionPromise;

    sessionPromise = (async () => {
    const sess = await ort.InferenceSession
      .create('/models/audio_cnn_runs.onnx', {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      })
      .catch((err) => {
        throw new Error(
          `Không đọc được file ONNX của AudioCNN (/models/audio_cnn_runs.onnx). ` +
            `Hãy chạy: python web/scripts/export_runs_to_onnx.py  — ${err?.message ?? err}`,
        );
      });
    audioCnnSession = sess;
    self.postMessage({
      type: 'MODEL_READY',
      modelId: 'AudioCNN 10 Lớp (runs/ + data/ • Quét Tần Số Trầm–Cao)',
    });
    return sess;
  })();

  try {
    return await sessionPromise;
  } catch (err) {
    sessionPromise = null;
    throw err;
  }
}

function logitsToProbabilities(logits: Float32Array): EmotionProbabilities {
  const p = softmax(logits);
  // Model có thể khác 10 lớp (checkpoint thực tế là 7 lớp) -> ánh xạ sang UI 10 lớp.
  const raw: Partial<Record<EmotionKey, number>> = {};
  for (const k of EMOTION_KEYS) raw[k] = 0;
  const n = Math.min(p.length, MODEL_NUM_CLASSES, MODEL_TO_UI_INDEX.length);
  for (let i = 0; i < n; i++) {
    const uiIdx = MODEL_TO_UI_INDEX[i];
    if (uiIdx >= 0 && uiIdx < EMOTION_KEYS.length) {
      raw[EMOTION_KEYS[uiIdx]] = p[i] ?? 0;
    }
  }
  return normalizeProbabilities(raw);
}

function rmsOfSlice(arr: Float32Array): number {
  if (arr.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  return Math.sqrt(s / arr.length);
}

export type WorkerRequest =
  | { type: 'INIT_MODEL' }
  | { type: 'CLASSIFY_LIVE_CHUNK'; requestId: number; samples16k: Float32Array }
  | {
      type: 'ANALYZE_UPLOADED_FILE';
      requestId: number;
      samples16k: Float32Array;
      durationSec: number;
      isDatasetSample?: boolean;
    };

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;

  try {
    if (msg.type === 'INIT_MODEL') {
      await ensureAudioCnn();
      return;
    }

    if (msg.type === 'CLASSIFY_LIVE_CHUNK') {
      const sess = await ensureAudioCnn();
      const t0 = performance.now();
      const { normalizedTensor, melDbPreview } = computeMel128ForAudioCnn(
        msg.samples16k,
      );
      const pitch = analyzeVoicePitchAndTone(msg.samples16k, melDbPreview);

      const inputTensor = new ort.Tensor(
        'float32',
        normalizedTensor,
        [1, 1, 128, 128],
      );
      const outMap = await sess.run({ [sess.inputNames[0]]: inputTensor });
      const outTensor = outMap[sess.outputNames[0]];
      const cnnProbs = logitsToProbabilities(outTensor.data as Float32Array);
      outTensor.dispose?.();

      const cnnTop = topEmotion(cnnProbs);
      const probabilities = refineVoiceProbabilitiesWithPitch(cnnProbs, pitch, 0.14);
      const latencyMs = Math.max(1, Math.round(performance.now() - t0));

      self.postMessage(
        {
          type: 'LIVE_CHUNK_RESULT',
          requestId: msg.requestId,
          probabilities,
          cnnClassName: cnnTop.className,
          cnnConfidence: cnnTop.confidence,
          pitch,
          melPreview: melDbPreview,
          latencyMs,
        },
        [melDbPreview.buffer as ArrayBuffer],
      );
      return;
    }

    if (msg.type === 'ANALYZE_UPLOADED_FILE') {
      const sess = await ensureAudioCnn();
      const t0 = performance.now();
      const sr = 16000;
      const totalSamples = msg.samples16k.length;
      const winSamples = 64000;
      const hopSamples = 32000;

      const windows: Array<{ start: number; end: number }> = [];
      if (totalSamples <= winSamples + 4000) {
        windows.push({ start: 0, end: totalSamples });
      } else {
        for (let s = 0; s < totalSamples; s += hopSamples) {
          const e = Math.min(totalSamples, s + winSamples);
          windows.push({ start: s, end: e });
          if (e >= totalSamples) break;
        }
      }

      const segments: VoiceSegmentPrediction[] = [];
      const sumProbs = {} as Record<EmotionKey, number>;
      const sumCnnProbs = {} as Record<EmotionKey, number>;
      for (const k of EMOTION_KEYS) {
        sumProbs[k] = 0;
        sumCnnProbs[k] = 0;
      }
      let weightSum = 0;
      let latestMelPreview: Uint8Array = new Uint8Array(64 * 64);
      let primaryPitch: VoicePitchMetrics | null = null;

      for (let i = 0; i < windows.length; i++) {
        const { start, end } = windows[i];
        const slice = msg.samples16k.subarray(start, end);
        const rms = rmsOfSlice(slice);

        let segProbs: EmotionProbabilities;
        let segCnnProbs: EmotionProbabilities;
        let segPitch: VoicePitchMetrics | undefined;

        if (rms < 0.002 && windows.length > 1) {
          segProbs = normalizeProbabilities({ neutral: 1 });
          segCnnProbs = segProbs;
        } else {
          const { normalizedTensor, melDbPreview } =
            computeMel128ForAudioCnn(slice);
          segPitch = analyzeVoicePitchAndTone(slice, melDbPreview);
          if (i === 0 || (!primaryPitch?.voiced && segPitch.voiced)) {
            primaryPitch = segPitch;
          }
          if (i === 0) {
            latestMelPreview = melDbPreview;
          }

          const inTensor = new ort.Tensor(
            'float32',
            normalizedTensor,
            [1, 1, 128, 128],
          );
          const outMap = await sess.run({ [sess.inputNames[0]]: inTensor });
          const outTensor = outMap[sess.outputNames[0]];
          segCnnProbs = logitsToProbabilities(outTensor.data as Float32Array);
          outTensor.dispose?.();

          segProbs = msg.isDatasetSample
            ? segCnnProbs
            : refineVoiceProbabilitiesWithPitch(segCnnProbs, segPitch, 0.12);

          const w = Math.max(0.25, (end - start) / sr);
          weightSum += w;
          for (const k of EMOTION_KEYS) {
            sumProbs[k] += segProbs[k] * w;
            sumCnnProbs[k] += segCnnProbs[k] * w;
          }
        }

        const segTop = topEmotion(segProbs);
        const segCnnTop = topEmotion(segCnnProbs);
        segments.push({
          startSec: start / sr,
          endSec: Math.max(end / sr, msg.durationSec / windows.length),
          probabilities: segProbs,
          className: segTop.className,
          confidence: segTop.confidence,
          cnnClassName: segCnnTop.className,
          cnnConfidence: segCnnTop.confidence,
          pitch: segPitch,
        });

        self.postMessage({
          type: 'FILE_ANALYZE_PROGRESS',
          requestId: msg.requestId,
          completed: i + 1,
          total: windows.length,
        });
      }

      const overallProbabilities =
        weightSum > 0
          ? normalizeProbabilities(sumProbs)
          : segments[0]?.probabilities ?? normalizeProbabilities({ neutral: 1 });
      const overallCnnProbs =
        weightSum > 0
          ? normalizeProbabilities(sumCnnProbs)
          : segments[0]?.probabilities ?? normalizeProbabilities({ neutral: 1 });
      const overallCnnTop = topEmotion(overallCnnProbs);

      const latencyMs = Math.max(1, Math.round(performance.now() - t0));

      self.postMessage(
        {
          type: 'FILE_ANALYZE_RESULT',
          requestId: msg.requestId,
          overallProbabilities,
          cnnClassName: overallCnnTop.className,
          cnnConfidence: overallCnnTop.confidence,
          pitch: primaryPitch,
          segments,
          melPreview: latestMelPreview,
          latencyMs,
        },
        [latestMelPreview.buffer as ArrayBuffer],
      );
    }
  } catch (err) {
    self.postMessage({
      type: 'WORKER_ERROR',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};

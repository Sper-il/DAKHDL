/**
 * Bộ phân tích Tần số Giọng nói (Fundamental Pitch F0), Nốt nhạc (Nốt Trầm / Trung / Cao),
 * Quãng biến thiên cao độ (Semitones), Đường cong ngữ điệu (Intonation Contour) & Tỷ trọng dải tần
 * trên luồng âm thanh 16 kHz.
 */
import {
  EMOTION_KEYS,
  EmotionKey,
  EmotionProbabilities,
  IntonationTrend,
  PitchRegister,
  VoicePitchMetrics,
} from '../types/emotion';
import { normalizeProbabilities } from './fusionMath';

const SAMPLE_RATE = 16000;
const FRAME_LEN = 1024; // 64ms
const HOP_LEN = 512;    // 32ms
const MIN_F0_HZ = 65;   // C2 (Nốt trầm sâu)
const MAX_F0_HZ = 560;  // C#5 (Nốt cao vút)
const MIN_LAG = Math.floor(SAMPLE_RATE / MAX_F0_HZ); // 28
const MAX_LAG = Math.ceil(SAMPLE_RATE / MIN_F0_HZ);  // 246

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

export function hzToNoteLabel(hz: number): string {
  if (!Number.isFinite(hz) || hz <= 0) return '—';
  const midi = Math.round(69 + 12 * Math.log2(hz / 440));
  const noteIdx = ((midi % 12) + 12) % 12;
  const octave = Math.floor(midi / 12) - 1;
  return `${NOTE_NAMES[noteIdx]}${octave} (${Math.round(hz)} Hz)`;
}

export function classifyPitchRegister(f0Hz: number): {
  register: PitchRegister;
  registerVi: string;
} {
  if (!Number.isFinite(f0Hz) || f0Hz <= 0) {
    return { register: 'unvoiced', registerVi: 'Chưa phát hiện cao độ' };
  }
  if (f0Hz < 165) {
    return { register: 'low', registerVi: 'Nốt Trầm (Low Tone)' };
  }
  if (f0Hz <= 255) {
    return { register: 'mid', registerVi: 'Nốt Trung (Mid Tone)' };
  }
  return { register: 'high', registerVi: 'Nốt Cao (High Tone)' };
}

/**
 * Thuật toán McLeod Pitch Method (NSDF) kết hợp nội suy Parabol cho độ chính xác dưới 1 Hz.
 */
function detectFramePitchHz(frame: Float32Array): { f0: number; clarity: number; rms: number } {
  let energy = 0;
  let mean = 0;
  for (let i = 0; i < frame.length; i++) {
    mean += frame[i];
  }
  mean /= frame.length;

  const centered = new Float32Array(frame.length);
  for (let i = 0; i < frame.length; i++) {
    const v = frame[i] - mean;
    centered[i] = v;
    energy += v * v;
  }
  const rms = Math.sqrt(energy / frame.length);
  if (rms < 0.0055) {
    return { f0: 0, clarity: 0, rms };
  }

  const nsdf = new Float32Array(MAX_LAG + 2);
  const n = centered.length;

  for (let tau = MIN_LAG - 1; tau <= MAX_LAG + 1; tau++) {
    let acf = 0;
    let m = 0;
    const limit = n - tau;
    for (let i = 0; i < limit; i++) {
      const a = centered[i];
      const b = centered[i + tau];
      acf += a * b;
      m += a * a + b * b;
    }
    nsdf[tau] = m > 1e-12 ? (2 * acf) / m : 0;
  }

  // Tìm đỉnh dương rõ nhất đầu tiên vượt ngưỡng 0.85 * globalMax (tránh lỗi nhảy quãng tám octave error)
  const peaks: Array<{ tau: number; val: number }> = [];
  let maxVal = 0;
  for (let tau = MIN_LAG; tau <= MAX_LAG; tau++) {
    const v = nsdf[tau];
    if (v > 0.38 && v >= nsdf[tau - 1] && v > nsdf[tau + 1]) {
      peaks.push({ tau, val: v });
      if (v > maxVal) maxVal = v;
    }
  }

  if (peaks.length === 0 || maxVal < 0.42) {
    return { f0: 0, clarity: maxVal, rms };
  }

  const chosen = peaks.find((p) => p.val >= 0.86 * maxVal) ?? peaks[0];
  const t = chosen.tau;
  const y1 = nsdf[t - 1];
  const y2 = nsdf[t];
  const y3 = nsdf[t + 1];
  const denom = y1 - 2 * y2 + y3;
  const delta = Math.abs(denom) > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (y1 - y3)) / denom)) : 0;
  const refinedLag = t + delta;
  const f0 = SAMPLE_RATE / refinedLag;

  if (f0 < MIN_F0_HZ || f0 > MAX_F0_HZ) {
    return { f0: 0, clarity: 0, rms };
  }
  return { f0, clarity: chosen.val, rms };
}

/**
 * Phân tích phổ năng lượng 3 dải (Trầm <550Hz, Trung 550-2400Hz, Cao >2400Hz) & Trọng tâm tần số (Spectral Centroid)
 * trực tiếp từ ma trận Mel-dB 128x128 (tiết kiệm 100% chi phí FFT lặp lại).
 */
export function computeSpectralBandsFromMelPreview(melPreview64: Uint8Array): {
  lowBandRatio: number;
  midBandRatio: number;
  highBandRatio: number;
  spectralCentroidHz: number;
} {
  // Trong melPreview64: hàng y=0 là tần số cao nhất (8000 Hz), hàng y=63 là tần số thấp nhất (0 Hz)
  let eLow = 0;
  let eMid = 0;
  let eHigh = 0;
  let weightedFreq = 0;
  let totalPower = 1e-9;

  for (let y = 0; y < 64; y++) {
    const melIdx = (63 - y) * 2; // 0..126
    // Xấp xỉ tần số tâm của dải Slaney Mel thứ melIdx
    const approxHz =
      melIdx < 30
        ? (melIdx / 30) * 1000
        : 1000 * Math.exp((Math.log(8) * (melIdx - 30)) / 98);

    let rowEnergy = 0;
    for (let x = 0; x < 64; x++) {
      const norm01 = melPreview64[y * 64 + x] / 255;
      // Chuyển từ thang log dB chuẩn hóa về biên độ năng lượng tương đối
      const p = Math.pow(10, (norm01 - 1) * 3.0);
      rowEnergy += p;
    }

    if (approxHz < 550) eLow += rowEnergy;
    else if (approxHz <= 2400) eMid += rowEnergy;
    else eHigh += rowEnergy;

    weightedFreq += rowEnergy * approxHz;
    totalPower += rowEnergy;
  }

  const bandSum = Math.max(1e-9, eLow + eMid + eHigh);
  return {
    lowBandRatio: eLow / bandSum,
    midBandRatio: eMid / bandSum,
    highBandRatio: eHigh / bandSum,
    spectralCentroidHz: Math.round(weightedFreq / totalPower),
  };
}

export function analyzeVoicePitchAndTone(
  samples16k: Float32Array,
  melPreview64: Uint8Array,
): VoicePitchMetrics {
  const spectral = computeSpectralBandsFromMelPreview(melPreview64);

  if (samples16k.length < FRAME_LEN) {
    return {
      voiced: false,
      f0MeanHz: 0,
      f0CurrentHz: 0,
      f0MinHz: 0,
      f0MaxHz: 0,
      pitchSpanSemitones: 0,
      noteLabel: '—',
      minNoteLabel: '—',
      maxNoteLabel: '—',
      register: 'unvoiced',
      registerVi: 'Khoảng lặng',
      intonation: 'steady',
      intonationVi: 'Chưa có giọng',
      ...spectral,
      pitchContourNorm: Array(32).fill(-1),
    };
  }

  const totalFrames = Math.floor((samples16k.length - FRAME_LEN) / HOP_LEN) + 1;
  // Quét tối đa ~64 khung phân bố đều trên đoạn 4s để giữ độ trễ < 1.5ms trong Worker
  const stepFrame = Math.max(1, Math.floor(totalFrames / 64));
  const rawPitches: number[] = [];
  const voicedPitches: number[] = [];

  for (let f = 0; f < totalFrames; f += stepFrame) {
    const start = f * HOP_LEN;
    const sub = samples16k.subarray(start, start + FRAME_LEN);
    const { f0 } = detectFramePitchHz(sub);
    rawPitches.push(f0);
    if (f0 > 0) voicedPitches.push(f0);
  }

  // Nén về đúng 32 mốc chuẩn hóa [0..1] (log-scale từ 70Hz..450Hz) để vẽ đồ thị nốt cao/trầm
  const contour32: number[] = [];
  const logMin = Math.log2(70);
  const logMax = Math.log2(450);
  for (let i = 0; i < 32; i++) {
    const sIdx = Math.floor((i * rawPitches.length) / 32);
    const eIdx = Math.max(sIdx + 1, Math.floor(((i + 1) * rawPitches.length) / 32));
    let sum = 0;
    let cnt = 0;
    for (let j = sIdx; j < eIdx && j < rawPitches.length; j++) {
      if (rawPitches[j] > 0) {
        sum += rawPitches[j];
        cnt++;
      }
    }
    if (cnt === 0) {
      contour32.push(-1);
    } else {
      const avg = sum / cnt;
      const norm = (Math.log2(Math.max(70, Math.min(450, avg))) - logMin) / (logMax - logMin);
      contour32.push(Math.max(0.04, Math.min(0.98, norm)));
    }
  }

  if (voicedPitches.length < 3) {
    return {
      voiced: false,
      f0MeanHz: 0,
      f0CurrentHz: 0,
      f0MinHz: 0,
      f0MaxHz: 0,
      pitchSpanSemitones: 0,
      noteLabel: '—',
      minNoteLabel: '—',
      maxNoteLabel: '—',
      register: 'unvoiced',
      registerVi: 'Âm vô thanh / Nhỏ',
      intonation: 'steady',
      intonationVi: 'Đều ngang',
      ...spectral,
      pitchContourNorm: contour32,
    };
  }

  // Khử nhiễu ngoại lai bằng phân vị 10% - 90%
  const sorted = [...voicedPitches].sort((a, b) => a - b);
  const p10 = sorted[Math.floor(sorted.length * 0.1)];
  const p90 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9))];
  const trimmed = voicedPitches.filter((v) => v >= p10 * 0.92 && v <= p90 * 1.08);
  const clean = trimmed.length > 0 ? trimmed : voicedPitches;

  const f0MeanHz = clean.reduce((a, b) => a + b, 0) / clean.length;
  const f0CurrentHz = voicedPitches[voicedPitches.length - 1];
  const f0MinHz = Math.min(...clean);
  const f0MaxHz = Math.max(...clean);
  const pitchSpanSemitones = Math.max(0, 12 * Math.log2(Math.max(1, f0MaxHz) / Math.max(1, f0MinHz)));

  // So sánh nửa đầu vs nửa cuối của các khung hữu thanh để đo xu hướng lên giọng / trầm xuống
  const half = Math.max(1, Math.floor(voicedPitches.length / 2));
  const earlyMean = voicedPitches.slice(0, half).reduce((a, b) => a + b, 0) / half;
  const lateMean =
    voicedPitches.slice(half).reduce((a, b) => a + b, 0) /
    Math.max(1, voicedPitches.length - half);
  const deltaSemitones = 12 * Math.log2(Math.max(1, lateMean) / Math.max(1, earlyMean));

  let intonation: IntonationTrend = 'steady';
  let intonationVi = 'Đều ngang (→)';
  if (deltaSemitones >= 1.8) {
    intonation = 'rising';
    intonationVi = 'Vút cao lên (↗)';
  } else if (deltaSemitones <= -1.8) {
    intonation = 'falling';
    intonationVi = 'Trầm xuống (↘)';
  } else if (pitchSpanSemitones >= 5.2) {
    intonation = 'dynamic';
    intonationVi = 'Biến thiên mạnh (〰)';
  }

  const { register, registerVi } = classifyPitchRegister(f0MeanHz);

  return {
    voiced: true,
    f0MeanHz: Math.round(f0MeanHz * 10) / 10,
    f0CurrentHz: Math.round(f0CurrentHz * 10) / 10,
    f0MinHz: Math.round(f0MinHz),
    f0MaxHz: Math.round(f0MaxHz),
    pitchSpanSemitones: Math.round(pitchSpanSemitones * 10) / 10,
    noteLabel: hzToNoteLabel(f0MeanHz),
    minNoteLabel: hzToNoteLabel(f0MinHz),
    maxNoteLabel: hzToNoteLabel(f0MaxHz),
    register,
    registerVi,
    intonation,
    intonationVi,
    ...spectral,
    pitchContourNorm: contour32,
  };
}

/**
 * Kết hợp nhẹ đặc trưng vật lý của tông giọng (Nốt cao/trầm, độ mở quãng bán âm, xu hướng lên/xuống giọng)
 * với xác suất của mô hình `AudioCNN` duy nhất khi người dùng nói trực tiếp qua Micro,
 * giữ nguyên tính chính xác của `AudioCNN` đồng thời nhạy bén với sắc thái tông giọng thực tế.
 */
export function refineVoiceProbabilitiesWithPitch(
  cnnProbs: EmotionProbabilities,
  pitch: VoicePitchMetrics,
  strength = 0.14,
): EmotionProbabilities {
  if (!pitch.voiced || strength <= 0) {
    return cnnProbs;
  }

  const boost: Record<EmotionKey, number> = {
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

  // Nốt cao + biên độ quãng giọng rộng / vút lên -> Hào hứng, Ngạc nhiên, Vui vẻ, Sợ hãi
  if (pitch.register === 'high') {
    boost.excited += 0.35;
    boost.surprise += 0.30;
    boost.happy += 0.22;
    boost.fear += 0.18;
    boost.boredom -= 0.25;
    boost.sad -= 0.15;
  } else if (pitch.register === 'low') {
    // Nốt trầm -> Buồn, Chán nản, Khinh bỉ, Trung tính (hoặc Giận dữ trầm gằn nếu năng lượng cao)
    if (pitch.highBandRatio > 0.24 || pitch.spectralCentroidHz > 1450) {
      boost.angry += 0.32;
      boost.contempt += 0.18;
    } else {
      boost.sad += 0.28;
      boost.boredom += 0.30;
      boost.neutral += 0.15;
      boost.excited -= 0.25;
      boost.surprise -= 0.20;
    }
  }

  // Biến thiên quãng giọng (Semitone Span) & Xu hướng lên/xuống cuối câu
  if (pitch.intonation === 'rising') {
    boost.surprise += 0.28;
    boost.excited += 0.22;
    boost.fear += 0.14;
  } else if (pitch.intonation === 'falling') {
    boost.sad += 0.22;
    boost.boredom += 0.18;
    boost.disgust += 0.12;
  } else if (pitch.intonation === 'steady' && pitch.pitchSpanSemitones < 2.6) {
    boost.neutral += 0.25;
    boost.boredom += 0.25;
    boost.excited -= 0.20;
  } else if (pitch.intonation === 'dynamic') {
    boost.excited += 0.25;
    boost.angry += 0.20;
    boost.happy += 0.18;
  }

  const out: Partial<Record<EmotionKey, number>> = {};
  for (const k of EMOTION_KEYS) {
    out[k] = cnnProbs[k] * Math.exp(strength * boost[k]);
  }
  return normalizeProbabilities(out);
}

/**
 * Bộ phân tích Tần số Giọng nói (Fundamental Pitch F0), Nốt nhạc (Nốt Trầm / Trung / Cao),
 * Quãng biến thiên cao độ (Semitones), Đường cong ngữ điệu (Intonation Contour) & Tỷ trọng dải tần
 * trên luồng âm thanh 16 kHz.
 *
 * Tối ưu hiệu năng:
 * - Giảm mẫu 2x (8 kHz hiệu dụng, Nyquist = 4000 Hz >> MAX_F0 = 560 Hz) + tái sử dụng buffer
 *   giúp tính NSDF nhanh hơn ~5-8x và không cấp phát rác bộ nhớ.
 * - Tinh chỉnh hậu nghiệm theo đặc trưng không phụ thuộc giới tính (biến thiên quãng giọng,
 *   ngữ điệu lên/xuống, năng lượng dải cao) — loại bỏ thiên lệch ép giọng nam trầm về Buồn/Trung tính.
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
const DECIM = 2; // 8 kHz hiệu dụng cho F0
const EFF_SR = SAMPLE_RATE / DECIM;
const FRAME_LEN = 1024; // 64ms @ 16kHz
const DECIM_LEN = FRAME_LEN / DECIM; // 512 mẫu @ 8kHz
const HOP_LEN = 512; // 32ms @ 16kHz
const MIN_F0_HZ = 65; // C2
const MAX_F0_HZ = 560; // C#5
const MIN_LAG = Math.floor(EFF_SR / MAX_F0_HZ); // 14
const MAX_LAG = Math.ceil(EFF_SR / MIN_F0_HZ); // 124

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

// Bộ đệm tái sử dụng cho NSDF (tránh cấp phát 64 lần mỗi khung)
const centeredBuf = new Float32Array(DECIM_LEN);
const nsdfBuf = new Float32Array(MAX_LAG + 2);

function hzToNoteLabel(hz: number): string {
  if (!Number.isFinite(hz) || hz <= 0) return '—';
  const midi = Math.round(69 + 12 * Math.log2(hz / 440));
  const noteIdx = ((midi % 12) + 12) % 12;
  const octave = Math.floor(midi / 12) - 1;
  return `${NOTE_NAMES[noteIdx]}${octave} (${Math.round(hz)} Hz)`;
}

function classifyPitchRegister(f0Hz: number): {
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
 * Thuật toán McLeod Pitch Method (NSDF) giảm mẫu 2x kèm nội suy Parabol.
 */
function detectFramePitchHz(frame: Float32Array): { f0: number; rms: number } {
  let mean = 0;
  for (let i = 0; i < DECIM_LEN; i++) {
    const v = 0.5 * (frame[i * 2] + frame[i * 2 + 1]);
    centeredBuf[i] = v;
    mean += v;
  }
  mean /= DECIM_LEN;

  let energy = 0;
  for (let i = 0; i < DECIM_LEN; i++) {
    const v = centeredBuf[i] - mean;
    centeredBuf[i] = v;
    energy += v * v;
  }
  const rms = Math.sqrt(energy / DECIM_LEN);
  if (rms < 0.0055) {
    return { f0: 0, rms };
  }

  for (let tau = MIN_LAG - 1; tau <= MAX_LAG + 1; tau++) {
    let acf = 0;
    let m = 0;
    const limit = DECIM_LEN - tau;
    for (let i = 0; i < limit; i++) {
      const a = centeredBuf[i];
      const b = centeredBuf[i + tau];
      acf += a * b;
      m += a * a + b * b;
    }
    nsdfBuf[tau] = m > 1e-12 ? (2 * acf) / m : 0;
  }

  let maxVal = 0;
  const peakTaus: number[] = [];
  const peakVals: number[] = [];
  for (let tau = MIN_LAG; tau <= MAX_LAG; tau++) {
    const v = nsdfBuf[tau];
    if (v > 0.38 && v >= nsdfBuf[tau - 1] && v > nsdfBuf[tau + 1]) {
      peakTaus.push(tau);
      peakVals.push(v);
      if (v > maxVal) maxVal = v;
    }
  }

  if (peakTaus.length === 0 || maxVal < 0.42) {
    return { f0: 0, rms };
  }

  let chosenTau = peakTaus[0];
  const cutoff = 0.86 * maxVal;
  for (let i = 0; i < peakVals.length; i++) {
    if (peakVals[i] >= cutoff) {
      chosenTau = peakTaus[i];
      break;
    }
  }

  const y1 = nsdfBuf[chosenTau - 1];
  const y2 = nsdfBuf[chosenTau];
  const y3 = nsdfBuf[chosenTau + 1];
  const denom = y1 - 2 * y2 + y3;
  const delta =
    Math.abs(denom) > 1e-9
      ? Math.max(-0.5, Math.min(0.5, (0.5 * (y1 - y3)) / denom))
      : 0;
  const f0 = EFF_SR / (chosenTau + delta);

  if (f0 < MIN_F0_HZ || f0 > MAX_F0_HZ) {
    return { f0: 0, rms };
  }
  return { f0, rms };
}

/**
 * Phân tích phổ năng lượng 3 dải (Trầm <550Hz, Trung 550-2400Hz, Cao >2400Hz) & Trọng tâm tần số
 * trực tiếp từ ma trận Mel preview 64x64.
 */
function computeSpectralBandsFromMelPreview(melPreview64: Uint8Array): {
  lowBandRatio: number;
  midBandRatio: number;
  highBandRatio: number;
  spectralCentroidHz: number;
} {
  let eLow = 0;
  let eMid = 0;
  let eHigh = 0;
  let weightedFreq = 0;
  let totalPower = 1e-9;

  for (let y = 0; y < 64; y++) {
    const melIdx = (63 - y) * 2;
    const approxHz =
      melIdx < 30
        ? (melIdx / 30) * 1000
        : 1000 * Math.exp((Math.log(8) * (melIdx - 30)) / 98);

    let rowEnergy = 0;
    const rowOff = y * 64;
    for (let x = 0; x < 64; x++) {
      const norm01 = melPreview64[rowOff + x] / 255;
      rowEnergy += Math.pow(10, (norm01 - 1) * 3.0);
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
  const stepFrame = Math.max(1, Math.floor(totalFrames / 48));
  const rawPitches: number[] = [];
  const voicedPitches: number[] = [];

  for (let f = 0; f < totalFrames; f += stepFrame) {
    const start = f * HOP_LEN;
    const { f0 } = detectFramePitchHz(samples16k.subarray(start, start + FRAME_LEN));
    rawPitches.push(f0);
    if (f0 > 0) voicedPitches.push(f0);
  }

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

  const sorted = [...voicedPitches].sort((a, b) => a - b);
  const p10 = sorted[Math.floor(sorted.length * 0.1)];
  const p90 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9))];
  const trimmed = voicedPitches.filter((v) => v >= p10 * 0.92 && v <= p90 * 1.08);
  const clean = trimmed.length > 0 ? trimmed : voicedPitches;

  const f0MeanHz = clean.reduce((a, b) => a + b, 0) / clean.length;
  const f0CurrentHz = voicedPitches[voicedPitches.length - 1];
  const f0MinHz = Math.min(...clean);
  const f0MaxHz = Math.max(...clean);
  const pitchSpanSemitones = Math.max(
    0,
    12 * Math.log2(Math.max(1, f0MaxHz) / Math.max(1, f0MinHz)),
  );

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
 * Tinh chỉnh nhẹ hậu nghiệm của `AudioCNN` bằng đặc trưng ngữ điệu KHÔNG phụ thuộc giới tính
 * (biến thiên quãng bán âm, xu hướng lên/xuống giọng, năng lượng dải cao) thay vì phạt giọng nam trầm.
 */
export function refineVoiceProbabilitiesWithPitch(
  cnnProbs: EmotionProbabilities,
  pitch: VoicePitchMetrics,
  strength = 0.16,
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
  };

  // Năng lượng dải cao mạnh (giọng gắt / lớn tiếng) -> Giận dữ hoặc Hào hứng/Ngạc nhiên
  if (pitch.highBandRatio > 0.25 || pitch.spectralCentroidHz > 1650) {
    boost.angry += 0.30;
    boost.surprise += 0.15;
    boost.sad -= 0.18;
  }

  // Biến thiên quãng giọng (Semitone Span) & Xu hướng lên/xuống cuối câu (độc lập giới tính)
  if (pitch.intonation === 'rising') {
    boost.surprise += 0.34;
    boost.happy += 0.24;
    boost.fear += 0.14;
  } else if (pitch.intonation === 'falling') {
    boost.sad += 0.24;
    boost.neutral += 0.18;
  } else if (pitch.intonation === 'steady' && pitch.pitchSpanSemitones < 2.2) {
    boost.neutral += 0.32;
    boost.sad += 0.12;
    boost.surprise -= 0.22;
  } else if (pitch.intonation === 'dynamic') {
    boost.happy += 0.30;
    boost.angry += 0.22;
    boost.surprise += 0.22;
    boost.neutral -= 0.22;
  }

  const out: Partial<Record<EmotionKey, number>> = {};
  for (const k of EMOTION_KEYS) {
    out[k] = cnnProbs[k] * Math.exp(strength * boost[k]);
  }
  return normalizeProbabilities(out);
}

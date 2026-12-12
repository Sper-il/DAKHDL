/**
 * Bộ trích xuất Mel-Spectrogram 128x128 chuẩn hóa khớp 100% với pipeline huấn luyện
 * `results/runs/20261117-063812/best.pt` (librosa Slaney mel, sr=16000, n_fft=2048,
 * hop_length=512, n_mels=128, 4.0s = 64000 mẫu -> 126 cột + pad 2 cột 0, top_db=80).
 *
 * Tối ưu hiệu năng:
 * - Lưu bộ lọc Mel dạng thưa (chỉ duyệt các bin khác 0) -> giảm ~60x số phép tính vòng lặp.
 * - Tái sử dụng toàn bộ bộ đệm Float32Array để tránh cấp phát rác bộ nhớ (GC) khi chạy realtime.
 */
import { AUDIO_MEAN, AUDIO_STD } from '../config/runtimeModel';

export const AUDIO_SR = 16000;
export const AUDIO_N_FFT = 2048;
export const AUDIO_HOP = 512;
export const AUDIO_N_MELS = 128;
export const AUDIO_CLIP_SAMPLES = 64000; // 4.0 giây chuẩn
export const AUDIO_STFT_FRAMES = 126; // floor(64000 / 512) + 1

const N_BINS = (AUDIO_N_FFT >> 1) + 1; // 1025
const HALF_FFT = AUDIO_N_FFT >> 1;

let cachedHannWindow: Float32Array | null = null;
let cachedMelBasis: Float32Array | null = null;
let cachedMelStartBin: Int16Array | null = null;
let cachedMelEndBin: Int16Array | null = null;
let cachedBitRev: Int32Array | null = null;
let cachedCosTable: Float64Array | null = null;
let cachedSinTable: Float64Array | null = null;

// Bộ đệm tái sử dụng giúp giảm cấp phát bộ nhớ trên từng khung suy luận
const fftRe = new Float64Array(AUDIO_N_FFT);
const fftIm = new Float64Array(AUDIO_N_FFT);
const powerBins = new Float32Array(N_BINS);
const paddedBuf = new Float32Array(AUDIO_CLIP_SAMPLES + 2 * HALF_FFT);
const frameBuf = new Float32Array(AUDIO_N_FFT);
const melPowerBuf = new Float32Array(AUDIO_N_MELS * AUDIO_STFT_FRAMES);
const melDbFullBuf = new Float32Array(128 * 128);

function initTables() {
  if (cachedHannWindow && cachedMelBasis && cachedBitRev) return;

  // 1. Cửa sổ Hann chu kỳ chuẩn (periodic=True như librosa/scipy.signal.get_window)
  const win = new Float32Array(AUDIO_N_FFT);
  for (let i = 0; i < AUDIO_N_FFT; i++) {
    win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / AUDIO_N_FFT);
  }
  cachedHannWindow = win;

  // 2. Bảng đảo bit & hệ số lượng giác cho FFT 2048 điểm
  const rev = new Int32Array(AUDIO_N_FFT);
  for (let i = 1, j = 0; i < AUDIO_N_FFT; i++) {
    let bit = AUDIO_N_FFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    rev[i] = j;
  }
  cachedBitRev = rev;

  const cosT = new Float64Array(AUDIO_N_FFT);
  const sinT = new Float64Array(AUDIO_N_FFT);
  for (let len = 2; len <= AUDIO_N_FFT; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    for (let k = 0; k < half; k++) {
      cosT[half + k] = Math.cos(ang * k);
      sinT[half + k] = Math.sin(ang * k);
    }
  }
  cachedCosTable = cosT;
  cachedSinTable = sinT;

  // 3. Bộ lọc Slaney Mel-scale chuẩn hóa diện tích (norm='slaney') + chỉ số khoảng bin khác 0
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;

  const hzToMel = (f: number) =>
    f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / logStep : f / fSp;
  const melToHz = (m: number) =>
    m >= minLogMel ? minLogHz * Math.exp(logStep * (m - minLogMel)) : fSp * m;

  const mMin = hzToMel(0);
  const mMax = hzToMel(AUDIO_SR / 2);
  const pts = new Float64Array(AUDIO_N_MELS + 2);
  for (let i = 0; i < AUDIO_N_MELS + 2; i++) {
    pts[i] = melToHz(mMin + ((mMax - mMin) * i) / (AUDIO_N_MELS + 1));
  }

  const basis = new Float32Array(AUDIO_N_MELS * N_BINS);
  const startBins = new Int16Array(AUDIO_N_MELS);
  const endBins = new Int16Array(AUDIO_N_MELS);

  for (let m = 0; m < AUDIO_N_MELS; m++) {
    const fLeft = pts[m];
    const fCenter = pts[m + 1];
    const fRight = pts[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    const rowOffset = m * N_BINS;
    let firstNonZero = N_BINS;
    let lastNonZero = -1;

    for (let k = 0; k < N_BINS; k++) {
      const f = (k * AUDIO_SR) / AUDIO_N_FFT;
      const up = (f - fLeft) / (fCenter - fLeft);
      const down = (fRight - f) / (fRight - fCenter);
      const w = Math.max(0, Math.min(up, down)) * enorm;
      if (w > 0) {
        basis[rowOffset + k] = w;
        if (k < firstNonZero) firstNonZero = k;
        if (k > lastNonZero) lastNonZero = k;
      }
    }
    startBins[m] = firstNonZero;
    endBins[m] = lastNonZero;
  }

  cachedMelBasis = basis;
  cachedMelStartBin = startBins;
  cachedMelEndBin = endBins;
}

function computePowerSpectrum2048(windowedFrame: Float32Array): Float32Array {
  const rev = cachedBitRev!;
  const cosT = cachedCosTable!;
  const sinT = cachedSinTable!;

  for (let i = 0; i < AUDIO_N_FFT; i++) {
    fftRe[rev[i]] = windowedFrame[i];
    fftIm[rev[i]] = 0;
  }

  for (let len = 2; len <= AUDIO_N_FFT; len <<= 1) {
    const half = len >> 1;
    for (let i = 0; i < AUDIO_N_FFT; i += len) {
      for (let k = 0; k < half; k++) {
        const wRe = cosT[half + k];
        const wIm = sinT[half + k];
        const idxA = i + k;
        const idxB = idxA + half;
        const uRe = fftRe[idxA];
        const uIm = fftIm[idxA];
        const bRe = fftRe[idxB];
        const bIm = fftIm[idxB];
        const vRe = bRe * wRe - bIm * wIm;
        const vIm = bRe * wIm + bIm * wRe;
        fftRe[idxA] = uRe + vRe;
        fftIm[idxA] = uIm + vIm;
        fftRe[idxB] = uRe - vRe;
        fftIm[idxB] = uIm - vIm;
      }
    }
  }

  for (let k = 0; k < N_BINS; k++) {
    powerBins[k] = fftRe[k] * fftRe[k] + fftIm[k] * fftIm[k];
  }
  return powerBins;
}

/**
 * Cắt bỏ khoảng lặng thừa ở đầu câu nói trong luồng Micro trực tiếp
 * để đoạn giọng nói thật nằm gọn từ đầu cửa sổ Mel 4s (khớp định dạng tập huấn luyện).
 */
export function trimLeadingSilenceForLive(samples16k: Float32Array): Float32Array {
  const n = samples16k.length;
  if (n <= 4000) return samples16k;

  let peak = 0;
  for (let i = 0; i < n; i += 4) {
    const a = Math.abs(samples16k[i]);
    if (a > peak) peak = a;
  }
  if (peak < 0.008) return samples16k;

  const thresh = Math.max(0.006, peak * 0.14);
  const block = 320; // 20ms
  let firstActive = 0;
  for (let i = 0; i + block <= n; i += block) {
    let maxInBlock = 0;
    for (let j = i; j < i + block; j += 2) {
      const a = Math.abs(samples16k[j]);
      if (a > maxInBlock) maxInBlock = a;
    }
    if (maxInBlock >= thresh) {
      firstActive = Math.max(0, i - 1600); // giữ thêm 100ms đệm trước khi vào câu
      break;
    }
  }
  return firstActive > 0 && n - firstActive >= 8000
    ? samples16k.subarray(firstActive)
    : samples16k;
}

/**
 * Biến đổi đoạn âm thanh 16kHz thành:
 *  - `normalizedTensor`: Float32Array(128*128) chuẩn Z-score đưa thẳng vào `audio_cnn_runs.onnx`
 *  - `melDbPreview`: Uint8Array(64*64) rút gọn thang [0..255] để vẽ Heatmap Mel-Spectrogram trực quan trên UI
 */
export function computeMel128ForAudioCnn(samples16k: Float32Array): {
  normalizedTensor: Float32Array;
  melDbPreview: Uint8Array;
} {
  initTables();
  const win = cachedHannWindow!;
  const basis = cachedMelBasis!;
  const startBins = cachedMelStartBin!;
  const endBins = cachedMelEndBin!;

  // Xóa vùng đệm tái sử dụng và nạp tối đa 4.0s âm thanh vào giữa vùng pad FFT
  paddedBuf.fill(0);
  const copyLen = Math.min(AUDIO_CLIP_SAMPLES, samples16k.length);
  paddedBuf.set(samples16k.subarray(0, copyLen), HALF_FFT);

  let maxPower = 1e-10;

  for (let t = 0; t < AUDIO_STFT_FRAMES; t++) {
    const start = t * AUDIO_HOP;
    for (let i = 0; i < AUDIO_N_FFT; i++) {
      frameBuf[i] = paddedBuf[start + i] * win[i];
    }
    const pow = computePowerSpectrum2048(frameBuf);

    // Duyệt thưa: chỉ nhân các bin tần số khác 0 của mỗi dải tam giác Mel
    for (let m = 0; m < AUDIO_N_MELS; m++) {
      const bOff = m * N_BINS;
      const kStart = startBins[m];
      const kEnd = endBins[m];
      let s = 0;
      for (let k = kStart; k <= kEnd; k++) {
        s += basis[bOff + k] * pow[k];
      }
      melPowerBuf[m * AUDIO_STFT_FRAMES + t] = s;
      if (s > maxPower) maxPower = s;
    }
  }

  const normalizedTensor = new Float32Array(128 * 128);
  const invMaxPower = 1.0 / maxPower;
  const invStd = 1.0 / AUDIO_STD;

  for (let m = 0; m < 128; m++) {
    const rowOut = m * 128;
    const rowIn = m * AUDIO_STFT_FRAMES;
    for (let t = 0; t < 128; t++) {
      let db = 0;
      if (t < AUDIO_STFT_FRAMES) {
        const p = melPowerBuf[rowIn + t];
        const ratio = (p > 1e-10 ? p : 1e-10) * invMaxPower;
        const rawDb = 10 * Math.log10(ratio);
        db = rawDb < -80 ? -80 : rawDb;
      }
      melDbFullBuf[rowOut + t] = db;
      normalizedTensor[rowOut + t] = (db - AUDIO_MEAN) * invStd;
    }
  }

  // Tạo ảnh preview 64x64 nhẹ nhàng gửi từ Worker về UI
  const melDbPreview = new Uint8Array(64 * 64);
  for (let y = 0; y < 64; y++) {
    const m = (63 - y) * 2; // Tần số cao ở trên, tần số thấp ở dưới
    const rowOff = m * 128;
    const outRow = y * 64;
    for (let x = 0; x < 64; x++) {
      const t = x * 2;
      const db = melDbFullBuf[rowOff + (t < 126 ? t : 125)]; // [-80..0]
      const scaled = Math.round(((db + 80) / 80) * 255);
      melDbPreview[outRow + x] = scaled < 0 ? 0 : scaled > 255 ? 255 : scaled;
    }
  }

  return { normalizedTensor, melDbPreview };
}

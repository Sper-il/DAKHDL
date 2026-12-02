/**
 * Bộ trích xuất Mel-Spectrogram 128x128 chuẩn hóa khớp 100% với pipeline huấn luyện
 * `runs/audio_cnn_20261117_063812/best.pt` (librosa Slaney mel, sr=16000, n_fft=2048,
 * hop_length=512, n_mels=128, 4.0s = 64000 mẫu -> 126 cột + pad 2 cột 0, top_db=80).
 */

export const AUDIO_SR = 16000;
export const AUDIO_N_FFT = 2048;
export const AUDIO_HOP = 512;
export const AUDIO_N_MELS = 128;
export const AUDIO_CLIP_SAMPLES = 64000; // 4.0 giây chuẩn
export const AUDIO_STFT_FRAMES = 126; // floor(64000 / 512) + 1
export const AUDIO_CNN_MEAN = -58.323137777396916;
export const AUDIO_CNN_STD = 21.02955060542119;

const N_BINS = (AUDIO_N_FFT >> 1) + 1; // 1025

let cachedHannWindow: Float32Array | null = null;
let cachedMelBasis: Float32Array | null = null;
let cachedBitRev: Int32Array | null = null;
let cachedCosTable: Float64Array | null = null;
let cachedSinTable: Float64Array | null = null;

function initTables() {
  if (cachedHannWindow && cachedMelBasis && cachedBitRev) return;

  // 1. Cửa sổ Hann chu kỳ chuẩn (periodic=True như librosa/scipy.signal.get_window)
  const win = new Float32Array(AUDIO_N_FFT);
  for (let i = 0; i < AUDIO_N_FFT; i++) {
    win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / AUDIO_N_FFT);
  }
  cachedHannWindow = win;

  // 2. Bảng đảo bit & hệ số lượng giác cho FFT 2048 điểm siêu tốc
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

  // 3. Bộ lọc Slaney Mel-scale chuẩn hóa diện tích (norm='slaney')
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
  for (let m = 0; m < AUDIO_N_MELS; m++) {
    const fLeft = pts[m];
    const fCenter = pts[m + 1];
    const fRight = pts[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    const rowOffset = m * N_BINS;
    for (let k = 0; k < N_BINS; k++) {
      const f = (k * AUDIO_SR) / AUDIO_N_FFT;
      const up = (f - fLeft) / (fCenter - fLeft);
      const down = (fRight - f) / (fRight - fCenter);
      const w = Math.max(0, Math.min(up, down));
      basis[rowOffset + k] = w * enorm;
    }
  }
  cachedMelBasis = basis;
}

const fftRe = new Float64Array(AUDIO_N_FFT);
const fftIm = new Float64Array(AUDIO_N_FFT);
const powerBins = new Float32Array(N_BINS);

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
 * Biến đổi đoạn âm thanh 16kHz thành:
 *  - `normalizedTensor`: Float32Array(128*128) chuẩn Z-score đưa thẳng vào `audio_cnn_runs.onnx`
 *  - `melDbUint8`: Uint8Array(64*64) rút gọn thang [0..255] để vẽ Heatmap Mel-Spectrogram trực quan trên UI
 */
export function computeMel128ForAudioCnn(samples16k: Float32Array): {
  normalizedTensor: Float32Array;
  melDbPreview: Uint8Array;
} {
  initTables();
  const win = cachedHannWindow!;
  const basis = cachedMelBasis!;

  const fixed = new Float32Array(AUDIO_CLIP_SAMPLES);
  fixed.set(samples16k.subarray(0, Math.min(AUDIO_CLIP_SAMPLES, samples16k.length)));

  const pad = AUDIO_N_FFT >> 1;
  const padded = new Float32Array(AUDIO_CLIP_SAMPLES + 2 * pad);
  padded.set(fixed, pad);

  const melPower = new Float32Array(AUDIO_N_MELS * AUDIO_STFT_FRAMES);
  const frameBuf = new Float32Array(AUDIO_N_FFT);
  let maxPower = 1e-10;

  for (let t = 0; t < AUDIO_STFT_FRAMES; t++) {
    const start = t * AUDIO_HOP;
    for (let i = 0; i < AUDIO_N_FFT; i++) {
      frameBuf[i] = padded[start + i] * win[i];
    }
    const pow = computePowerSpectrum2048(frameBuf);

    for (let m = 0; m < AUDIO_N_MELS; m++) {
      const bOff = m * N_BINS;
      let s = 0;
      for (let k = 0; k < N_BINS; k++) {
        const w = basis[bOff + k];
        if (w > 0) s += w * pow[k];
      }
      melPower[m * AUDIO_STFT_FRAMES + t] = s;
      if (s > maxPower) maxPower = s;
    }
  }

  const normalizedTensor = new Float32Array(128 * 128);
  const melDbFull = new Float32Array(128 * 128);

  for (let m = 0; m < 128; m++) {
    for (let t = 0; t < 128; t++) {
      let db = 0;
      if (t < AUDIO_STFT_FRAMES) {
        const p = Math.max(1e-10, melPower[m * AUDIO_STFT_FRAMES + t]);
        db = Math.max(-80, 10 * Math.log10(p / maxPower));
      }
      melDbFull[m * 128 + t] = db;
      normalizedTensor[m * 128 + t] = (db - AUDIO_CNN_MEAN) / AUDIO_CNN_STD;
    }
  }

  // Tạo ảnh preview 64x64 nhẹ nhàng gửi từ Worker về UI
  const melDbPreview = new Uint8Array(64 * 64);
  for (let y = 0; y < 64; y++) {
    const m = (63 - y) * 2; // Tần số cao ở trên, tần số thấp ở dưới
    for (let x = 0; x < 64; x++) {
      const t = Math.min(125, x * 2);
      const db = melDbFull[m * 128 + t]; // [-80..0]
      melDbPreview[y * 64 + x] = Math.max(
        0,
        Math.min(255, Math.round(((db + 80) / 80) * 255)),
      );
    }
  }

  return { normalizedTensor, melDbPreview };
}

export const TARGET_SAMPLE_RATE = 16000;

/**
 * Giải mã trực tiếp tệp RIFF WAVE PCM 16-bit/32-bit sang Mono 16kHz thuần JS.
 * Đảm bảo chạy ổn định 100% trên cả iOS/iPadOS Safari ngay cả khi AudioContext đang suspended.
 */
function tryDecodeRiffWavTo16k(arrayBuffer: ArrayBuffer): {
  samples16k: Float32Array;
  durationSec: number;
} | null {
  if (arrayBuffer.byteLength < 44) return null;
  const view = new DataView(arrayBuffer);
  const riff =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  const wave =
    String.fromCharCode(view.getUint8(8)) +
    String.fromCharCode(view.getUint8(9)) +
    String.fromCharCode(view.getUint8(10)) +
    String.fromCharCode(view.getUint8(11));
  if (riff !== 'RIFF' || wave !== 'WAVE') return null;

  let pos = 12;
  let fmtTag = 1;
  let channels = 1;
  let sampleRate = 16000;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;

  while (pos + 8 <= view.byteLength) {
    const chunkId =
      String.fromCharCode(view.getUint8(pos)) +
      String.fromCharCode(view.getUint8(pos + 1)) +
      String.fromCharCode(view.getUint8(pos + 2)) +
      String.fromCharCode(view.getUint8(pos + 3));
    const chunkSize = view.getUint32(pos + 4, true);
    if (chunkId === 'fmt ' && pos + 24 <= view.byteLength) {
      fmtTag = view.getUint16(pos + 8, true);
      channels = view.getUint16(pos + 10, true);
      sampleRate = view.getUint32(pos + 12, true);
      bitsPerSample = view.getUint16(pos + 22, true);
    } else if (chunkId === 'data') {
      dataOffset = pos + 8;
      dataSize = Math.min(chunkSize, view.byteLength - dataOffset);
      break;
    }
    pos += 8 + chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || channels < 1) return null;
  if (!((fmtTag === 1 && bitsPerSample === 16) || (fmtTag === 3 && bitsPerSample === 32))) {
    return null;
  }

  const bytesPerSample = bitsPerSample >> 3;
  const frameCount = Math.floor(dataSize / (channels * bytesPerSample));
  if (frameCount <= 0) return null;

  const mono = new Float32Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      const off = dataOffset + (i * channels + c) * bytesPerSample;
      sum +=
        fmtTag === 3
          ? view.getFloat32(off, true)
          : view.getInt16(off, true) / 32768;
    }
    mono[i] = sum / channels;
  }

  const durationSec = frameCount / sampleRate;
  if (sampleRate === TARGET_SAMPLE_RATE) {
    return { samples16k: mono, durationSec };
  }

  const outLen = Math.max(1, Math.round((frameCount * TARGET_SAMPLE_RATE) / sampleRate));
  const out = new Float32Array(outLen);
  const ratio = sampleRate / TARGET_SAMPLE_RATE;
  for (let i = 0; i < outLen; i++) {
    const srcPos = i * ratio;
    const i0 = Math.floor(srcPos);
    const i1 = Math.min(frameCount - 1, i0 + 1);
    const w = srcPos - i0;
    out[i] = mono[i0] * (1 - w) + mono[i1] * w;
  }
  return { samples16k: out, durationSec };
}

/**
 * Giải mã mọi định dạng âm thanh (WAV, MP3, M4A, OGG, WebM) sang Mono 16kHz chuẩn.
 */
export async function decodeAndResampleTo16k(
  arrayBuffer: ArrayBuffer,
): Promise<{
  samples16k: Float32Array;
  durationSec: number;
  peaks: number[];
}> {
  const fastWav = tryDecodeRiffWavTo16k(arrayBuffer);
  if (fastWav) {
    return {
      ...fastWav,
      peaks: computeWaveformPeaks(fastWav.samples16k, 112),
    };
  }

  const Ctx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext })
      .webkitAudioContext;
  const tempCtx = new Ctx();
  try {
    const decoded = await tempCtx.decodeAudioData(arrayBuffer.slice(0));
    const durationSec = decoded.duration;
    const targetLength = Math.max(1, Math.ceil(durationSec * TARGET_SAMPLE_RATE));

    const offline = new OfflineAudioContext(1, targetLength, TARGET_SAMPLE_RATE);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);

    const rendered = await offline.startRendering();
    const samples16k = new Float32Array(rendered.getChannelData(0));
    const peaks = computeWaveformPeaks(samples16k, 112);

    return { samples16k, durationSec, peaks };
  } finally {
    void tempCtx.close().catch(() => undefined);
  }
}

export function downsampleBufferTo16k(
  buffer: Float32Array,
  inputSampleRate: number,
): Float32Array {
  if (inputSampleRate === TARGET_SAMPLE_RATE) {
    return new Float32Array(buffer);
  }
  const ratio = inputSampleRate / TARGET_SAMPLE_RATE;
  const newLength = Math.max(1, Math.round(buffer.length / ratio));
  const result = new Float32Array(newLength);

  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.min(
      buffer.length,
      Math.round((offsetResult + 1) * ratio),
    );
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
      accum += buffer[i];
      count++;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

export function computeRms(samples: Float32Array): number {
  if (samples.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i++) {
    sumSq += samples[i] * samples[i];
  }
  return Math.sqrt(sumSq / samples.length);
}

export function computeWaveformPeaks(
  samples: Float32Array,
  numBars = 112,
): number[] {
  if (samples.length === 0) return Array(numBars).fill(0.08);
  const blockSize = Math.max(1, Math.floor(samples.length / numBars));
  const rawPeaks: number[] = [];
  let globalMax = 0.01;

  for (let i = 0; i < numBars; i++) {
    const start = i * blockSize;
    const end = Math.min(samples.length, start + blockSize);
    let maxVal = 0;
    for (let j = start; j < end; j++) {
      const abs = Math.abs(samples[j]);
      if (abs > maxVal) maxVal = abs;
    }
    rawPeaks.push(maxVal);
    if (maxVal > globalMax) globalMax = maxVal;
  }

  return rawPeaks.map((v) => Math.max(0.08, Math.min(1, v / globalMax)));
}

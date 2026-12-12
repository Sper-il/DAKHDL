export interface ExtractedVideoFrame {
  timeSec: number;
  canvas: HTMLCanvasElement;
}

export interface VideoExtractionResult {
  durationSec: number;
  width: number;
  height: number;
  frames: ExtractedVideoFrame[];
}

/**
 * Tách đều các khung hình đại diện từ một file video ngắn trực tiếp trên trình duyệt.
 */
export async function extractVideoFrames(
  file: File,
  targetFrames = 8,
  onProgress?: (done: number, total: number) => void,
): Promise<VideoExtractionResult> {
  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = objectUrl;

  try {
    await new Promise<void>((resolve, reject) => {
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onErr = () => {
        cleanup();
        reject(new Error('Không thể giải mã luồng hình ảnh của video này.'));
      };
      const cleanup = () => {
        video.removeEventListener('loadeddata', onLoaded);
        video.removeEventListener('error', onErr);
      };
      video.addEventListener('loadeddata', onLoaded);
      video.addEventListener('error', onErr);
    });

    const durationSec = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;

    // Giới hạn độ phân giải canvas để suy luận nhanh nhưng vẫn giữ nét khuôn mặt
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(width, height));
    const cw = Math.max(96, Math.round(width * scale));
    const ch = Math.max(96, Math.round(height * scale));

    const count = durationSec < 0.6 ? 1 : Math.min(targetFrames, Math.max(3, Math.ceil(durationSec * 2)));
    const timestamps: number[] = [];
    if (count === 1) {
      timestamps.push(Math.min(durationSec * 0.5, Math.max(0, durationSec - 0.05)));
    } else {
      const start = Math.min(0.15, durationSec * 0.08);
      const end = Math.max(start, durationSec - Math.min(0.15, durationSec * 0.08));
      for (let i = 0; i < count; i++) {
        timestamps.push(start + ((end - start) * i) / (count - 1));
      }
    }

    const frames: ExtractedVideoFrame[] = [];
    for (let i = 0; i < timestamps.length; i++) {
      const t = timestamps[i];
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(() => {
          cleanup();
          resolve();
        }, 2500);
        const onSeeked = () => {
          cleanup();
          resolve();
        };
        const onErr = () => {
          cleanup();
          reject(new Error('Lỗi tua khung hình video.'));
        };
        const cleanup = () => {
          window.clearTimeout(timer);
          video.removeEventListener('seeked', onSeeked);
          video.removeEventListener('error', onErr);
        };
        video.addEventListener('seeked', onSeeked);
        video.addEventListener('error', onErr);
        video.currentTime = t;
      });

      const canvas = document.createElement('canvas');
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(video, 0, 0, cw, ch);
        frames.push({ timeSec: t, canvas });
      }
      onProgress?.(i + 1, timestamps.length);
    }

    return { durationSec, width: cw, height: ch, frames };
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(objectUrl);
  }
}

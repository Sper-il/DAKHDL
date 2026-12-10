import { useCallback, useEffect, useRef, useState } from 'react';
import { faceEmotionEngine } from '../services/faceEmotionEngine';
import {
  BoundingBox,
  EMOTION_INFO,
  EMOTION_KEYS,
  EmotionProbabilities,
  FacialContours,
  FacialFeatureMetrics,
  Point2D,
  TrackedFace,
} from '../types/emotion';
import {
  computeBoxIoU,
  emaBoundingBox,
  emaProbabilities,
  normalizeProbabilities,
  topEmotion,
} from '../utils/fusionMath';
import { thongDiepLoiThietBi } from '../utils/devicePermissions';
import { extractVideoFrames } from '../utils/videoProcessor';

export interface CameraDeviceOption {
  deviceId: string;
  label: string;
}

export type CameraResolution = '480p' | '720p';

interface InternalTrack {
  id: number;
  targetBox: BoundingBox;
  renderBox: BoundingBox;
  detectorScore: number;
  probabilities: EmotionProbabilities;
  cnnClassName: TrackedFace['cnnClassName'];
  cnnConfidence: number;
  contours?: FacialContours;
  features?: FacialFeatureMetrics;
  lastSeenMs: number;
}

export interface LoadedTestImage {
  url: string;
  title: string;
  isDatasetCrop: boolean;
  naturalW: number;
  naturalH: number;
}

function computeMediaTransform(
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  fit: 'cover' | 'contain',
) {
  const srcAspect = srcW / srcH;
  const dstAspect = dstW / dstH;
  let scale = 1;
  let offsetX = 0;
  let offsetY = 0;

  if (fit === 'cover') {
    if (dstAspect > srcAspect) {
      scale = dstW / srcW;
      offsetY = (dstH - srcH * scale) / 2;
    } else {
      scale = dstH / srcH;
      offsetX = (dstW - srcW * scale) / 2;
    }
  } else {
    if (dstAspect > srcAspect) {
      scale = dstH / srcH;
      offsetX = (dstW - srcW * scale) / 2;
    } else {
      scale = dstW / srcW;
      offsetY = (dstH - srcH * scale) / 2;
    }
  }
  return { scale, offsetX, offsetY };
}

function drawPolyline(
  ctx: CanvasRenderingContext2D,
  pts: Point2D[],
  scale: number,
  offsetX: number,
  offsetY: number,
  containerW: number,
  mirror: boolean,
  strokeStyle: string,
  lineWidth: number,
) {
  if (pts.length < 2) return;
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const rx = pts[i].x * scale + offsetX;
    const ry = pts[i].y * scale + offsetY;
    const x = mirror ? containerW - rx : rx;
    if (i === 0) ctx.moveTo(x, ry);
    else ctx.lineTo(x, ry);
  }
  ctx.stroke();
}

function drawDetectionsToCanvas(
  canvas: HTMLCanvasElement,
  containerW: number,
  containerH: number,
  srcW: number,
  srcH: number,
  items: Array<{
    box: BoundingBox;
    className: TrackedFace['className'];
    confidence: number;
    cnnConfidence: number;
    contours?: FacialContours;
  }>,
  fit: 'cover' | 'contain',
  mirror: boolean,
  showContours: boolean,
) {
  if (containerW <= 0 || containerH <= 0 || srcW <= 0 || srcH <= 0) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const targetW = Math.round(containerW * dpr);
  const targetH = Math.round(containerH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, containerW, containerH);

  const { scale, offsetX, offsetY } = computeMediaTransform(
    srcW,
    srcH,
    containerW,
    containerH,
    fit,
  );

  for (const item of items) {
    const info = EMOTION_INFO[item.className];
    const rawX = item.box.x * scale + offsetX;
    const rawY = item.box.y * scale + offsetY;
    const w = item.box.width * scale;
    const h = item.box.height * scale;
    const x = mirror ? containerW - rawX - w : rawX;
    const y = rawY;

    // 1. Vẽ đường nét giải phẫu 478 điểm: Lông mày, Viền mắt, Sống mũi & Môi/Miệng
    if (showContours && item.contours) {
      const c = item.contours;
      // Lông mày trái & phải (Vàng hổ phách nổi bật sự nhíu/nhướn mày)
      drawPolyline(ctx, c.leftEyebrow, scale, offsetX, offsetY, containerW, mirror, '#fbbf24', 2.2);
      drawPolyline(ctx, c.rightEyebrow, scale, offsetX, offsetY, containerW, mirror, '#fbbf24', 2.2);
      // Viền mắt trái & phải (Xanh ngọc nổi bật độ nheo/mở mắt)
      drawPolyline(ctx, c.leftEye, scale, offsetX, offsetY, containerW, mirror, '#38bdf8', 1.8);
      drawPolyline(ctx, c.rightEye, scale, offsetX, offsetY, containerW, mirror, '#38bdf8', 1.8);
      // Sống mũi & cánh mũi
      drawPolyline(ctx, c.noseBridge, scale, offsetX, offsetY, containerW, mirror, 'rgba(148, 163, 184, 0.72)', 1.4);
      // Môi ngoài & lòng miệng trong (Hồng san hô theo dõi nụ cười, trễ môi, mở hàm)
      drawPolyline(ctx, c.outerLips, scale, offsetX, offsetY, containerW, mirror, '#fb7185', 2.0);
      drawPolyline(ctx, c.innerLips, scale, offsetX, offsetY, containerW, mirror, '#fda4af', 1.4);
    }

    // 2. Viền khung Bounding Box bán trong suốt
    ctx.strokeStyle = `${info.hex}cc`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 10);
    ctx.stroke();

    // 3. Bốn góc nhấn nổi bật chuẩn AI Vision
    const corner = Math.max(10, Math.min(22, w * 0.22, h * 0.22));
    ctx.strokeStyle = info.hex;
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x, y + corner);
    ctx.lineTo(x, y);
    ctx.lineTo(x + corner, y);

    ctx.moveTo(x + w - corner, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + corner);

    ctx.moveTo(x, y + h - corner);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x + corner, y + h);

    ctx.moveTo(x + w - corner, y + h);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w, y + h - corner);
    ctx.stroke();

    // 4. Nhãn ClassName + CNN Confidence % luôn sắc nét
    const confPct = `${(item.confidence * 100).toFixed(1)}%`;
    const title = `${info.labelVi} (${info.labelEn}) • CNN ${confPct}`;
    ctx.font = '700 12.5px Inter, system-ui, sans-serif';
    const textW = ctx.measureText(title).width;
    const pillW = Math.min(containerW - 8, textW + 18);
    const pillH = 27;
    const pillX = Math.max(4, Math.min(x, containerW - pillW - 4));
    const pillY = y - pillH - 6 >= 4 ? y - pillH - 6 : Math.min(containerH - pillH - 4, y + 6);

    ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
    ctx.beginPath();
    ctx.roundRect(pillX, pillY, pillW, pillH, 7);
    ctx.fill();

    ctx.strokeStyle = info.hex;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.fillText(title, pillX + 9, pillY + 17.5, pillW - 14);
  }
}

export function useFaceEmotion() {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const renderRafRef = useRef<number | null>(null);
  const loadedImgElRef = useRef<HTMLImageElement | null>(null);
  const liveVideoSnapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const liveVideoBusyRef = useRef<boolean>(false);
  const videoSummaryRef = useRef<{
    testImage: LoadedTestImage;
    face: TrackedFace;
    repImg: HTMLImageElement;
  } | null>(null);

  const tracksRef = useRef<InternalTrack[]>([]);
  const nextTrackIdRef = useRef<number>(1);
  const isInferringRef = useRef<boolean>(false);
  const lastInferStartRef = useRef<number>(0);

  const [modelStatus, setModelStatus] = useState<'loading' | 'ready' | 'error'>(
    'loading',
  );
  const [showContours, setShowContours] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [isCameraOn, setIsCameraOn] = useState(false);
  const [testImage, setTestImage] = useState<LoadedTestImage | null>(null);
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('user');
  const [resolution, setResolution] = useState<CameraResolution>('480p');
  const [mirror, setMirror] = useState(true);
  const [inferIntervalMs, setInferIntervalMs] = useState(85);
  const [emaAlpha, setEmaAlpha] = useState(0.42);

  const [devices, setDevices] = useState<CameraDeviceOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [videoFps, setVideoFps] = useState<number>(0);
  const [aiLatencyMs, setAiLatencyMs] = useState<number>(0);
  const [faces, setFaces] = useState<TrackedFace[]>([]);

  useEffect(() => {
    let cancelled = false;
    faceEmotionEngine
      .init()
      .then(() => {
        if (!cancelled) setModelStatus('ready');
      })
      .catch((err) => {
        if (!cancelled) {
          setModelStatus('error');
          setError(
            `Không thể khởi tạo mô hình FaceCNN: ${
              err instanceof Error ? err.message : String(err)
            }`,
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const enumerateCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const cams = all
        .filter((d) => d.kind === 'videoinput')
        .map((d, i) => ({
          deviceId: d.deviceId,
          label: d.label || `Camera ${i + 1}`,
        }));
      setDevices(cams);
    } catch {
      // ignore
    }
  }, []);

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (renderRafRef.current !== null) {
      cancelAnimationFrame(renderRafRef.current);
      renderRafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    tracksRef.current = [];
    setIsCameraOn(false);
    setVideoFps(0);
    if (!testImage) {
      clearCanvas();
      setFaces([]);
      setAiLatencyMs(0);
    }
  }, [clearCanvas, testImage]);

  const clearTestImage = useCallback(() => {
    setTestImage((prev) => {
      if (prev?.url.startsWith('blob:')) {
        URL.revokeObjectURL(prev.url);
      }
      return null;
    });
    loadedImgElRef.current = null;
    videoSummaryRef.current = null;
    if (!isCameraOn) {
      clearCanvas();
      setFaces([]);
    }
  }, [clearCanvas, isCameraOn]);

  const startCamera = useCallback(
    async (opts?: {
      deviceId?: string;
      facing?: 'user' | 'environment';
      res?: CameraResolution;
    }) => {
      setError(null);
      clearTestImage();

      if (!navigator.mediaDevices?.getUserMedia) {
        setError(thongDiepLoiThietBi('Camera'));
        return;
      }

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }

      const useDeviceId = opts?.deviceId ?? selectedDeviceId;
      const useFacing = opts?.facing ?? facingMode;
      const useRes = opts?.res ?? resolution;

      const idealW = useRes === '720p' ? 1280 : 640;
      const idealH = useRes === '720p' ? 720 : 480;

      const videoConstraints: MediaTrackConstraints = useDeviceId
        ? {
            deviceId: { exact: useDeviceId },
            width: { ideal: idealW },
            height: { ideal: idealH },
            frameRate: { ideal: 30 },
          }
        : {
            facingMode: { ideal: useFacing },
            width: { ideal: idealW },
            height: { ideal: idealH },
            frameRate: { ideal: 30 },
          };

      try {
        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: videoConstraints,
            audio: false,
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({
            video: useFacing ? { facingMode: useFacing } : true,
            audio: false,
          });
        }

        streamRef.current = stream;
        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          try {
            await video.play();
          } catch (playErr) {
            const errName = (playErr as { name?: string } | null)?.name;
            if (errName !== 'AbortError') {
              throw playErr;
            }
          }
        }
        tracksRef.current = [];
        setIsCameraOn(true);
        await enumerateCameras();
      } catch (err) {
        setError(thongDiepLoiThietBi('Camera', err));
        setIsCameraOn(false);
      }
    },
    [clearTestImage, enumerateCameras, facingMode, resolution, selectedDeviceId],
  );

  const inspectImageSource = useCallback(
    async (url: string, title: string, isDatasetCrop = false) => {
      setError(null);
      if (isCameraOn) {
        stopCamera();
      }

      try {
        await faceEmotionEngine.init();
        const img = new Image();
        img.crossOrigin = 'anonymous';
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error(`Không đọc được ảnh ${title}`));
          img.src = url;
        });

        loadedImgElRef.current = img;
        setTestImage((prev) => {
          if (prev?.url && prev.url !== url && prev.url.startsWith('blob:')) {
            URL.revokeObjectURL(prev.url);
          }
          return {
            url,
            title,
            isDatasetCrop,
            naturalW: img.naturalWidth,
            naturalH: img.naturalHeight,
          };
        });

        const t0 = performance.now();
        const dets = await faceEmotionEngine.analyzeStaticImage(img, isDatasetCrop);
        setAiLatencyMs(Math.max(1, Math.round(performance.now() - t0)));

        const mapped: TrackedFace[] = dets.map((d, idx) => ({
          id: idx + 1,
          bbox: d.bbox,
          detectorScore: d.detectorScore,
          probabilities: d.probabilities,
          className: d.className,
          confidence: d.confidence,
          cnnClassName: d.cnnClassName,
          cnnConfidence: d.cnnConfidence,
          contours: d.contours,
          features: d.features,
        }));
        setFaces(mapped);
      } catch (err) {
        setError(
          `Lỗi phân tích ảnh: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    },
    [isCameraOn, stopCamera],
  );

  const analyzeVideoFile = useCallback(
    async (
      file: File,
      onProgress?: (msg: string) => void,
    ): Promise<{ framesTotal: number; framesWithFace: number; durationSec: number }> => {
      setError(null);
      if (isCameraOn) {
        stopCamera();
      }

      try {
        await faceEmotionEngine.init();
        onProgress?.('Đang tách khung hình từ video...');
        const extracted = await extractVideoFrames(file, 8, (done, total) => {
          onProgress?.(`Đang tách khung hình (${done}/${total})...`);
        });

        const t0 = performance.now();
        const detectedFrames: Array<{
          canvas: HTMLCanvasElement;
          det: Awaited<ReturnType<typeof faceEmotionEngine.analyzeStaticImage>>[number];
        }> = [];

        for (let i = 0; i < extracted.frames.length; i++) {
          onProgress?.(`Đang nhận diện khuôn mặt (${i + 1}/${extracted.frames.length})...`);
          const frame = extracted.frames[i];
          const dets = await faceEmotionEngine.analyzeStaticImage(frame.canvas, false);
          if (dets.length > 0) {
            detectedFrames.push({ canvas: frame.canvas, det: dets[0] });
          }
        }

        setAiLatencyMs(Math.max(1, Math.round(performance.now() - t0)));

        if (detectedFrames.length === 0) {
          setFaces([]);
          setError('Không tìm thấy khuôn mặt rõ ràng trong video.');
          return {
            framesTotal: extracted.frames.length,
            framesWithFace: 0,
            durationSec: extracted.durationSec,
          };
        }

        const withLandmarks = detectedFrames.filter((x) => Boolean(x.det.contours));
        const pool = withLandmarks.length > 0 ? withLandmarks : detectedFrames;

        const sumProbs = {} as Record<(typeof EMOTION_KEYS)[number], number>;
        for (const k of EMOTION_KEYS) sumProbs[k] = 0;
        for (const item of pool) {
          for (const k of EMOTION_KEYS) {
            sumProbs[k] += item.det.probabilities[k];
          }
        }
        const avgProbs = normalizeProbabilities(sumProbs);
        const avgTop = topEmotion(avgProbs);

        const rep = [...pool].sort((a, b) => b.det.confidence - a.det.confidence)[0];
        const dataUrl = rep.canvas.toDataURL('image/jpeg', 0.92);
        const repImg = new Image();
        await new Promise<void>((resolve, reject) => {
          repImg.onload = () => resolve();
          repImg.onerror = () => reject(new Error('Không thể tạo ảnh xem trước từ video.'));
          repImg.src = dataUrl;
        });

        const nextTestImage: LoadedTestImage = {
          url: dataUrl,
          title: `Tổng kết Video: ${file.name} (${pool.length}/${extracted.frames.length} frame)`,
          isDatasetCrop: false,
          naturalW: repImg.naturalWidth,
          naturalH: repImg.naturalHeight,
        };
        const summaryFace: TrackedFace = {
          id: 1,
          bbox: rep.det.bbox,
          detectorScore: rep.det.detectorScore,
          probabilities: avgProbs,
          className: avgTop.className,
          confidence: avgTop.confidence,
          cnnClassName: rep.det.cnnClassName,
          cnnConfidence: rep.det.cnnConfidence,
          contours: rep.det.contours,
          features: rep.det.features,
        };

        videoSummaryRef.current = {
          testImage: nextTestImage,
          face: summaryFace,
          repImg,
        };

        loadedImgElRef.current = repImg;
        setTestImage((prev) => {
          if (prev?.url && prev.url.startsWith('blob:')) {
            URL.revokeObjectURL(prev.url);
          }
          return nextTestImage;
        });

        setFaces([summaryFace]);

        return {
          framesTotal: extracted.frames.length,
          framesWithFace: pool.length,
          durationSec: extracted.durationSec,
        };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setError(`Lỗi phân tích video (Khuôn mặt): ${msg}`);
        throw err;
      }
    },
    [isCameraOn, stopCamera],
  );

  const analyzeLiveVideoElement = useCallback(
    async (videoEl: HTMLVideoElement) => {
      if (liveVideoBusyRef.current) return;
      const vw = videoEl.videoWidth;
      const vh = videoEl.videoHeight;
      if (vw === 0 || vh === 0) return;

      liveVideoBusyRef.current = true;
      try {
        await faceEmotionEngine.init();
        const maxDim = 640;
        const scale = Math.min(1, maxDim / Math.max(vw, vh));
        const cw = Math.max(96, Math.round(vw * scale));
        const ch = Math.max(96, Math.round(vh * scale));

        if (!liveVideoSnapCanvasRef.current) {
          liveVideoSnapCanvasRef.current = document.createElement('canvas');
        }
        const canvas = liveVideoSnapCanvasRef.current;
        canvas.width = cw;
        canvas.height = ch;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(videoEl, 0, 0, cw, ch);

        const t0 = performance.now();
        const dets = await faceEmotionEngine.analyzeStaticImage(canvas, false);
        setAiLatencyMs(Math.max(1, Math.round(performance.now() - t0)));

        const dataUrl = canvas.toDataURL('image/jpeg', 0.85);
        setTestImage((prev) => {
          if (prev?.url && prev.url.startsWith('blob:')) {
            URL.revokeObjectURL(prev.url);
          }
          return {
            url: dataUrl,
            title: `Video (${videoEl.currentTime.toFixed(1)}s)`,
            isDatasetCrop: false,
            naturalW: cw,
            naturalH: ch,
          };
        });

        const mapped: TrackedFace[] = dets.map((d, idx) => ({
          id: idx + 1,
          bbox: d.bbox,
          detectorScore: d.detectorScore,
          probabilities: d.probabilities,
          className: d.className,
          confidence: d.confidence,
          cnnClassName: d.cnnClassName,
          cnnConfidence: d.cnnConfidence,
          contours: d.contours,
          features: d.features,
        }));
        setFaces(mapped);
      } catch {
        // Bỏ qua lỗi frame đơn lẻ khi đang tua nhanh
      } finally {
        liveVideoBusyRef.current = false;
      }
    },
    [],
  );

  useEffect(() => {
    if (!testImage || isCameraOn) return;
    const viewport = viewportRef.current;
    const canvas = canvasRef.current;
    if (!viewport || !canvas) return;

    const paint = () => {
      drawDetectionsToCanvas(
        canvas,
        viewport.clientWidth,
        viewport.clientHeight,
        testImage.naturalW,
        testImage.naturalH,
        faces.map((f) => ({
          box: f.bbox,
          className: f.className,
          confidence: f.confidence,
          cnnConfidence: f.cnnConfidence,
          contours: f.contours,
        })),
        'contain',
        false,
        showContours,
      );
    };

    paint();
    const ro = new ResizeObserver(paint);
    ro.observe(viewport);
    window.addEventListener('resize', paint);
    window.addEventListener('orientationchange', paint);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', paint);
      window.removeEventListener('orientationchange', paint);
    };
  }, [faces, isCameraOn, showContours, testImage]);

  const switchFacingMode = useCallback(async () => {
    const next = facingMode === 'user' ? 'environment' : 'user';
    setFacingMode(next);
    setSelectedDeviceId('');
    setMirror(next === 'user');
    if (isCameraOn) {
      await startCamera({ deviceId: '', facing: next });
    }
  }, [facingMode, isCameraOn, startCamera]);

  const changeDevice = useCallback(
    async (deviceId: string) => {
      setSelectedDeviceId(deviceId);
      if (isCameraOn) {
        await startCamera({ deviceId });
      }
    },
    [isCameraOn, startCamera],
  );

  const changeResolution = useCallback(
    async (res: CameraResolution) => {
      setResolution(res);
      if (!isCameraOn) return;

      const track = streamRef.current?.getVideoTracks()[0];
      const idealW = res === '720p' ? 1280 : 640;
      const idealH = res === '720p' ? 720 : 480;
      if (track?.applyConstraints) {
        try {
          await track.applyConstraints({
            width: { ideal: idealW },
            height: { ideal: idealH },
          });
        } catch {
          // ignore
        }
      }
    },
    [isCameraOn],
  );

  useEffect(() => {
    if (!isCameraOn || modelStatus !== 'ready') return;

    let active = true;
    let frames = 0;
    let fpsMark = performance.now();

    const runAiStep = async (video: HTMLVideoElement, now: number) => {
      isInferringRef.current = true;
      const t0 = performance.now();
      try {
        const rawDetections = await faceEmotionEngine.detectVideoFrame(video, 3);
        const dt = Math.max(1, Math.round(performance.now() - t0));
        if (!active) return;
        setAiLatencyMs(dt);

        const prevTracks = tracksRef.current;
        const usedPrev = new Set<number>();
        const updatedTracks: InternalTrack[] = [];

        for (const det of rawDetections) {
          let bestMatch: InternalTrack | null = null;
          let bestIoU = 0.2;

          for (const tr of prevTracks) {
            if (usedPrev.has(tr.id)) continue;
            const iou = computeBoxIoU(tr.targetBox, det.bbox);
            if (iou > bestIoU) {
              bestIoU = iou;
              bestMatch = tr;
            }
          }

          if (bestMatch) {
            usedPrev.add(bestMatch.id);
            updatedTracks.push({
              id: bestMatch.id,
              targetBox: emaBoundingBox(bestMatch.targetBox, det.bbox, 0.55),
              renderBox: bestMatch.renderBox,
              detectorScore: det.detectorScore,
              probabilities: emaProbabilities(
                bestMatch.probabilities,
                det.probabilities,
                emaAlpha,
              ),
              cnnClassName: det.cnnClassName,
              cnnConfidence: det.cnnConfidence,
              contours: det.contours,
              features: det.features,
              lastSeenMs: now,
            });
          } else {
            const newId = nextTrackIdRef.current++;
            updatedTracks.push({
              id: newId,
              targetBox: det.bbox,
              renderBox: det.bbox,
              detectorScore: det.detectorScore,
              probabilities: det.probabilities,
              cnnClassName: det.cnnClassName,
              cnnConfidence: det.cnnConfidence,
              contours: det.contours,
              features: det.features,
              lastSeenMs: now,
            });
          }
        }

        for (const tr of prevTracks) {
          if (!usedPrev.has(tr.id) && now - tr.lastSeenMs < 350) {
            updatedTracks.push(tr);
          }
        }

        tracksRef.current = updatedTracks;
        setFaces(
          updatedTracks.map((tr) => ({
            id: tr.id,
            bbox: tr.targetBox,
            detectorScore: tr.detectorScore,
            probabilities: tr.probabilities,
            cnnClassName: tr.cnnClassName,
            cnnConfidence: tr.cnnConfidence,
            contours: tr.contours,
            features: tr.features,
            ...topEmotion(tr.probabilities),
          })),
        );
      } catch {
        // ignore transient camera frame errors
      } finally {
        isInferringRef.current = false;
      }
    };

    const paintLiveOverlay = () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const viewport = viewportRef.current;
      if (!video || !canvas || !viewport) return;
      const cw = viewport.clientWidth;
      const ch = viewport.clientHeight;
      if (cw <= 0 || ch <= 0) return;

      if (video.readyState >= 2 && video.videoWidth > 0) {
        const drawItems = tracksRef.current.map((tr) => {
          tr.renderBox = emaBoundingBox(tr.renderBox, tr.targetBox, 0.42);
          return {
            box: tr.renderBox,
            cnnConfidence: tr.cnnConfidence,
            contours: tr.contours,
            ...topEmotion(tr.probabilities),
          };
        });
        drawDetectionsToCanvas(
          canvas,
          cw,
          ch,
          video.videoWidth,
          video.videoHeight,
          drawItems,
          'cover',
          mirror,
          showContours,
        );
      } else {
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
    };

    const renderFrame = (now: number) => {
      if (!active) return;
      const video = videoRef.current;

      frames++;
      if (now - fpsMark >= 1000) {
        setVideoFps(Math.round((frames * 1000) / (now - fpsMark)));
        frames = 0;
        fpsMark = now;
      }

      if (
        video &&
        !document.hidden &&
        video.readyState >= 2 &&
        video.videoWidth > 0
      ) {
        if (
          !isInferringRef.current &&
          now - lastInferStartRef.current >= inferIntervalMs
        ) {
          lastInferStartRef.current = now;
          void runAiStep(video, now);
        }
      }
      paintLiveOverlay();

      renderRafRef.current = requestAnimationFrame(renderFrame);
    };

    const ro = new ResizeObserver(paintLiveOverlay);
    if (viewportRef.current) {
      ro.observe(viewportRef.current);
    }
    window.addEventListener('resize', paintLiveOverlay);
    window.addEventListener('orientationchange', paintLiveOverlay);

    renderRafRef.current = requestAnimationFrame(renderFrame);
    return () => {
      active = false;
      ro.disconnect();
      window.removeEventListener('resize', paintLiveOverlay);
      window.removeEventListener('orientationchange', paintLiveOverlay);
      if (renderRafRef.current !== null) {
        cancelAnimationFrame(renderRafRef.current);
        renderRafRef.current = null;
      }
    };
  }, [emaAlpha, inferIntervalMs, isCameraOn, mirror, modelStatus, showContours]);

  const restoreVideoSummary = useCallback(() => {
    const snap = videoSummaryRef.current;
    if (!snap) return;
    loadedImgElRef.current = snap.repImg;
    setTestImage(snap.testImage);
    setFaces([snap.face]);
  }, []);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  return {
    viewportRef,
    videoRef,
    canvasRef,
    modelStatus,
    showContours,
    setShowContours,
    error,
    isCameraOn,
    testImage,
    facingMode,
    resolution,
    mirror,
    setMirror,
    inferIntervalMs,
    setInferIntervalMs,
    emaAlpha,
    setEmaAlpha,
    devices,
    selectedDeviceId,
    videoFps,
    aiLatencyMs,
    faces,
    primaryFace: faces[0] ?? null,
    faceActive: (isCameraOn || Boolean(testImage)) && faces.length > 0,
    startCamera,
    stopCamera,
    inspectImageSource,
    analyzeVideoFile,
    analyzeLiveVideoElement,
    restoreVideoSummary,
    clearTestImage,
    switchFacingMode,
    changeDevice,
    changeResolution,
  };
}

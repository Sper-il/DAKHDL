import React, { useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  CheckCircle2,
  Eye,
  FlipHorizontal2,
  ImagePlus,
  Loader2,
  RefreshCw,
  ScanFace,
  Settings2,
  Sparkles,
  X,
} from 'lucide-react';
import {
  CameraDeviceOption,
  CameraResolution,
  LoadedTestImage,
} from '../hooks/useFaceEmotion';
import {
  DemoSampleItem,
  EMOTION_INFO,
  TrackedFace,
} from '../types/emotion';

interface FaceScannerCardProps {
  viewportRef: React.RefObject<HTMLDivElement>;
  videoRef: React.RefObject<HTMLVideoElement>;
  canvasRef: React.RefObject<HTMLCanvasElement>;
  modelStatus: 'loading' | 'ready' | 'error';
  showContours: boolean;
  setShowContours: (v: boolean) => void;
  error: string | null;
  isCameraOn: boolean;
  testImage: LoadedTestImage | null;
  facingMode: 'user' | 'environment';
  resolution: CameraResolution;
  mirror: boolean;
  setMirror: (v: boolean) => void;
  inferIntervalMs: number;
  setInferIntervalMs: (ms: number) => void;
  emaAlpha: number;
  setEmaAlpha: (a: number) => void;
  devices: CameraDeviceOption[];
  selectedDeviceId: string;
  videoFps: number;
  aiLatencyMs: number;
  faces: TrackedFace[];
  demoFaces: DemoSampleItem[];
  onStartCamera: () => void;
  onStopCamera: () => void;
  onInspectImage: (url: string, title: string, isDatasetCrop?: boolean) => void;
  onClearTestImage: () => void;
  onSwitchFacingMode: () => void;
  onChangeDevice: (id: string) => void;
  onChangeResolution: (res: CameraResolution) => void;
}

export const FaceScannerCard: React.FC<FaceScannerCardProps> = ({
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
  demoFaces,
  onStartCamera,
  onStopCamera,
  onInspectImage,
  onClearTestImage,
  onSwitchFacingMode,
  onChangeDevice,
  onChangeResolution,
}) => {
  const [showTuning, setShowTuning] = useState(false);
  const [isDraggingImage, setIsDraggingImage] = useState(false);
  const photoInputRef = useRef<HTMLInputElement | null>(null);
  const primary = faces[0] ?? null;
  const primaryInfo = primary ? EMOTION_INFO[primary.className] : null;
  const feat = primary?.features;

  const extractDroppedImageSrc = (dt: DataTransfer): string | null => {
    const html = dt.getData('text/html');
    if (html) {
      const match = html.match(/<img[^>]+src=["']([^"']+)["']/i);
      if (match?.[1]) {
        return match[1].replace(/&amp;/g, '&');
      }
    }
    const uriList = dt.getData('text/uri-list') || dt.getData('text/plain');
    if (uriList) {
      const line = uriList
        .split(/\r?\n/)
        .map((s) => s.trim())
        .find((s) => s && !s.startsWith('#'));
      if (
        line &&
        (line.startsWith('http://') ||
          line.startsWith('https://') ||
          line.startsWith('data:image/') ||
          line.startsWith('blob:'))
      ) {
        return line;
      }
    }
    return null;
  };

  const handleViewportDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingImage(false);

    const file = Array.from(e.dataTransfer.files ?? []).find((f) =>
      f.type.startsWith('image/'),
    );
    if (file) {
      const blobUrl = URL.createObjectURL(file);
      onInspectImage(blobUrl, file.name, false);
      return;
    }

    const src = extractDroppedImageSrc(e.dataTransfer);
    if (!src) return;
    if (src.startsWith('data:') || src.startsWith('blob:')) {
      onInspectImage(src, 'Ảnh kéo thả', false);
      return;
    }
    if (src.startsWith('http://') || src.startsWith('https://')) {
      const proxied = `/api/image-proxy?url=${encodeURIComponent(src)}`;
      onInspectImage(proxied, 'Ảnh kéo thả từ web', false);
    }
  };

  const handlePhotoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const blobUrl = URL.createObjectURL(file);
      onInspectImage(blobUrl, file.name, false);
    }
    e.target.value = '';
  };

  return (
    <section className="flex flex-col rounded-2xl border border-slate-800/90 bg-slate-900/75 p-3.5 shadow-xl backdrop-blur-sm sm:p-5">
      {/* Header */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-500/15 text-indigo-400 ring-1 ring-indigo-500/30">
            <ScanFace className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-sm font-bold text-white sm:text-base">
              Mô hình Khuôn mặt FaceCNN (BBox + Đường nét + Confidence)
            </h2>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {modelStatus === 'loading' && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-xs font-medium text-amber-300">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Đang nạp FaceCNN...
            </span>
          )}
          {modelStatus === 'ready' && !isCameraOn && !testImage && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              FaceCNN Sẵn sàng
            </span>
          )}
          {(isCameraOn || testImage) && (
            <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-xs font-semibold text-indigo-300">
              {isCameraOn ? `${videoFps} FPS • ` : ''}CNN {aiLatencyMs}ms •{' '}
              {faces.length} mặt
            </span>
          )}
        </div>
      </div>

      {/* Thanh trạng thái Quét Đường Nét Giải Phẫu */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span className="inline-flex items-center gap-1.5 font-semibold text-indigo-300">
            <Sparkles className="h-3.5 w-3.5" />
            Quét chi tiết bộ phận:
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            Lông mày
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            Độ nheo mắt
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-rose-400" />
            Chuyển động miệng
          </span>
        </div>

        <button
          type="button"
          data-testid="btn-toggle-contours"
          onClick={() => setShowContours(!showContours)}
          className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
            showContours
              ? 'border-indigo-500/40 bg-indigo-600 text-white shadow'
              : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200'
          }`}
        >
          <Eye className="h-3.5 w-3.5" />
          {showContours ? 'Đang hiện lưới nét mặt' : 'Ẩn lưới nét mặt'}
        </button>
      </div>

      {/* Viewport (hỗ trợ kéo thả ảnh từ máy hoặc từ tab trình duyệt khác) */}
      <div
        ref={viewportRef}
        onDragEnter={(e) => {
          e.preventDefault();
          setIsDraggingImage(true);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          e.dataTransfer.dropEffect = 'copy';
          if (!isDraggingImage) setIsDraggingImage(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node)) {
            setIsDraggingImage(false);
          }
        }}
        onDrop={handleViewportDrop}
        className={`relative aspect-[4/5] w-full overflow-hidden rounded-xl border bg-slate-950 transition sm:aspect-[4/3] lg:aspect-video ${
          isDraggingImage
            ? 'border-2 border-dashed border-indigo-400 ring-2 ring-indigo-500/30'
            : 'border-slate-800'
        }`}
      >
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className={`h-full w-full object-cover transition-opacity duration-200 ${
            mirror ? '-scale-x-100' : ''
          } ${isCameraOn ? 'opacity-100' : 'opacity-0'}`}
        />

        {testImage && !isCameraOn && (
          <img
            src={testImage.url}
            alt={testImage.title}
            className="absolute inset-0 h-full w-full object-contain"
          />
        )}

        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full"
        />

        {testImage && !isCameraOn && (
          <button
            type="button"
            onClick={onClearTestImage}
            className="absolute right-3 top-3 inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950/85 px-2.5 py-1.5 text-xs font-medium text-slate-200 backdrop-blur hover:bg-slate-800"
          >
            <X className="h-3.5 w-3.5" />
            Đóng ảnh mẫu
          </button>
        )}

        {!isCameraOn && !testImage && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-5 text-center">
            <div className="flex h-15 w-15 items-center justify-center rounded-2xl bg-slate-900 text-indigo-400 ring-1 ring-slate-800">
              <Camera className="h-7 w-7" />
            </div>
            <div>
              <p className="text-sm font-semibold text-slate-100">
                Quét Khuôn mặt 478 Điểm & Phân loại Biểu cảm FaceCNN
              </p>
              <p className="mt-1 max-w-sm text-xs text-slate-400">
                Bắt khung Bounding Box, căn chỉnh góc nghiêng đầu và theo dõi trực tiếp lông mày, mắt, miệng.
              </p>
            </div>
            <button
              type="button"
              onClick={onStartCamera}
              disabled={modelStatus !== 'ready'}
              className="inline-flex min-h-[42px] items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition hover:bg-indigo-500 disabled:opacity-50"
            >
              <Camera className="h-4 w-4" />
              {modelStatus === 'ready' ? 'Bật Camera Ngay' : 'Đang nạp FaceCNN...'}
            </button>
            <p className="text-[11px] text-slate-400">
              Hoặc kéo thả trực tiếp ảnh từ máy / từ Google Images vào khung này
            </p>
          </div>
        )}

        {isDraggingImage && (
          <div className="pointer-events-none absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-indigo-950/75 backdrop-blur-xs">
            <ImagePlus className="h-10 w-10 text-indigo-300" />
            <p className="text-sm font-semibold text-white">
              Thả ảnh vào đây để nhận diện cảm xúc
            </p>
          </div>
        )}
      </div>

      {/* Readout chính: Bounding Box + Class Name + CNN Confidence */}
      {primary && primaryInfo && (
        <div
          data-testid="face-cnn-readout"
          className="mt-3 flex flex-col gap-2.5 rounded-xl border border-indigo-500/30 bg-slate-950/90 p-3 text-xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <span className="text-2xl leading-none">{primaryInfo.emoji}</span>
              <div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="font-bold text-white">
                    Class: {primaryInfo.labelVi} ({primaryInfo.labelEn})
                  </span>
                  <span className="rounded-md bg-indigo-500/20 px-2 py-0.5 font-mono font-bold text-indigo-300">
                    CNN Confidence: {(primary.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                  BBox: [x={Math.round(primary.bbox.x)}, y=
                  {Math.round(primary.bbox.y)}, w={Math.round(primary.bbox.width)}
                  , h={Math.round(primary.bbox.height)}]
                  {feat && (
                    <span className="ml-2 text-slate-300">
                      • Góc nghiêng mặt: {feat.headRollDeg > 0 ? `+${feat.headRollDeg}°` : `${feat.headRollDeg}°`}
                    </span>
                  )}
                </p>
              </div>
            </div>
          </div>

          {/* Bảng phân tích cử động từng bộ phận khuôn mặt */}
          {feat && (
            <div
              data-testid="face-feature-metrics"
              className="grid grid-cols-1 gap-2 border-t border-slate-800/90 pt-2.5 sm:grid-cols-3"
            >
              {/* 1. Lông mày */}
              <div className="rounded-lg border border-slate-800/90 bg-slate-900/70 p-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-amber-300">Lông mày</span>
                  <span className="font-mono text-[10px] text-slate-400">
                    Nhíu {Math.round(feat.browFurrow * 100)}% • Nhướn {Math.round(feat.browRaise * 100)}%
                  </span>
                </div>
                <p className="mt-0.5 truncate text-[11px] font-medium text-slate-100">
                  {feat.browStateVi}
                </p>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-amber-400 transition-all duration-150"
                    style={{
                      width: `${Math.round(Math.max(feat.browFurrow, feat.browRaise) * 100)}%`,
                    }}
                  />
                </div>
              </div>

              {/* 2. Đôi mắt */}
              <div className="rounded-lg border border-slate-800/90 bg-slate-900/70 p-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-sky-300">Đôi mắt</span>
                  <span className="font-mono text-[10px] text-slate-400">
                    Nheo {Math.round(feat.eyeSquint * 100)}% • Mở {Math.round(feat.eyeAperture * 100)}%
                  </span>
                </div>
                <p className="mt-0.5 truncate text-[11px] font-medium text-slate-100">
                  {feat.eyeStateVi}
                </p>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-sky-400 transition-all duration-150"
                    style={{
                      width: `${Math.round(Math.max(feat.eyeSquint, feat.eyeAperture) * 100)}%`,
                    }}
                  />
                </div>
              </div>

              {/* 3. Khuôn miệng */}
              <div className="rounded-lg border border-slate-800/90 bg-slate-900/70 p-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-rose-300">Khuôn miệng</span>
                  <span className="font-mono text-[10px] text-slate-400">
                    Cười {Math.round(feat.mouthSmile * 100)}% • Mở {Math.round(feat.jawOpen * 100)}%
                  </span>
                </div>
                <p className="mt-0.5 truncate text-[11px] font-medium text-slate-100">
                  {feat.mouthStateVi}
                </p>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-rose-400 transition-all duration-150"
                    style={{
                      width: `${Math.round(
                        Math.max(feat.mouthSmile, feat.jawOpen, feat.mouthFrown, feat.lipAsymmetry) * 100,
                      )}%`,
                    }}
                  />
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {error && (
        <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-300">
          {error}
        </div>
      )}

      {/* Điều khiển Camera */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={photoInputRef}
            type="file"
            accept="image/*"
            onChange={handlePhotoUpload}
            className="hidden"
          />

          {isCameraOn ? (
            <button
              type="button"
              data-testid="btn-stop-camera"
              onClick={onStopCamera}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-red-500/30 bg-red-500/15 px-3.5 py-2 text-xs font-semibold text-red-300 transition hover:bg-red-500/25"
            >
              <CameraOff className="h-4 w-4" />
              Tắt Camera
            </button>
          ) : (
            <button
              type="button"
              data-testid="btn-start-camera"
              onClick={onStartCamera}
              disabled={modelStatus !== 'ready'}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              <Camera className="h-4 w-4" />
              Bật Camera
            </button>
          )}

          <button
            type="button"
            data-testid="btn-switch-facing"
            onClick={onSwitchFacingMode}
            className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            {facingMode === 'user' ? 'Cam Trước' : 'Cam Sau'}
          </button>

          <button
            type="button"
            data-testid="btn-toggle-mirror"
            onClick={() => setMirror(!mirror)}
            className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition ${
              mirror
                ? 'border-indigo-500/40 bg-indigo-500/15 text-indigo-300'
                : 'border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700'
            }`}
          >
            <FlipHorizontal2 className="h-3.5 w-3.5" />
            Lật gương
          </button>

          <button
            type="button"
            onClick={() => photoInputRef.current?.click()}
            className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            <ImagePlus className="h-3.5 w-3.5 text-indigo-400" />
            Ảnh tải lên
          </button>

          <button
            type="button"
            data-testid="btn-toggle-res"
            onClick={() =>
              onChangeResolution(resolution === '480p' ? '720p' : '480p')
            }
            className="min-h-[38px] rounded-xl border border-slate-700 bg-slate-800/80 px-2.5 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-700"
          >
            {resolution}
          </button>

          <button
            type="button"
            onClick={() => setShowTuning(!showTuning)}
            className={`inline-flex min-h-[38px] items-center rounded-xl border px-2.5 py-2 text-xs transition ${
              showTuning
                ? 'border-indigo-500/40 bg-indigo-500/15 text-indigo-300'
                : 'border-slate-700 bg-slate-800/80 text-slate-400 hover:text-slate-200'
            }`}
            title="Tùy chỉnh chu kỳ AI & làm mượt EMA"
          >
            <Settings2 className="h-3.5 w-3.5" />
          </button>
        </div>

        {devices.length > 1 && (
          <select
            value={selectedDeviceId}
            onChange={(e) => onChangeDevice(e.target.value)}
            className="min-h-[38px] max-w-[200px] truncate rounded-xl border border-slate-700 bg-slate-800 px-2.5 py-2 text-xs text-slate-200 outline-none focus:border-indigo-500"
          >
            <option value="">Tự động theo Cam Trước/Sau</option>
            {devices.map((d) => (
              <option key={d.deviceId} value={d.deviceId}>
                {d.label}
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Khay mẫu ảnh thực tế */}
      {demoFaces.length > 0 && (
        <div className="mt-3 border-t border-slate-800/80 pt-3">
          <p className="mb-2 text-[11px] font-semibold text-slate-400">
            Kiểm thử nhanh ảnh mẫu từ tập <code className="text-indigo-300">data/</code> ({demoFaces.length} cảm xúc):
          </p>
          <div className="flex gap-1.5 overflow-x-auto pb-1">
            {demoFaces.map((item) => {
              const eInfo = EMOTION_INFO[item.emotion];
              const active = testImage?.url === item.url;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() =>
                    onInspectImage(
                      item.url,
                      `${item.labelVi} (${item.dataset})`,
                      true,
                    )
                  }
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                    active
                      ? 'border-indigo-400 bg-indigo-500/20 text-white'
                      : 'border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-700 hover:bg-slate-800'
                  }`}
                >
                  <span>{eInfo.emoji}</span>
                  <span>{item.labelVi}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {showTuning && (
        <div className="mt-3 grid grid-cols-1 gap-3 rounded-xl border border-slate-800 bg-slate-950/70 p-3 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-slate-400">Chu kỳ quét FaceCNN</span>
              <span className="font-mono text-indigo-300">
                {inferIntervalMs} ms
              </span>
            </div>
            <input
              type="range"
              min={60}
              max={220}
              step={15}
              value={inferIntervalMs}
              onChange={(e) => setInferIntervalMs(Number(e.target.value))}
              className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-indigo-500"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-slate-400">Độ mượt EMA (α)</span>
              <span className="font-mono text-indigo-300">
                {emaAlpha.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.15}
              max={0.75}
              step={0.05}
              value={emaAlpha}
              onChange={(e) => setEmaAlpha(Number(e.target.value))}
              className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-indigo-500"
            />
          </div>
        </div>
      )}
    </section>
  );
};

import React, { useEffect, useRef, useState } from 'react';
import { Film, Loader2, Trash2, Upload } from 'lucide-react';

interface VideoAnalyzerCardProps {
  onAnalyzeVideo: (
    file: File,
    onProgress: (msg: string) => void,
  ) => Promise<{
    framesTotal: number;
    framesWithFace: number;
    durationSec: number;
    audioOk: boolean;
  }>;
  onClearVideo: () => void;
  onVideoFrameTick?: (videoEl: HTMLVideoElement) => void;
  onRestoreVideoSummary?: () => void;
}

export const VideoAnalyzerCard: React.FC<VideoAnalyzerCardProps> = ({
  onAnalyzeVideo,
  onClearVideo,
  onVideoFrameTick,
  onRestoreVideoSummary,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const playTimerRef = useRef<number | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>('');
  const [busy, setBusy] = useState(false);
  const [progressMsg, setProgressMsg] = useState<string>('');
  const [summary, setSummary] = useState<{
    framesTotal: number;
    framesWithFace: number;
    durationSec: number;
    audioOk: boolean;
  } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const stopTrackingLoop = () => {
    if (playTimerRef.current !== null) {
      window.clearInterval(playTimerRef.current);
      playTimerRef.current = null;
    }
  };

  const startTrackingLoop = () => {
    stopTrackingLoop();
    const el = videoElRef.current;
    if (!el || !onVideoFrameTick) return;
    onVideoFrameTick(el);
    playTimerRef.current = window.setInterval(() => {
      const vid = videoElRef.current;
      if (!vid || vid.paused || vid.ended) {
        stopTrackingLoop();
        return;
      }
      onVideoFrameTick(vid);
    }, 220);
  };

  useEffect(() => {
    return () => {
      stopTrackingLoop();
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    const nextUrl = URL.createObjectURL(file);
    setVideoUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return nextUrl;
    });
    setFileName(file.name);
    setBusy(true);
    setErrorMsg(null);
    setSummary(null);
    setProgressMsg('Đang khởi tạo tách hình ảnh & âm thanh...');

    try {
      const res = await onAnalyzeVideo(file, (msg) => setProgressMsg(msg));
      setSummary(res);
      setProgressMsg('');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setProgressMsg('');
    } finally {
      setBusy(false);
    }
  };

  const handleClear = () => {
    stopTrackingLoop();
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setVideoUrl(null);
    setFileName('');
    setSummary(null);
    setErrorMsg(null);
    setProgressMsg('');
    onClearVideo();
  };

  return (
    <section className="rounded-2xl border border-indigo-500/30 bg-slate-900/80 p-4 shadow-xl backdrop-blur-sm sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-300">
            <Film className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-bold text-white sm:text-base">
              Phân tích Video ngắn (Tự tách Hình ảnh + Âm thanh)
            </h2>
            <p className="text-[11px] text-slate-400">
              Nạp trực tiếp clip 3–15s (.mp4, .webm, .mov) — hệ thống tự tách khung hình mặt &amp; track giọng nói để dự đoán
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={inputRef}
            type="file"
            accept="video/*,.mp4,.webm,.mov,.m4v"
            onChange={(e) => void handleFileChange(e)}
            className="hidden"
          />
          <button
            type="button"
            disabled={busy}
            onClick={() => inputRef.current?.click()}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-indigo-500 px-3.5 py-1.5 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {busy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Upload className="h-3.5 w-3.5" />
            )}
            {busy ? 'Đang xử lý...' : 'Nạp Video ngắn'}
          </button>

          {videoUrl && !busy && summary && onRestoreVideoSummary && (
            <button
              type="button"
              onClick={onRestoreVideoSummary}
              className="inline-flex min-h-[36px] items-center gap-1 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-500/25"
            >
              Tổng kết cả video
            </button>
          )}

          {videoUrl && !busy && (
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex min-h-[36px] items-center gap-1 rounded-xl border border-slate-700 bg-slate-950/70 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-red-500/40 hover:text-red-300"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Xoá
            </button>
          )}
        </div>
      </div>

      {busy && progressMsg && (
        <div className="mt-3 flex items-center gap-2 rounded-xl border border-indigo-500/30 bg-indigo-500/10 px-3 py-2 text-xs text-indigo-200">
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-indigo-400" />
          <span>{progressMsg}</span>
        </div>
      )}

      {errorMsg && (
        <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
          {errorMsg}
        </div>
      )}

      {videoUrl && (
        <div className="mt-3 grid grid-cols-1 gap-3 rounded-xl border border-slate-800 bg-slate-950/70 p-3 sm:grid-cols-12 sm:items-center">
          <div className="sm:col-span-5">
            <video
              ref={videoElRef}
              src={videoUrl}
              controls
              playsInline
              onPlay={startTrackingLoop}
              onPause={stopTrackingLoop}
              onEnded={() => {
                stopTrackingLoop();
                onRestoreVideoSummary?.();
              }}
              onSeeked={() => {
                if (videoElRef.current && onVideoFrameTick) {
                  onVideoFrameTick(videoElRef.current);
                }
              }}
              className="max-h-40 w-full rounded-lg bg-black object-contain"
            />
          </div>
          <div className="space-y-1.5 text-xs sm:col-span-7">
            <p className="truncate font-semibold text-white">{fileName}</p>
            {summary && (
              <div className="flex flex-wrap gap-1.5">
                <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300">
                  Thời lượng: {summary.durationSec.toFixed(1)}s
                </span>
                <span className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-300">
                  Khung hình có mặt: {summary.framesWithFace}/{summary.framesTotal}
                </span>
                <span
                  className={`rounded-md border px-2 py-0.5 text-[11px] ${
                    summary.audioOk
                      ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
                      : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                  }`}
                >
                  {summary.audioOk
                    ? 'Âm thanh: Đã tách (16 kHz)'
                    : 'Âm thanh: Không có / Không giải mã được'}
                </span>
              </div>
            )}
            <p className="text-[11px] text-slate-400">
              Bấm <strong>Phát (Play)</strong> hoặc tua video — khung hình và cảm xúc khuôn mặt sẽ cập nhật trực tiếp theo từng cảnh quay.
            </p>
          </div>
        </div>
      )}
    </section>
  );
};

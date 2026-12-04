import React, { useEffect, useRef, useState } from 'react';
import {
  AudioLines,
  CheckCircle2,
  Disc,
  Loader2,
  Mic,
  MicOff,
  Music2,
  Pause,
  Play,
  Trash2,
  Upload,
} from 'lucide-react';
import { UploadedAudioData } from '../hooks/useVoiceEmotion';
import {
  DemoSampleItem,
  EMOTION_INFO,
  EmotionKey,
  EmotionProbabilities,
  VoicePitchMetrics,
  VoiceSegmentPrediction,
} from '../types/emotion';
import { topEmotion } from '../utils/fusionMath';
import { MelHeatmapCanvas } from './MelHeatmapCanvas';

interface VoiceScannerCardProps {
  audioElRef: React.RefObject<HTMLAudioElement>;
  modelState: 'idle' | 'loading' | 'ready' | 'error';
  activeModelName: string;
  error: string | null;
  isMicOn: boolean;
  isSpeaking: boolean;
  micRms: number;
  vadThreshold: number;
  setVadThreshold: (v: number) => void;
  voiceLatencyMs: number;
  spectrumBars: number[];
  melPreview: Uint8Array | null;
  activePitch: VoicePitchMetrics | null;
  uploadedFile: UploadedAudioData | null;
  isPlayingFile: boolean;
  setIsPlayingFile: (p: boolean) => void;
  fileCurrentTime: number;
  setFileCurrentTime: (t: number) => void;
  currentFileSegment: VoiceSegmentPrediction | null;
  activeVoiceResult: {
    active: boolean;
    source: 'mic' | 'file' | 'none';
    probabilities: EmotionProbabilities;
    className: EmotionKey;
    confidence: number;
    cnnClassName?: EmotionKey;
    cnnConfidence?: number;
  };
  demoVoices: DemoSampleItem[];
  onStartMic: () => void;
  onStopMic: (saveRecording?: boolean) => void;
  onUploadFile: (file: File) => void;
  onSelectDemoVoice: (url: string, title: string) => void;
  onTogglePlayFile: () => void;
  onSeekFile: (sec: number) => void;
  onRemoveFile: () => void;
  onStopSpectrum: () => void;
}

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

export const VoiceScannerCard: React.FC<VoiceScannerCardProps> = ({
  audioElRef,
  modelState,
  activeModelName,
  error,
  isMicOn,
  isSpeaking,
  micRms,
  vadThreshold,
  setVadThreshold,
  voiceLatencyMs,
  spectrumBars,
  melPreview,
  activePitch,
  uploadedFile,
  isPlayingFile,
  setIsPlayingFile,
  fileCurrentTime,
  setFileCurrentTime,
  currentFileSegment,
  activeVoiceResult,
  demoVoices,
  onStartMic,
  onStopMic,
  onUploadFile,
  onSelectDemoVoice,
  onTogglePlayFile,
  onSeekFile,
  onRemoveFile,
  onStopSpectrum,
}) => {
  const [tab, setTab] = useState<'mic' | 'file'>('mic');
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (uploadedFile) {
      setTab('file');
    }
  }, [uploadedFile?.url]);

  const handleFilePicked = (file: File | undefined) => {
    if (!file) return;
    setTab('file');
    onUploadFile(file);
  };

  const overallTop = uploadedFile?.overallProbabilities
    ? topEmotion(uploadedFile.overallProbabilities)
    : null;

  const voiceDisplayInfo = EMOTION_INFO[activeVoiceResult.className];
  const hasVoiceDisplay =
    activeVoiceResult.source !== 'none' && activeVoiceResult.confidence > 0;

  const registerBadgeCls =
    activePitch?.register === 'high'
      ? 'border-pink-500/40 bg-pink-500/15 text-pink-300'
      : activePitch?.register === 'low'
        ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
        : activePitch?.register === 'mid'
          ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
          : 'border-slate-700 bg-slate-800 text-slate-400';

  return (
    <section className="flex flex-col rounded-2xl border border-slate-800/90 bg-slate-900/75 p-3.5 shadow-xl backdrop-blur-sm sm:p-5">
      {/* Header */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/30">
            <AudioLines className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-sm font-bold text-white sm:text-base">
              Mô hình Giọng nói AudioCNN (Tần số + Nốt Trầm/Cao)
            </h2>
            <p className="text-xs text-slate-400">
              {activeModelName}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {modelState === 'loading' && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-xs font-medium text-cyan-300">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Đang nạp AudioCNN...
            </span>
          )}
          {modelState === 'ready' && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              AudioCNN Sẵn sàng ({voiceLatencyMs > 0 ? `${voiceLatencyMs}ms` : 'ONNX'})
            </span>
          )}
        </div>
      </div>

      {/* Mode Switcher */}
      <div className="mb-3 grid grid-cols-2 gap-1.5 rounded-xl border border-slate-800 bg-slate-950 p-1">
        <button
          type="button"
          data-testid="tab-voice-mic"
          onClick={() => setTab('mic')}
          className={`min-h-[36px] rounded-lg py-1.5 text-xs font-semibold transition ${
            tab === 'mic'
              ? 'bg-cyan-600 text-white shadow'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          Ghi âm trực tiếp (Micro)
        </button>
        <button
          type="button"
          data-testid="tab-voice-file"
          onClick={() => setTab('file')}
          className={`min-h-[36px] rounded-lg py-1.5 text-xs font-semibold transition ${
            tab === 'file'
              ? 'bg-cyan-600 text-white shadow'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          Nghe tệp giọng nói đẩy lên
        </button>
      </div>

      {/* TAB 1: MICRO TRỰC TIẾP */}
      {tab === 'mic' && (
        <div className="flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-950/75 p-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-24 flex-1 items-end justify-between gap-[3px] rounded-xl bg-slate-900/80 px-3 py-2.5">
              {spectrumBars.map((val, idx) => (
                <div
                  key={idx}
                  className={`flex-1 rounded-full transition-all duration-75 ${
                    isMicOn
                      ? isSpeaking
                        ? 'bg-cyan-400'
                        : 'bg-slate-600'
                      : 'bg-slate-800'
                  }`}
                  style={{ height: `${Math.round(val * 100)}%` }}
                />
              ))}
            </div>
            <MelHeatmapCanvas melPreview={melPreview} />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              {!isMicOn ? (
                <button
                  type="button"
                  data-testid="btn-start-mic"
                  onClick={onStartMic}
                  className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl bg-cyan-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-cyan-600/20 transition hover:bg-cyan-500"
                >
                  <Mic className="h-4 w-4" />
                  Bật Micro Trực tiếp
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    data-testid="btn-stop-mic"
                    onClick={() => onStopMic(false)}
                    className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-red-500/30 bg-red-500/15 px-3.5 py-2 text-xs font-semibold text-red-300 transition hover:bg-red-500/25"
                  >
                    <MicOff className="h-4 w-4" />
                    Tắt Micro
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setTab('file');
                      onStopMic(true);
                    }}
                    className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-cyan-500/30 bg-cyan-500/15 px-3 py-2 text-xs font-medium text-cyan-300 transition hover:bg-cyan-500/25"
                  >
                    <Disc className="h-3.5 w-3.5" />
                    Dừng & Nghe lại
                  </button>
                </>
              )}

              {isMicOn && (
                <span
                  className={`rounded-full border px-2.5 py-1 text-xs font-medium ${
                    isSpeaking
                      ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-300'
                      : 'border-slate-700 bg-slate-800 text-slate-400'
                  }`}
                >
                  {isSpeaking ? 'Đang có tiếng nói (VAD)' : 'Khoảng lặng'}
                </span>
              )}
            </div>

            {isMicOn && (
              <span className="font-mono text-xs text-slate-400">
                RMS: {micRms.toFixed(3)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-3 border-t border-slate-800/80 pt-2.5 text-xs">
            <span className="shrink-0 text-slate-400">Ngưỡng lọc ồn VAD:</span>
            <input
              type="range"
              min={0.004}
              max={0.04}
              step={0.002}
              value={vadThreshold}
              onChange={(e) => setVadThreshold(Number(e.target.value))}
              className="h-1.5 flex-1 cursor-pointer appearance-none rounded-lg bg-slate-800 accent-cyan-500"
            />
            <span className="w-12 text-right font-mono text-cyan-300">
              {vadThreshold.toFixed(3)}
            </span>
          </div>
        </div>
      )}

      {/* TAB 2: TỆP GIỌNG NÓI */}
      {tab === 'file' && (
        <div className="flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-950/75 p-3.5">
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac"
            onChange={(e) => {
              handleFilePicked(e.target.files?.[0]);
              e.target.value = '';
            }}
            className="hidden"
          />

          {!uploadedFile ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                handleFilePicked(e.dataTransfer.files?.[0]);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed py-7 text-center transition ${
                isDragging
                  ? 'border-cyan-400 bg-cyan-500/10'
                  : 'border-slate-700 bg-slate-900/50 hover:border-cyan-500/50 hover:bg-slate-900'
              }`}
            >
              <Upload className="h-7 w-7 text-cyan-400" />
              <p className="text-sm font-semibold text-slate-200">
                Kéo thả hoặc chọn tệp giọng nói để quét tần số & cảm xúc
              </p>
              <p className="text-xs text-slate-400">
                Hỗ trợ WAV, MP3, M4A, OGG, WebM (hoặc chọn mẫu từ `data/` bên dưới)
              </p>
            </div>
          ) : (
            <>
              <audio
                key={uploadedFile.url}
                ref={audioElRef}
                src={uploadedFile.url}
                onTimeUpdate={(e) =>
                  setFileCurrentTime(e.currentTarget.currentTime)
                }
                onEnded={() => {
                  setIsPlayingFile(false);
                  onStopSpectrum();
                }}
                className="hidden"
              />

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-xs font-bold text-slate-100">
                    {uploadedFile.name}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    {fmtTime(fileCurrentTime)} /{' '}
                    {fmtTime(uploadedFile.durationSec)}
                    {overallTop && (
                      <>
                        {' '}
                        • AudioCNN:{' '}
                        <span className="font-semibold text-cyan-300">
                          {EMOTION_INFO[overallTop.className].emoji}{' '}
                          {EMOTION_INFO[overallTop.className].labelVi} (
                          {(overallTop.confidence * 100).toFixed(1)}%)
                        </span>
                      </>
                    )}
                  </p>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="min-h-[34px] rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                  >
                    Tải tệp khác
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onRemoveFile();
                      setTab('mic');
                    }}
                    className="min-h-[34px] rounded-lg border border-red-500/30 bg-red-500/10 p-1.5 text-red-300 hover:bg-red-500/20"
                    title="Xóa tệp âm thanh"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {uploadedFile.analyzing && (
                <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-xs text-cyan-200">
                  <span className="inline-flex items-center gap-1.5">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    AudioCNN đang quét dải tần & Mel-Spectrogram (
                    {uploadedFile.analyzeProgress.completed}/
                    {uploadedFile.analyzeProgress.total})...
                  </span>
                </div>
              )}

              <div className="flex items-center gap-3">
                <div className="flex h-20 flex-1 items-center gap-[2px] rounded-xl bg-slate-900/90 px-2.5 py-2">
                  {uploadedFile.peaks.map((peak, idx) => {
                    const posRatio = idx / uploadedFile.peaks.length;
                    const barSec = posRatio * uploadedFile.durationSec;
                    const played =
                      uploadedFile.durationSec > 0 &&
                      barSec <= fileCurrentTime;

                    const seg = uploadedFile.segments.find(
                      (s) => barSec >= s.startSec && barSec <= s.endSec,
                    );
                    const segHex = seg
                      ? EMOTION_INFO[seg.className].hex
                      : '#22d3ee';

                    return (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => onSeekFile(barSec)}
                        className="flex-1 rounded-full transition-opacity hover:opacity-100"
                        style={{
                          height: `${Math.round(peak * 100)}%`,
                          backgroundColor: played ? segHex : '#334155',
                          opacity: played ? 1 : 0.76,
                        }}
                      />
                    );
                  })}
                </div>
                <MelHeatmapCanvas melPreview={melPreview} />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={onTogglePlayFile}
                  className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl bg-cyan-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-cyan-500"
                >
                  {isPlayingFile ? (
                    <>
                      <Pause className="h-4 w-4" />
                      Tạm dừng
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" />
                      Nghe trực tiếp
                    </>
                  )}
                </button>

                {currentFileSegment && (
                  <span className="text-xs text-slate-300">
                    Phân đoạn:{' '}
                    <strong className="text-cyan-300">
                      {EMOTION_INFO[currentFileSegment.className].emoji}{' '}
                      {EMOTION_INFO[currentFileSegment.className].labelVi} (
                      {(currentFileSegment.confidence * 100).toFixed(1)}%)
                    </strong>
                  </span>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {/* Bảng Quét Tần Số Giọng Nói, Nốt Cao - Nốt Trầm & Đường Cong Ngữ Điệu */}
      {activePitch && (
        <div
          data-testid="voice-pitch-metrics"
          className="mt-3 rounded-xl border border-cyan-500/25 bg-slate-950/90 p-3 text-xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Music2 className="h-4 w-4 text-cyan-400" />
              <span className="font-bold text-slate-100">
                Tần số F0:{' '}
                <span className="font-mono text-cyan-300">
                  {activePitch.voiced ? `${activePitch.f0MeanHz} Hz` : '—'}
                </span>
              </span>
              {activePitch.voiced && (
                <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-200">
                  Nốt: {activePitch.noteLabel}
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${registerBadgeCls}`}
              >
                {activePitch.registerVi}
              </span>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 text-[11px] font-medium text-slate-300">
                {activePitch.intonationVi}
              </span>
            </div>
          </div>

          {/* Đồ thị Đường cong Cao độ (32 mốc Nốt Trầm -> Nốt Cao) */}
          <div className="mt-2.5 flex items-end gap-[3px] rounded-lg border border-slate-800/80 bg-slate-900/75 px-2.5 py-2 h-14">
            {activePitch.pitchContourNorm.map((v, i) => {
              const voicedPoint = v >= 0;
              const hPct = voicedPoint ? Math.max(14, Math.round(v * 100)) : 8;
              const barColor = !voicedPoint
                ? 'bg-slate-800'
                : v > 0.62
                  ? 'bg-pink-400'
                  : v < 0.34
                    ? 'bg-amber-400'
                    : 'bg-cyan-400';
              return (
                <div
                  key={i}
                  className={`flex-1 rounded-full transition-all duration-100 ${barColor}`}
                  style={{ height: `${hPct}%` }}
                  title={voicedPoint ? 'Mốc cao độ hữu thanh' : 'Khoảng lặng'}
                />
              );
            })}
          </div>

          {/* Chi tiết Quãng Nốt Trầm -> Nốt Cao & Phân bổ 3 Dải Tần */}
          <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2 text-[11px]">
            <div className="flex items-center justify-between rounded-lg bg-slate-900/70 px-2.5 py-1.5 text-slate-300">
              <span>Dải nốt trầm → cao:</span>
              <span className="font-mono font-semibold text-slate-100">
                {activePitch.voiced
                  ? `${activePitch.f0MinHz}–${activePitch.f0MaxHz} Hz (Δ${activePitch.pitchSpanSemitones} bán âm)`
                  : `Trọng tâm ${activePitch.spectralCentroidHz} Hz`}
              </span>
            </div>

            <div className="flex items-center justify-between gap-2 rounded-lg bg-slate-900/70 px-2.5 py-1.5 text-slate-300">
              <span className="text-amber-300">
                Trầm {Math.round(activePitch.lowBandRatio * 100)}%
              </span>
              <span>•</span>
              <span className="text-cyan-300">
                Trung {Math.round(activePitch.midBandRatio * 100)}%
              </span>
              <span>•</span>
              <span className="text-pink-300">
                Cao {Math.round(activePitch.highBandRatio * 100)}%
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Khay mẫu giọng nói thật */}
      {demoVoices.length > 0 && (
        <div className="mt-3 border-t border-slate-800/80 pt-3">
          <p className="mb-2 text-[11px] font-semibold text-slate-400">
            Nghe & phân tích nhanh tệp WAV từ tập <code className="text-cyan-300">data/</code> ({demoVoices.length} cảm xúc):
          </p>
          <div className="flex gap-1.5 overflow-x-auto pb-1">
            {demoVoices.map((item) => {
              const eInfo = EMOTION_INFO[item.emotion];
              const active = uploadedFile?.url === item.url;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setTab('file');
                    onSelectDemoVoice(
                      item.url,
                      `${item.labelVi} • ${item.dataset}`,
                    );
                  }}
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                    active
                      ? 'border-cyan-400 bg-cyan-500/20 text-white'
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

      {error && (
        <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-300">
          {error}
        </div>
      )}

      {/* Tóm tắt Class & Confidence của AudioCNN duy nhất */}
      <div
        data-testid="voice-cnn-readout"
        className="mt-3 flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/75 px-3.5 py-2.5"
      >
        <div className="flex items-center gap-2.5">
          <span className="text-xl leading-none">
            {hasVoiceDisplay ? voiceDisplayInfo.emoji : '🎙️'}
          </span>
          <div>
            <p className="text-[11px] text-slate-400">
              Class & CNN Confidence của AudioCNN (`data/` + `results/runs/`)
            </p>
            <p className="text-sm font-semibold text-slate-100">
              {hasVoiceDisplay
                ? `${voiceDisplayInfo.labelVi} (${voiceDisplayInfo.labelEn})`
                : 'Chưa có giọng nói hoặc tệp âm thanh'}
            </p>
          </div>
        </div>
        {hasVoiceDisplay && (
          <span className="rounded-lg border border-cyan-500/30 bg-cyan-500/15 px-2.5 py-1 font-mono text-xs font-bold text-cyan-300">
            {(activeVoiceResult.confidence * 100).toFixed(1)}%
          </span>
        )}
      </div>
    </section>
  );
};

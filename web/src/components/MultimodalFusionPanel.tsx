import React, { useState } from 'react';
import {
  Activity,
  AudioLines,
  BarChart3,
  ChevronDown,
  ChevronUp,
  Clock,
  ScanFace,
  SlidersHorizontal,
  Zap,
} from 'lucide-react';
import {
  EMOTION_INFO,
  EMOTION_KEYS,
  EmotionKey,
  EmotionProbabilities,
  FusionMethod,
  RunsMetadata,
  TimelineRecord,
} from '../types/emotion';
import { topEmotion } from '../utils/fusionMath';

interface MultimodalFusionPanelProps {
  fusedEmotion: EmotionKey;
  fusedConfidence: number;
  fusedProbabilities: EmotionProbabilities;
  mode: 'fusion' | 'face' | 'voice' | 'idle';
  faceProbs: EmotionProbabilities | null;
  faceActive: boolean;
  voiceProbs: EmotionProbabilities | null;
  voiceActive: boolean;
  voiceHoldingLast?: boolean;
  wFace: number;
  setWFace: (w: number) => void;
  fusionMethod: FusionMethod;
  setFusionMethod: (m: FusionMethod) => void;
  runsMetadata: RunsMetadata | null;
  timeline: TimelineRecord[];
  onClearTimeline: () => void;
  onTriggerPairDemo: (emotion: EmotionKey) => void;
}

const WEIGHT_PRESETS: Array<{ label: string; wFace: number }> = [
  { label: '100% Mặt', wFace: 1.0 },
  { label: '75 / 25', wFace: 0.75 },
  { label: '50 / 50', wFace: 0.5 },
  { label: '25 / 75', wFace: 0.25 },
  { label: '100% Giọng', wFace: 0.0 },
];

const MODE_BADGES: Record<
  MultimodalFusionPanelProps['mode'],
  { text: string; cls: string }
> = {
  fusion: {
    text: 'Đa phương thức (Mặt + Giọng)',
    cls: 'border-indigo-500/40 bg-indigo-500/15 text-indigo-300',
  },
  face: {
    text: 'Chỉ Khuôn mặt (CNN)',
    cls: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
  },
  voice: {
    text: 'Chỉ Giọng nói (AudioCNN)',
    cls: 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300',
  },
  idle: {
    text: 'Đang chờ tín hiệu...',
    cls: 'border-slate-700 bg-slate-800 text-slate-400',
  },
};

export const MultimodalFusionPanel: React.FC<MultimodalFusionPanelProps> = ({
  fusedEmotion,
  fusedConfidence,
  fusedProbabilities,
  mode,
  faceProbs,
  faceActive,
  voiceProbs,
  voiceActive,
  voiceHoldingLast = false,
  wFace,
  setWFace,
  fusionMethod,
  setFusionMethod,
  runsMetadata,
  timeline,
  onClearTimeline,
  onTriggerPairDemo,
}) => {
  const [showRunsBench, setShowRunsBench] = useState(true);
  const isIdle = mode === 'idle';
  const info = EMOTION_INFO[fusedEmotion];
  const badge = MODE_BADGES[mode];

  const faceTop = faceActive && faceProbs ? topEmotion(faceProbs) : null;
  const voiceTop = voiceActive && voiceProbs ? topEmotion(voiceProbs) : null;

  const sortedKeys = [...EMOTION_KEYS].sort(
    (a, b) => fusedProbabilities[b] - fusedProbabilities[a],
  );

  return (
    <div className="flex flex-col gap-5">
      {/* Main Fusion Result Card */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-4 shadow-xl backdrop-blur-sm sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-bold text-white sm:text-base">
              Kết quả Hợp nhất Đa phương thức
            </h2>
          </div>
          <span
            className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${badge.cls}`}
          >
            {badge.text}
          </span>
        </div>

        {/* Hero Readout */}
        <div
          data-testid="fusion-hero-readout"
          className="mt-4 flex items-center gap-4 rounded-2xl border border-slate-800 bg-slate-950/85 p-4"
        >
          <div className="flex h-16 w-16 shrink-0 items-center justify-center rounded-2xl bg-slate-900 text-4xl ring-1 ring-slate-800">
            {isIdle ? '🧠' : info.emoji}
          </div>
          <div className="min-w-0 flex-1">
            <p className="text-xs text-slate-400">
              Dự đoán cuối cùng (Class & Confidence)
            </p>
            <div className="mt-0.5 flex flex-wrap items-baseline gap-2">
              <span className="text-2xl font-extrabold text-white">
                {isIdle ? 'Chưa có tín hiệu' : info.labelVi}
              </span>
              {!isIdle && (
                <span className="text-sm font-medium text-slate-400">
                  ({info.labelEn})
                </span>
              )}
            </div>
            <div className="mt-2.5 flex items-center gap-2.5">
              <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-200 ${info.barClass}`}
                  style={{
                    width: `${isIdle ? 0 : Math.round(fusedConfidence * 100)}%`,
                  }}
                />
              </div>
              <span className="w-13 text-right font-mono text-xs font-bold text-white">
                {isIdle ? '0%' : `${(fusedConfidence * 100).toFixed(1)}%`}
              </span>
            </div>
          </div>
        </div>

        {/* Đối chiếu 2 nhánh CNN */}
        <div className="mt-3 grid grid-cols-2 gap-2.5">
          <div
            className={`rounded-xl border p-3 transition ${
              mode === 'fusion' && wFace > 0.55
                ? 'border-indigo-500/60 bg-indigo-500/10'
                : 'border-slate-800/90 bg-slate-950/60'
            }`}
          >
            <div className="flex items-center justify-between gap-1 text-[11px] font-medium text-indigo-300">
              <span className="inline-flex items-center gap-1.5">
                <ScanFace className="h-3.5 w-3.5" />
                Nhánh Mặt (CNN)
              </span>
              {mode === 'fusion' && (
                <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-indigo-200">
                  {Math.round(wFace * 100)}%
                </span>
              )}
            </div>
            <p className="mt-1 truncate text-xs font-bold text-slate-100">
              {faceTop
                ? `${EMOTION_INFO[faceTop.className].emoji} ${
                    EMOTION_INFO[faceTop.className].labelVi
                  } (${(faceTop.confidence * 100).toFixed(1)}%)`
                : 'Đang trống'}
            </p>
          </div>

          <div
            className={`rounded-xl border p-3 transition ${
              mode === 'fusion' && wFace < 0.45
                ? 'border-cyan-500/60 bg-cyan-500/10'
                : 'border-slate-800/90 bg-slate-950/60'
            }`}
          >
            <div className="flex items-center justify-between gap-1 text-[11px] font-medium text-cyan-300">
              <span className="inline-flex items-center gap-1.5">
                <AudioLines className="h-3.5 w-3.5" />
                Nhánh Giọng (AudioCNN)
              </span>
              {mode === 'fusion' && (
                <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-cyan-200">
                  {Math.round((1 - wFace) * 100)}%
                </span>
              )}
            </div>
            <p className="mt-1 truncate text-xs font-bold text-slate-100">
              {voiceTop
                ? `${EMOTION_INFO[voiceTop.className].emoji} ${
                    EMOTION_INFO[voiceTop.className].labelVi
                  } (${(voiceTop.confidence * 100).toFixed(1)}%)`
                : 'Đang trống'}
            </p>
            {voiceHoldingLast && voiceTop && (
              <p className="mt-0.5 text-[10px] text-cyan-400/80">
                Đang giữ mẫu giọng nói gần nhất để hợp nhất
              </p>
            )}
          </div>
        </div>

        {/* 1-Click Multimodal Pair Demo từ `data/` */}
        <div className="mt-3.5 rounded-xl border border-indigo-500/25 bg-indigo-500/5 p-3">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-indigo-300">
            <Zap className="h-3.5 w-3.5" />
            Test Ghép Cặp Đa phương thức 1-chạm từ `data/` + `results/runs/`:
          </div>
          <div className="flex flex-wrap gap-1.5">
            {EMOTION_KEYS.map((key) => {
              const e = EMOTION_INFO[key];
              return (
                <button
                  key={key}
                  type="button"
                  data-testid={`pair-demo-${key}`}
                  onClick={() => onTriggerPairDemo(key)}
                  className="inline-flex min-h-[32px] items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900/90 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-indigo-400 hover:bg-indigo-500/20"
                >
                  <span>{e.emoji}</span>
                  <span>{e.labelVi}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Cấu hình Fusion */}
        <div className="mt-3.5 rounded-xl border border-slate-800/90 bg-slate-950/60 p-3.5">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-200">
              <SlidersHorizontal className="h-3.5 w-3.5 text-indigo-400" />
              Thuật toán Hợp nhất ({runsMetadata?.fusion.run || '7 Lớp Late Fusion'})
            </span>

            <div className="flex rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setFusionMethod('geometric')}
                className={`rounded-md px-2.5 py-1 font-semibold transition ${
                  fusionMethod === 'geometric'
                    ? 'bg-indigo-600 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Geometric{runsMetadata ? ` (${(runsMetadata.fusion.test_acc * 100).toFixed(1)}% Acc)` : ''}
              </button>
              <button
                type="button"
                onClick={() => setFusionMethod('arithmetic')}
                className={`rounded-md px-2.5 py-1 font-semibold transition ${
                  fusionMethod === 'arithmetic'
                    ? 'bg-indigo-600 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Arithmetic
              </button>
            </div>
          </div>

          <div className="mb-1.5 flex justify-between text-xs text-slate-400">
            <span>
              W_face (Mặt):{' '}
              <strong className="text-indigo-300">
                {Math.round(wFace * 100)}%
              </strong>
            </span>
            <span>
              W_audio (Giọng):{' '}
              <strong className="text-cyan-300">
                {Math.round((1 - wFace) * 100)}%
              </strong>
            </span>
          </div>

          {/* Thanh tỷ trọng trực quan 2 màu Mặt vs Giọng */}
          <div className="mb-2 flex h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full bg-indigo-500 transition-all duration-150"
              style={{ width: `${Math.round(wFace * 100)}%` }}
            />
            <div
              className="h-full bg-cyan-500 transition-all duration-150"
              style={{ width: `${Math.round((1 - wFace) * 100)}%` }}
            />
          </div>

          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={Number((1 - wFace).toFixed(2))}
            onChange={(e) =>
              setWFace(Number((1 - Number(e.target.value)).toFixed(2)))
            }
            aria-label="Tỷ lệ trọng số giữa Khuôn mặt và Giọng nói"
            className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-indigo-500"
          />

          {/* Nút chọn nhanh tỷ lệ để kiểm chứng tác dụng điều chỉnh trong 1 chạm */}
          <div className="mt-2 flex flex-wrap gap-1.5">
            {WEIGHT_PRESETS.map((preset) => {
              const active = Math.abs(wFace - preset.wFace) < 0.01;
              return (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => setWFace(preset.wFace)}
                  className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold transition ${
                    active
                      ? 'border-indigo-400 bg-indigo-500/25 text-white'
                      : 'border-slate-700/80 bg-slate-900 text-slate-400 hover:border-slate-600 hover:text-slate-200'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>

          {/* Tóm tắt tác động trực tiếp của trọng số hiện tại */}
          {mode === 'fusion' && faceTop && voiceTop ? (
            <div
              className={`mt-2.5 rounded-lg border px-2.5 py-2 text-[11px] leading-relaxed ${
                faceTop.className !== voiceTop.className
                  ? 'border-amber-500/35 bg-amber-500/10 text-amber-100'
                  : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-100'
              }`}
            >
              {faceTop.className !== voiceTop.className ? (
                <>
                  <strong>2 nhánh đang khác nhau:</strong> Mặt chọn{' '}
                  <span className="font-semibold text-indigo-300">
                    {EMOTION_INFO[faceTop.className].emoji}{' '}
                    {EMOTION_INFO[faceTop.className].labelVi} (
                    {(faceTop.confidence * 100).toFixed(0)}%)
                  </span>{' '}
                  · Giọng chọn{' '}
                  <span className="font-semibold text-cyan-300">
                    {EMOTION_INFO[voiceTop.className].emoji}{' '}
                    {EMOTION_INFO[voiceTop.className].labelVi} (
                    {(voiceTop.confidence * 100).toFixed(0)}%)
                  </span>{' '}
                  → Với tỷ lệ{' '}
                  <strong>
                    Mặt {Math.round(wFace * 100)}% / Giọng{' '}
                    {Math.round((1 - wFace) * 100)}%
                  </strong>
                  , kết quả nghiêng về{' '}
                  <strong className="text-white">
                    {info.emoji} {info.labelVi} (
                    {(fusedConfidence * 100).toFixed(1)}%)
                  </strong>
                  .
                </>
              ) : (
                <>
                  <strong>2 nhánh đồng thuận</strong> ({info.emoji}{' '}
                  {info.labelVi}): Mặt {(faceTop.confidence * 100).toFixed(0)}%
                  · Giọng {(voiceTop.confidence * 100).toFixed(0)}% → Hợp nhất{' '}
                  <strong>{(fusedConfidence * 100).toFixed(1)}%</strong> (Mặt{' '}
                  {Math.round(wFace * 100)}% / Giọng{' '}
                  {Math.round((1 - wFace) * 100)}%).
                </>
              )}
            </div>
          ) : (
            <p className="mt-1.5 text-[10px] text-slate-500">
              {mode === 'idle'
                ? 'Kéo sang trái để ưu tiên Khuôn mặt · Kéo sang phải để ưu tiên Giọng nói'
                : 'Đang chỉ có 1 nhánh hoạt động — bật thêm Camera/Micro hoặc nạp Video để thấy tác dụng trực tiếp khi kéo thanh trọng số.'}
            </p>
          )}
        </div>

        {/* Phân bố 6 lớp cảm xúc (hiển thị kèm mốc Mặt vs Giọng khi hợp nhất) */}
        <div className="mt-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs font-semibold text-slate-300">
              Phân bố xác suất {EMOTION_KEYS.length} lớp cảm xúc
            </p>
            {mode === 'fusion' && faceProbs && voiceProbs && (
              <div className="flex items-center gap-2.5 text-[10px] text-slate-400">
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full bg-indigo-400" />
                  Mặt
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full bg-cyan-400" />
                  Giọng
                </span>
              </div>
            )}
          </div>
          {sortedKeys.map((key) => {
            const item = EMOTION_INFO[key];
            const pct = isIdle ? 0 : fusedProbabilities[key] * 100;
            const fPct =
              mode === 'fusion' && faceProbs ? faceProbs[key] * 100 : null;
            const vPct =
              mode === 'fusion' && voiceProbs ? voiceProbs[key] * 100 : null;

            return (
              <div key={key} className="space-y-0.5">
                <div className="flex items-center gap-2.5 text-xs">
                  <span className="w-5 text-center text-sm leading-none">
                    {item.emoji}
                  </span>
                  <span className="w-24 truncate font-medium text-slate-200">
                    {item.labelVi}
                  </span>
                  <div className="relative h-2.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full transition-all duration-150 ${item.barClass}`}
                      style={{ width: `${pct.toFixed(1)}%` }}
                    />
                    {fPct !== null && (
                      <span
                        title={`Nhánh Mặt: ${fPct.toFixed(1)}%`}
                        className="pointer-events-none absolute top-0 bottom-0 w-1 -translate-x-1/2 rounded-full bg-indigo-300 shadow"
                        style={{ left: `${Math.min(99, Math.max(1, fPct))}%` }}
                      />
                    )}
                    {vPct !== null && (
                      <span
                        title={`Nhánh Giọng: ${vPct.toFixed(1)}%`}
                        className="pointer-events-none absolute top-0 bottom-0 w-1 -translate-x-1/2 rounded-full bg-cyan-300 shadow"
                        style={{ left: `${Math.min(99, Math.max(1, vPct))}%` }}
                      />
                    )}
                  </div>
                  <span className="w-11 text-right font-mono text-[11px] font-semibold text-slate-200">
                    {pct.toFixed(1)}%
                  </span>
                </div>
                {fPct !== null && vPct !== null && (
                  <div className="flex justify-end gap-2 pr-1 text-[10px] font-mono text-slate-400">
                    <span className="text-indigo-300/90">
                      Mặt {fPct.toFixed(0)}%
                    </span>
                    <span>·</span>
                    <span className="text-cyan-300/90">
                      Giọng {vPct.toFixed(0)}%
                    </span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* Thẻ Số liệu Thực nghiệm từ `runs/` */}
      {runsMetadata && (
        <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-4 shadow-xl backdrop-blur-sm">
          <button
            type="button"
            onClick={() => setShowRunsBench(!showRunsBench)}
            className="flex w-full items-center justify-between text-left"
          >
            <div className="flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-emerald-400" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
                Thông số Checkpoint 7 Lớp Thực tế (`results/runs/`)
              </h3>
            </div>
            {showRunsBench ? (
              <ChevronUp className="h-4 w-4 text-slate-400" />
            ) : (
              <ChevronDown className="h-4 w-4 text-slate-400" />
            )}
          </button>

          {showRunsBench && (
            <div className="mt-3 space-y-3">
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5">
                  <p className="text-[10px] text-slate-400">FaceCNN Test</p>
                  <p className="mt-0.5 font-mono text-sm font-extrabold text-indigo-300">
                    {(runsMetadata.face_cnn.test_acc * 100).toFixed(2)}%
                  </p>
                  <p className="text-[10px] text-slate-500">
                    Ep {runsMetadata.face_cnn.best_epoch} • 96×96
                  </p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5">
                  <p className="text-[10px] text-slate-400">AudioCNN Test</p>
                  <p className="mt-0.5 font-mono text-sm font-extrabold text-cyan-300">
                    {(runsMetadata.audio_cnn.test_acc * 100).toFixed(2)}%
                  </p>
                  <p className="text-[10px] text-slate-500">
                    Ep {runsMetadata.audio_cnn.best_epoch} • Mel128
                  </p>
                </div>
                <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-2.5">
                  <p className="text-[10px] text-emerald-300">Geom Fusion</p>
                  <p className="mt-0.5 font-mono text-sm font-extrabold text-emerald-300">
                    {(runsMetadata.fusion.test_acc * 100).toFixed(2)}%
                  </p>
                  <p className="text-[10px] text-emerald-400/80">
                    w_face = {runsMetadata.fusion.w_face_best}
                  </p>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Nhật ký biến thiên */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-4 shadow-xl backdrop-blur-sm">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4 text-slate-400" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Nhật ký biến thiên cảm xúc
            </h3>
          </div>
          {timeline.length > 0 && (
            <button
              type="button"
              onClick={onClearTimeline}
              className="text-xs text-slate-400 transition hover:text-white"
            >
              Xóa nhật ký
            </button>
          )}
        </div>

        {timeline.length === 0 ? (
          <p className="py-4 text-center text-xs text-slate-500">
            Bật Camera/Micro hoặc bấm mẫu từ `data/` để ghi nhận lịch sử cảm xúc.
          </p>
        ) : (
          <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
            {timeline.map((rec) => {
              const eInfo = EMOTION_INFO[rec.emotion];
              return (
                <div
                  key={rec.id}
                  className="flex items-center justify-between rounded-xl border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-xs"
                >
                  <div className="flex items-center gap-2">
                    <span>{eInfo.emoji}</span>
                    <span className="font-semibold text-slate-100">
                      {eInfo.labelVi}
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                      {rec.sourceMode === 'fusion'
                        ? 'Mặt+Giọng'
                        : rec.sourceMode === 'face'
                          ? 'Mặt'
                          : 'Giọng'}
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5 text-slate-400">
                    <span className="font-mono font-semibold text-slate-200">
                      {(rec.confidence * 100).toFixed(0)}%
                    </span>
                    <span className="text-[11px]">{rec.timeLabel}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};

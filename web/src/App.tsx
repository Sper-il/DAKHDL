import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BrainCircuit, ShieldAlert, Smartphone, Tablet, Laptop } from 'lucide-react';
import { FaceScannerCard } from './components/FaceScannerCard';
import { MultimodalFusionPanel } from './components/MultimodalFusionPanel';
import { VideoAnalyzerCard } from './components/VideoAnalyzerCard';
import { VoiceScannerCard } from './components/VoiceScannerCard';
import { useFaceEmotion } from './hooks/useFaceEmotion';
import { useVoiceEmotion } from './hooks/useVoiceEmotion';
import {
  DemoManifest,
  EmotionKey,
  FusionMethod,
  RunsMetadata,
  TimelineRecord,
} from './types/emotion';
import {
  emaProbabilities,
  fuseMultimodalEmotions,
  topEmotion,
} from './utils/fusionMath';

export function App() {
  const face = useFaceEmotion();
  const voice = useVoiceEmotion();

  const [wFace, setWFace] = useState<number>(0.5);
  const [fusionMethod, setFusionMethod] = useState<FusionMethod>('geometric');
  const [timeline, setTimeline] = useState<TimelineRecord[]>([]);
  const [demoManifest, setDemoManifest] = useState<DemoManifest>({
    faces: [],
    voices: [],
  });
  const [runsMetadata, setRunsMetadata] = useState<RunsMetadata | null>(null);

  const smoothFusedRef = useRef<
    ReturnType<typeof fuseMultimodalEmotions>['probabilities'] | null
  >(null);
  const lastWeightConfigRef = useRef<string>(`${wFace}|${fusionMethod}`);
  const lastRecordRef = useRef<{ emotion: EmotionKey; ts: number }>({
    emotion: 'neutral',
    ts: 0,
  });

  useEffect(() => {
    fetch('/demo_samples/manifest.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.faces && d?.voices) setDemoManifest(d);
      })
      .catch(() => undefined);

    fetch('/models/runs_metadata.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((m: RunsMetadata | null) => {
        if (m) {
          setRunsMetadata(m);
          if (typeof m.fusion?.w_face_best === 'number') {
            setWFace(m.fusion.w_face_best);
          }
          if (
            m.fusion?.method === 'geometric' ||
            m.fusion?.method === 'arithmetic'
          ) {
            setFusionMethod(m.fusion.method);
          }
        }
      })
      .catch(() => undefined);
  }, []);

  const isInsecureLan =
    typeof window !== 'undefined' &&
    window.location.protocol !== 'https:' &&
    window.location.hostname !== 'localhost' &&
    window.location.hostname !== '127.0.0.1';

  const rawFusion = useMemo(
    () =>
      fuseMultimodalEmotions({
        faceProbs: face.primaryFace?.probabilities ?? null,
        voiceProbs: voice.activeVoiceResult.probabilities,
        faceActive: face.faceActive,
        voiceActive: voice.activeVoiceResult.active,
        wFace,
        method: fusionMethod,
      }),
    [
      face.faceActive,
      face.primaryFace?.probabilities,
      fusionMethod,
      voice.activeVoiceResult.active,
      voice.activeVoiceResult.probabilities,
      wFace,
    ],
  );

  const fused = useMemo(() => {
    const weightKey = `${wFace}|${fusionMethod}`;
    const weightChanged = lastWeightConfigRef.current !== weightKey;
    lastWeightConfigRef.current = weightKey;

    if (rawFusion.mode === 'idle') {
      smoothFusedRef.current = null;
      return rawFusion;
    }
    // Khi người dùng kéo thanh trọng số hoặc đổi thuật toán hợp nhất,
    // cập nhật tức thời (không bị EMA làm trễ) để thấy rõ tác dụng điều chỉnh ngay lập tức.
    if (weightChanged || (!face.isCameraOn && !voice.isMicOn)) {
      smoothFusedRef.current = rawFusion.probabilities;
      return rawFusion;
    }
    const smoothed = emaProbabilities(
      smoothFusedRef.current,
      rawFusion.probabilities,
      0.45,
    );
    smoothFusedRef.current = smoothed;
    return {
      probabilities: smoothed,
      ...topEmotion(smoothed),
      mode: rawFusion.mode,
    };
  }, [face.isCameraOn, fusionMethod, rawFusion, voice.isMicOn, wFace]);

  useEffect(() => {
    if (fused.mode === 'idle') return;
    const now = Date.now();
    const changed = fused.className !== lastRecordRef.current.emotion;
    const periodic = now - lastRecordRef.current.ts >= 4000;

    if (changed || periodic) {
      lastRecordRef.current = { emotion: fused.className, ts: now };
      const rec: TimelineRecord = {
        id: `${now}-${Math.random().toString(36).slice(2, 7)}`,
        timeLabel: new Date().toLocaleTimeString('vi-VN', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        }),
        emotion: fused.className,
        confidence: fused.confidence,
        sourceMode: fused.mode,
      };
      setTimeline((prev) => [rec, ...prev].slice(0, 40));
    }
  }, [fused.className, fused.confidence, fused.mode]);

  const handleTriggerPairDemo = useCallback(
    (emotion: EmotionKey) => {
      const fItem = demoManifest.faces.find((x) => x.emotion === emotion);
      const vItem = demoManifest.voices.find((x) => x.emotion === emotion);
      if (fItem) {
        void face.inspectImageSource(
          fItem.url,
          `${fItem.labelVi} (${fItem.dataset})`,
          true,
        );
      }
      if (vItem) {
        void voice.loadDemoVoiceSample(
          vItem.url,
          `${vItem.labelVi} • ${vItem.dataset}`,
        );
      }
    },
    [demoManifest.faces, demoManifest.voices, face, voice],
  );

  const handleAnalyzeVideo = useCallback(
    async (file: File, onProgress: (msg: string) => void) => {
      // Chạy song song phân tích khuôn mặt (video frames) và giọng nói (audio track) để rút ngắn thời gian xử lý
      const [faceRes, audioOk] = await Promise.all([
        face.analyzeVideoFile(file, onProgress),
        voice.uploadAudioFile(file),
      ]);
      return { ...faceRes, audioOk };
    },
    [face, voice],
  );

  const handleVideoFrameTick = useCallback(
    (el: HTMLVideoElement) => {
      void face.analyzeLiveVideoElement(el);
      // Đồng bộ mốc thời gian của nhánh giọng nói theo đúng cảnh quay đang phát/tua của video
      voice.setFileCurrentTime(el.currentTime);
      voice.setIsPlayingFile(!el.paused && !el.ended);
    },
    [face, voice],
  );

  const handleRestoreVideoSummary = useCallback(() => {
    face.restoreVideoSummary();
    voice.setIsPlayingFile(false);
  }, [face, voice]);

  const handleClearVideo = useCallback(() => {
    face.clearTestImage();
    voice.removeUploadedFile();
  }, [face, voice]);

  return (
    <div className="min-h-screen overflow-x-hidden bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-3.5 py-3 sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 text-white shadow-lg shadow-indigo-500/25">
              <BrainCircuit className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-sm font-extrabold tracking-tight text-white sm:text-lg">
                EmotionAI Đa Phương Thức 6 Lớp (`data/` + `results/runs/`)
              </h1>
              <p className="truncate text-[11px] text-slate-400 sm:text-xs">
                1 Mô hình Khuôn mặt (478 Nét Mày–Mắt–Miệng) & 1 Mô hình Giọng nói (Tần số Nốt Trầm–Cao)
              </p>
            </div>
          </div>

          <div className="hidden items-center gap-2 text-xs md:flex">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900 px-3 py-1 text-slate-300">
              <Laptop className="h-3.5 w-3.5 text-indigo-400" />
              Laptop
              <Tablet className="ml-1 h-3.5 w-3.5 text-cyan-400" />
              iPad
              <Smartphone className="ml-1 h-3.5 w-3.5 text-emerald-400" />
              Mobile
            </span>
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-semibold text-emerald-300">
              1 FaceCNN + 1 AudioCNN ONNX
            </span>
          </div>
        </div>
      </header>

      {isInsecureLan && (
        <div className="mx-auto mt-3 max-w-7xl px-3.5 sm:px-6">
          <div className="flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <strong>Truy cập từ Điện thoại / iPad qua Wi-Fi:</strong> Để Safari/Chrome di động cho phép bật Camera & Micro trực tiếp, hãy chạy{' '}
              <code className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-amber-300">
                npm run dev:https
              </code>{' '}
              và mở địa chỉ <code className="font-mono">https://</code>.
            </div>
          </div>
        </div>
      )}

      <main className="mx-auto max-w-7xl px-3.5 py-4 sm:px-6 sm:py-6">
        <div className="mb-5">
          <VideoAnalyzerCard
            onAnalyzeVideo={handleAnalyzeVideo}
            onClearVideo={handleClearVideo}
            onVideoFrameTick={handleVideoFrameTick}
            onRestoreVideoSummary={handleRestoreVideoSummary}
            fusedEmotion={fused.className}
            fusedConfidence={fused.confidence}
            mode={fused.mode}
            faceProbs={face.primaryFace?.probabilities ?? null}
            faceActive={face.faceActive}
            voiceProbs={voice.activeVoiceResult.probabilities}
            voiceActive={voice.activeVoiceResult.active}
            wFace={wFace}
            setWFace={setWFace}
            fusionMethod={fusionMethod}
            setFusionMethod={setFusionMethod}
          />
        </div>
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="flex flex-col gap-5 xl:col-span-7">
            <FaceScannerCard
              viewportRef={face.viewportRef}
              videoRef={face.videoRef}
              canvasRef={face.canvasRef}
              modelStatus={face.modelStatus}
              showContours={face.showContours}
              setShowContours={face.setShowContours}
              error={face.error}
              isCameraOn={face.isCameraOn}
              testImage={face.testImage}
              facingMode={face.facingMode}
              resolution={face.resolution}
              mirror={face.mirror}
              setMirror={face.setMirror}
              inferIntervalMs={face.inferIntervalMs}
              setInferIntervalMs={face.setInferIntervalMs}
              emaAlpha={face.emaAlpha}
              setEmaAlpha={face.setEmaAlpha}
              devices={face.devices}
              selectedDeviceId={face.selectedDeviceId}
              videoFps={face.videoFps}
              aiLatencyMs={face.aiLatencyMs}
              faces={face.faces}
              demoFaces={demoManifest.faces}
              onStartCamera={() => void face.startCamera()}
              onStopCamera={face.stopCamera}
              onInspectImage={(url, title, isCrop) =>
                void face.inspectImageSource(url, title, isCrop)
              }
              onClearTestImage={face.clearTestImage}
              onSwitchFacingMode={() => void face.switchFacingMode()}
              onChangeDevice={(id) => void face.changeDevice(id)}
              onChangeResolution={(res) => void face.changeResolution(res)}
            />

            <VoiceScannerCard
              audioElRef={voice.audioElRef}
              modelState={voice.modelState}
              activeModelName={voice.activeModelName}
              error={voice.error}
              isMicOn={voice.isMicOn}
              isSpeaking={voice.isSpeaking}
              micRms={voice.micRms}
              vadThreshold={voice.vadThreshold}
              setVadThreshold={voice.setVadThreshold}
              voiceLatencyMs={voice.voiceLatencyMs}
              spectrumBars={voice.spectrumBars}
              melPreview={voice.melPreview}
              activePitch={voice.activePitch}
              uploadedFile={voice.uploadedFile}
              isPlayingFile={voice.isPlayingFile}
              setIsPlayingFile={voice.setIsPlayingFile}
              fileCurrentTime={voice.fileCurrentTime}
              setFileCurrentTime={voice.setFileCurrentTime}
              currentFileSegment={voice.currentFileSegment}
              activeVoiceResult={voice.activeVoiceResult}
              demoVoices={demoManifest.voices}
              onStartMic={() => void voice.startMic()}
              onStopMic={voice.stopMic}
              onUploadFile={(f) => void voice.uploadAudioFile(f)}
              onSelectDemoVoice={(url, title) =>
                void voice.loadDemoVoiceSample(url, title)
              }
              onTogglePlayFile={() => void voice.togglePlayUploadedFile()}
              onSeekFile={voice.seekUploadedFile}
              onRemoveFile={voice.removeUploadedFile}
              onStopSpectrum={voice.stopSpectrumAnimation}
            />
          </div>

          <div className="xl:col-span-5">
            <MultimodalFusionPanel
              fusedEmotion={fused.className}
              fusedConfidence={fused.confidence}
              fusedProbabilities={fused.probabilities}
              mode={fused.mode}
              faceProbs={face.primaryFace?.probabilities ?? null}
              faceActive={face.faceActive}
              voiceProbs={voice.activeVoiceResult.probabilities}
              voiceActive={voice.activeVoiceResult.active}
              voiceHoldingLast={Boolean(voice.activeVoiceResult.isHoldingLastVoice)}
              wFace={wFace}
              setWFace={setWFace}
              fusionMethod={fusionMethod}
              setFusionMethod={setFusionMethod}
              runsMetadata={runsMetadata}
              timeline={timeline}
              onClearTimeline={() => setTimeline([])}
              onTriggerPairDemo={handleTriggerPairDemo}
            />
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;

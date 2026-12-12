import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  EmotionKey,
  EmotionProbabilities,
  VoicePitchMetrics,
  VoiceSegmentPrediction,
} from '../types/emotion';
import {
  TARGET_SAMPLE_RATE,
  computeRms,
  decodeAndResampleTo16k,
  downsampleBufferTo16k,
} from '../utils/audioProcessing';
import {
  emaProbabilities,
  topEmotion,
  uniformProbabilities,
} from '../utils/fusionMath';
import { thongDiepLoiThietBi } from '../utils/devicePermissions';

const WINDOW_SAMPLES = 64000; // 4.0s chuẩn AudioCNN
const LIVE_INFER_INTERVAL_MS = 380;
const VAD_HOLDOVER_MS = 1300;

export interface UploadedAudioData {
  name: string;
  url: string;
  isBlobUrl: boolean;
  durationSec: number;
  peaks: number[];
  analyzing: boolean;
  analyzeProgress: { completed: number; total: number };
  overallProbabilities: EmotionProbabilities | null;
  cnnClassName?: EmotionKey;
  cnnConfidence?: number;
  pitch: VoicePitchMetrics | null;
  segments: VoiceSegmentPrediction[];
}

export function useVoiceEmotion() {
  const workerRef = useRef<Worker | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const fileMediaSourceRef = useRef<MediaElementAudioSourceNode | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);

  const ringBufferRef = useRef<Float32Array>(new Float32Array(WINDOW_SAMPLES));
  const ringFilledRef = useRef<number>(0);
  const workerBusyRef = useRef<boolean>(false);
  const lastLiveDispatchRef = useRef<number>(0);
  const lastSpeechMsRef = useRef<number>(0);
  const reqIdRef = useRef<number>(1);
  const activeFileReqRef = useRef<number>(0);
  const liveSmoothRef = useRef<EmotionProbabilities | null>(null);
  const spectrumRafRef = useRef<number | null>(null);
  const lastSpectrumPaintRef = useRef<number>(0);
  const lastRmsPaintRef = useRef<number>(0);

  const [modelState, setModelState] = useState<
    'idle' | 'loading' | 'ready' | 'error'
  >('loading');
  const [activeModelName, setActiveModelName] = useState<string>(
    'AudioCNN 7 Lớp (results/runs/ + data/)',
  );
  const [error, setError] = useState<string | null>(null);

  const [isMicOn, setIsMicOn] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [micRms, setMicRms] = useState<number>(0);
  const [vadThreshold, setVadThreshold] = useState<number>(0.011);
  const [voiceLatencyMs, setVoiceLatencyMs] = useState<number>(0);
  const [spectrumBars, setSpectrumBars] = useState<number[]>(() =>
    Array(40).fill(0.06),
  );
  const [melPreview, setMelPreview] = useState<Uint8Array | null>(null);

  const [liveProbabilities, setLiveProbabilities] =
    useState<EmotionProbabilities | null>(null);
  const [livePitch, setLivePitch] = useState<VoicePitchMetrics | null>(null);
  const [liveCnnTop, setLiveCnnTop] = useState<{
    className: EmotionKey;
    confidence: number;
  } | null>(null);

  const [uploadedFile, setUploadedFile] = useState<UploadedAudioData | null>(
    null,
  );
  const [isPlayingFile, setIsPlayingFile] = useState(false);
  const [fileCurrentTime, setFileCurrentTime] = useState(0);

  useEffect(() => {
    const worker = new Worker(
      new URL('../workers/voiceEmotionWorker.ts', import.meta.url),
      { type: 'module' },
    );
    workerRef.current = worker;

    worker.onmessage = (ev: MessageEvent) => {
      const data = ev.data;
      if (data.type === 'MODEL_READY') {
        setModelState('ready');
        setActiveModelName(String(data.modelId));
      } else if (data.type === 'LIVE_CHUNK_RESULT') {
        workerBusyRef.current = false;
        setVoiceLatencyMs(data.latencyMs);
        if (data.melPreview instanceof Uint8Array) {
          setMelPreview(data.melPreview);
        }
        if (data.pitch) {
          setLivePitch(data.pitch);
        }
        if (data.cnnClassName) {
          setLiveCnnTop({
            className: data.cnnClassName,
            confidence: data.cnnConfidence ?? 0,
          });
        }
        const smoothed = emaProbabilities(
          liveSmoothRef.current,
          data.probabilities,
          0.44,
        );
        liveSmoothRef.current = smoothed;
        setLiveProbabilities(smoothed);
      } else if (data.type === 'FILE_ANALYZE_PROGRESS') {
        if (data.requestId !== activeFileReqRef.current) return;
        setUploadedFile((prev) =>
          prev
            ? {
                ...prev,
                analyzeProgress: {
                  completed: data.completed,
                  total: data.total,
                },
              }
            : null,
        );
      } else if (data.type === 'FILE_ANALYZE_RESULT') {
        if (data.requestId !== activeFileReqRef.current) return;
        workerBusyRef.current = false;
        setVoiceLatencyMs(data.latencyMs ?? 5);
        if (data.melPreview instanceof Uint8Array) {
          setMelPreview(data.melPreview);
        }
        setUploadedFile((prev) =>
          prev
            ? {
                ...prev,
                analyzing: false,
                overallProbabilities: data.overallProbabilities,
                cnnClassName: data.cnnClassName,
                cnnConfidence: data.cnnConfidence,
                pitch: data.pitch ?? null,
                segments: data.segments,
              }
            : null,
        );
      } else if (data.type === 'WORKER_ERROR') {
        workerBusyRef.current = false;
        setModelState('error');
        setError(`Lỗi AudioCNN Worker: ${data.message}`);
      }
    };

    worker.postMessage({ type: 'INIT_MODEL' });
    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  const ensureAudioCtx = useCallback(() => {
    if (!audioCtxRef.current) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      audioCtxRef.current = new Ctx();
    }
    if (audioCtxRef.current.state === 'suspended') {
      void audioCtxRef.current.resume();
    }
    return audioCtxRef.current;
  }, []);

  const stopSpectrumAnimation = useCallback(() => {
    if (spectrumRafRef.current !== null) {
      cancelAnimationFrame(spectrumRafRef.current);
      spectrumRafRef.current = null;
    }
    setSpectrumBars(Array(40).fill(0.06));
  }, []);

  const startSpectrumAnimation = useCallback(() => {
    stopSpectrumAnimation();
    const analyser = analyserRef.current;
    if (!analyser) return;

    const freqData = new Uint8Array(analyser.frequencyBinCount);
    const stepLoop = (now: number) => {
      // Giới hạn cập nhật state React ~15 FPS (66ms) thay vì 60 FPS để tránh re-render toàn bộ App
      if (now - lastSpectrumPaintRef.current >= 66) {
        lastSpectrumPaintRef.current = now;
        analyser.getByteFrequencyData(freqData);
        const count = 40;
        const binStep = Math.max(1, Math.floor((freqData.length * 0.65) / count));
        const next: number[] = [];
        for (let i = 0; i < count; i++) {
          next.push(Math.max(0.06, freqData[i * binStep] / 255));
        }
        setSpectrumBars(next);
      }
      spectrumRafRef.current = requestAnimationFrame(stepLoop);
    };
    spectrumRafRef.current = requestAnimationFrame(stepLoop);
  }, [stopSpectrumAnimation]);

  const processArrayBufferAsAudio = useCallback(
    async (
      arrayBuf: ArrayBuffer,
      displayName: string,
      playbackUrl: string,
      isBlobUrl: boolean,
      isDatasetSample = false,
    ) => {
      const { samples16k, durationSec, peaks } =
        await decodeAndResampleTo16k(arrayBuf);

      setUploadedFile((prev) => {
        if (prev?.isBlobUrl && prev.url !== playbackUrl) {
          URL.revokeObjectURL(prev.url);
        }
        return null;
      });

      if (fileMediaSourceRef.current) {
        fileMediaSourceRef.current.disconnect();
        fileMediaSourceRef.current = null;
      }

      const reqId = reqIdRef.current++;
      activeFileReqRef.current = reqId;
      workerBusyRef.current = true;

      setUploadedFile({
        name: displayName,
        url: playbackUrl,
        isBlobUrl,
        durationSec,
        peaks,
        analyzing: true,
        analyzeProgress: { completed: 0, total: 1 },
        overallProbabilities: null,
        pitch: null,
        segments: [],
      });

      const copy = new Float32Array(samples16k);
      workerRef.current?.postMessage(
        {
          type: 'ANALYZE_UPLOADED_FILE',
          requestId: reqId,
          samples16k: copy,
          durationSec,
          isDatasetSample,
        },
        [copy.buffer],
      );
    },
    [],
  );

  const stopMic = useCallback(
    (saveRecording = false) => {
      stopSpectrumAnimation();

      if (
        mediaRecorderRef.current &&
        mediaRecorderRef.current.state !== 'inactive'
      ) {
        const rec = mediaRecorderRef.current;
        if (saveRecording) {
          rec.onstop = async () => {
            const blob = new Blob(recordedChunksRef.current, {
              type: rec.mimeType || 'audio/webm',
            });
            recordedChunksRef.current = [];
            if (blob.size > 800) {
              const url = URL.createObjectURL(blob);
              const ab = await blob.arrayBuffer();
              await processArrayBufferAsAudio(
                ab,
                `Bản ghi trực tiếp (${new Date().toLocaleTimeString('vi-VN')})`,
                url,
                true,
                false,
              );
            }
          };
        } else {
          rec.onstop = null;
        }
        rec.stop();
      }
      mediaRecorderRef.current = null;

      if (processorRef.current) {
        processorRef.current.disconnect();
        processorRef.current.onaudioprocess = null;
        processorRef.current = null;
      }
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((t) => t.stop());
        micStreamRef.current = null;
      }

      setIsMicOn(false);
      setIsSpeaking(false);
      setMicRms(0);
      liveSmoothRef.current = null;
      setLiveProbabilities(null);
      setLiveCnnTop(null);
      setLivePitch(null);
    },
    [processArrayBufferAsAudio, stopSpectrumAnimation],
  );

  const startMic = useCallback(async () => {
    setError(null);
    if (audioElRef.current && !audioElRef.current.paused) {
      audioElRef.current.pause();
      setIsPlayingFile(false);
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setError(thongDiepLoiThietBi('Micro'));
      return;
    }

    try {
      const ctx = ensureAudioCtx();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          // Tắt AGC để giữ nguyên dải động âm lượng (rất quan trọng để phân biệt Giận dữ vs Buồn/Trung tính)
          autoGainControl: false,
        },
        video: false,
      });
      micStreamRef.current = stream;

      if (typeof MediaRecorder !== 'undefined') {
        try {
          recordedChunksRef.current = [];
          const recorder = new MediaRecorder(stream);
          recorder.ondataavailable = (ev) => {
            if (ev.data.size > 0) recordedChunksRef.current.push(ev.data);
          };
          recorder.start(500);
          mediaRecorderRef.current = recorder;
        } catch {
          mediaRecorderRef.current = null;
        }
      }

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.78;
      analyserRef.current = analyser;

      const processor = ctx.createScriptProcessor(4096, 1, 1);
      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;

      source.connect(analyser);
      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(ctx.destination);
      processorRef.current = processor;

      ringBufferRef.current.fill(0);
      ringFilledRef.current = 0;
      liveSmoothRef.current = null;

      processor.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        const rms = computeRms(input);
        const now = performance.now();
        if (now - lastRmsPaintRef.current >= 80) {
          lastRmsPaintRef.current = now;
          setMicRms(rms);
        }

        const chunk16k = downsampleBufferTo16k(input, ctx.sampleRate);
        const ring = ringBufferRef.current;
        if (chunk16k.length >= ring.length) {
          ring.set(chunk16k.subarray(chunk16k.length - ring.length));
          ringFilledRef.current = ring.length;
        } else {
          ring.copyWithin(0, chunk16k.length);
          ring.set(chunk16k, ring.length - chunk16k.length);
          ringFilledRef.current = Math.min(
            ring.length,
            ringFilledRef.current + chunk16k.length,
          );
        }

        if (rms >= vadThreshold) {
          lastSpeechMsRef.current = now;
        }
        const speakingNow = now - lastSpeechMsRef.current <= VAD_HOLDOVER_MS;
        setIsSpeaking(speakingNow);

        if (
          speakingNow &&
          ringFilledRef.current >= TARGET_SAMPLE_RATE * 0.85 &&
          !workerBusyRef.current &&
          now - lastLiveDispatchRef.current >= LIVE_INFER_INTERVAL_MS &&
          workerRef.current
        ) {
          workerBusyRef.current = true;
          lastLiveDispatchRef.current = now;
          const reqId = reqIdRef.current++;
          const validLen = ringFilledRef.current;
          const sliceStart = ring.length - validLen;
          const copy = new Float32Array(ring.subarray(sliceStart));
          workerRef.current.postMessage(
            {
              type: 'CLASSIFY_LIVE_CHUNK',
              requestId: reqId,
              samples16k: copy,
            },
            [copy.buffer],
          );
        }
      };

      setIsMicOn(true);
      startSpectrumAnimation();
    } catch (err) {
      setError(thongDiepLoiThietBi('Micro', err));
    }
  }, [ensureAudioCtx, startSpectrumAnimation, vadThreshold]);

  const uploadAudioFile = useCallback(
    async (file: File): Promise<boolean> => {
      setError(null);
      if (isMicOn) stopMic(false);
      if (audioElRef.current) audioElRef.current.pause();
      setIsPlayingFile(false);
      setFileCurrentTime(0);

      try {
        const ab = await file.arrayBuffer();
        const url = URL.createObjectURL(file);
        await processArrayBufferAsAudio(ab, file.name, url, true, false);
        return true;
      } catch (err) {
        setError(
          `Không thể đọc tệp "${file.name}": ${
            err instanceof Error ? err.message : String(err)
          }`,
        );
        return false;
      }
    },
    [isMicOn, processArrayBufferAsAudio, stopMic],
  );

  const loadDemoVoiceSample = useCallback(
    async (url: string, labelTitle: string) => {
      setError(null);
      if (isMicOn) stopMic(false);
      if (audioElRef.current) audioElRef.current.pause();
      setIsPlayingFile(false);
      setFileCurrentTime(0);

      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const ab = await res.arrayBuffer();
        await processArrayBufferAsAudio(ab, labelTitle, url, false, true);
      } catch (err) {
        setError(
          `Lỗi nạp mẫu giọng nói: ${
            err instanceof Error ? err.message : String(err)
          }`,
        );
      }
    },
    [isMicOn, processArrayBufferAsAudio, stopMic],
  );

  const togglePlayUploadedFile = useCallback(async () => {
    const el = audioElRef.current;
    if (!el || !uploadedFile) return;

    if (isMicOn) stopMic(false);

    try {
      const ctx = ensureAudioCtx();
      if (!fileMediaSourceRef.current) {
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 1024;
        analyser.smoothingTimeConstant = 0.78;
        analyserRef.current = analyser;

        const mediaSource = ctx.createMediaElementSource(el);
        mediaSource.connect(analyser);
        analyser.connect(ctx.destination);
        fileMediaSourceRef.current = mediaSource;
      }

      if (el.paused) {
        await el.play();
        setIsPlayingFile(true);
        startSpectrumAnimation();
      } else {
        el.pause();
        setIsPlayingFile(false);
        stopSpectrumAnimation();
      }
    } catch (err) {
      setError(
        `Không thể phát âm thanh: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }, [
    ensureAudioCtx,
    isMicOn,
    startSpectrumAnimation,
    stopMic,
    stopSpectrumAnimation,
    uploadedFile,
  ]);

  const seekUploadedFile = useCallback((sec: number) => {
    const el = audioElRef.current;
    if (!el) return;
    el.currentTime = sec;
    setFileCurrentTime(sec);
  }, []);

  const removeUploadedFile = useCallback(() => {
    if (audioElRef.current) {
      audioElRef.current.pause();
    }
    stopSpectrumAnimation();
    if (fileMediaSourceRef.current) {
      fileMediaSourceRef.current.disconnect();
      fileMediaSourceRef.current = null;
    }
    setUploadedFile((prev) => {
      if (prev?.isBlobUrl) URL.revokeObjectURL(prev.url);
      return null;
    });
    setIsPlayingFile(false);
    setFileCurrentTime(0);
  }, [stopSpectrumAnimation]);

  const currentFileSegment = useMemo<VoiceSegmentPrediction | null>(() => {
    if (!uploadedFile || uploadedFile.segments.length === 0) return null;
    const t = fileCurrentTime;
    const matching = uploadedFile.segments.filter(
      (s) => t >= s.startSec && t <= s.endSec,
    );
    if (matching.length > 0) {
      return matching[matching.length - 1];
    }
    return uploadedFile.segments[uploadedFile.segments.length - 1];
  }, [fileCurrentTime, uploadedFile]);

  const activePitch = useMemo<VoicePitchMetrics | null>(() => {
    if (isMicOn && livePitch) return livePitch;
    if (uploadedFile) {
      if (isPlayingFile && currentFileSegment?.pitch) {
        return currentFileSegment.pitch;
      }
      return uploadedFile.pitch;
    }
    return null;
  }, [currentFileSegment, isMicOn, isPlayingFile, livePitch, uploadedFile]);

  const activeVoiceResult = useMemo<{
    active: boolean;
    source: 'mic' | 'file' | 'none';
    isHoldingLastVoice?: boolean;
    probabilities: EmotionProbabilities;
    className: EmotionKey;
    confidence: number;
    cnnClassName?: EmotionKey;
    cnnConfidence?: number;
  }>(() => {
    // Khi Micro đang bật và đã có mẫu giọng nói gần nhất, giữ `active: true`
    // để người dùng kéo thanh trọng số Mặt/Giọng giữa các câu nói vẫn thấy
    // kết quả Hợp nhất (Fusion) phản hồi ngay lập tức thay vì rớt về "Chỉ Mặt".
    if (isMicOn && liveProbabilities) {
      return {
        active: true,
        source: 'mic',
        isHoldingLastVoice: !isSpeaking,
        probabilities: liveProbabilities,
        ...topEmotion(liveProbabilities),
        cnnClassName: liveCnnTop?.className,
        cnnConfidence: liveCnnTop?.confidence,
      };
    }

    if (
      uploadedFile &&
      !uploadedFile.analyzing &&
      uploadedFile.overallProbabilities
    ) {
      const probs =
        isPlayingFile && currentFileSegment
          ? currentFileSegment.probabilities
          : uploadedFile.overallProbabilities;
      return {
        active: true,
        source: 'file',
        probabilities: probs,
        ...topEmotion(probs),
        cnnClassName:
          isPlayingFile && currentFileSegment
            ? currentFileSegment.cnnClassName
            : uploadedFile.cnnClassName,
        cnnConfidence:
          isPlayingFile && currentFileSegment
            ? currentFileSegment.cnnConfidence
            : uploadedFile.cnnConfidence,
      };
    }

    const idle = uniformProbabilities();
    return {
      active: false,
      source: 'none',
      probabilities: idle,
      className: 'neutral',
      confidence: 0,
    };
  }, [
    currentFileSegment,
    isMicOn,
    isPlayingFile,
    isSpeaking,
    liveCnnTop,
    liveProbabilities,
    uploadedFile,
  ]);

  useEffect(() => {
    return () => {
      stopSpectrumAnimation();
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, [stopSpectrumAnimation]);

  return {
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
    startMic,
    stopMic,
    uploadAudioFile,
    loadDemoVoiceSample,
    togglePlayUploadedFile,
    seekUploadedFile,
    removeUploadedFile,
    stopSpectrumAnimation,
  };
}

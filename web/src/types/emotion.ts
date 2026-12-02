export type EmotionKey =
  | 'angry'
  | 'disgust'
  | 'fear'
  | 'happy'
  | 'sad'
  | 'surprise'
  | 'neutral'
  | 'contempt'
  | 'boredom'
  | 'excited';

export const EMOTION_KEYS: EmotionKey[] = [
  'angry',
  'disgust',
  'fear',
  'happy',
  'sad',
  'surprise',
  'neutral',
  'contempt',
  'boredom',
  'excited',
];

export interface EmotionInfo {
  key: EmotionKey;
  labelVi: string;
  labelEn: string;
  emoji: string;
  hex: string;
  barClass: string;
  badgeClass: string;
}

export const EMOTION_INFO: Record<EmotionKey, EmotionInfo> = {
  angry: {
    key: 'angry',
    labelVi: 'Giận dữ',
    labelEn: 'Angry',
    emoji: '😠',
    hex: '#ef4444',
    barClass: 'bg-red-500',
    badgeClass: 'border-red-500/40 bg-red-500/15 text-red-300',
  },
  disgust: {
    key: 'disgust',
    labelVi: 'Ghê tởm',
    labelEn: 'Disgust',
    emoji: '🤢',
    hex: '#84cc16',
    barClass: 'bg-lime-500',
    badgeClass: 'border-lime-500/40 bg-lime-500/15 text-lime-300',
  },
  fear: {
    key: 'fear',
    labelVi: 'Sợ hãi',
    labelEn: 'Fear',
    emoji: '😨',
    hex: '#a855f7',
    barClass: 'bg-purple-500',
    badgeClass: 'border-purple-500/40 bg-purple-500/15 text-purple-300',
  },
  happy: {
    key: 'happy',
    labelVi: 'Vui vẻ',
    labelEn: 'Happy',
    emoji: '😄',
    hex: '#10b981',
    barClass: 'bg-emerald-500',
    badgeClass: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
  },
  sad: {
    key: 'sad',
    labelVi: 'Buồn',
    labelEn: 'Sad',
    emoji: '😢',
    hex: '#3b82f6',
    barClass: 'bg-blue-500',
    badgeClass: 'border-blue-500/40 bg-blue-500/15 text-blue-300',
  },
  surprise: {
    key: 'surprise',
    labelVi: 'Ngạc nhiên',
    labelEn: 'Surprise',
    emoji: '😲',
    hex: '#f59e0b',
    barClass: 'bg-amber-500',
    badgeClass: 'border-amber-500/40 bg-amber-500/15 text-amber-300',
  },
  neutral: {
    key: 'neutral',
    labelVi: 'Trung tính',
    labelEn: 'Neutral',
    emoji: '😐',
    hex: '#94a3b8',
    barClass: 'bg-slate-400',
    badgeClass: 'border-slate-500/40 bg-slate-500/15 text-slate-300',
  },
  contempt: {
    key: 'contempt',
    labelVi: 'Khinh bỉ',
    labelEn: 'Contempt',
    emoji: '😏',
    hex: '#f43f5e',
    barClass: 'bg-rose-500',
    badgeClass: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
  },
  boredom: {
    key: 'boredom',
    labelVi: 'Chán nản',
    labelEn: 'Boredom',
    emoji: '😒',
    hex: '#6366f1',
    barClass: 'bg-indigo-400',
    badgeClass: 'border-indigo-500/40 bg-indigo-500/15 text-indigo-300',
  },
  excited: {
    key: 'excited',
    labelVi: 'Hào hứng',
    labelEn: 'Excited',
    emoji: '🤩',
    hex: '#ec4899',
    barClass: 'bg-pink-500',
    badgeClass: 'border-pink-500/40 bg-pink-500/15 text-pink-300',
  },
};

export type EmotionProbabilities = Record<EmotionKey, number>;

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface FacialContours {
  leftEyebrow: Point2D[];
  rightEyebrow: Point2D[];
  leftEye: Point2D[];
  rightEye: Point2D[];
  noseBridge: Point2D[];
  outerLips: Point2D[];
  innerLips: Point2D[];
}

export interface FacialFeatureMetrics {
  hasMesh: boolean;
  headRollDeg: number;
  browFurrow: number;     // 0..1: độ nhíu / chau lông mày
  browRaise: number;      // 0..1: độ nhướn cao lông mày
  browStateVi: string;
  eyeSquint: number;      // 0..1: độ nheo mắt / căng mí dưới
  eyeWide: number;        // 0..1: độ mở to mắt
  eyeAperture: number;    // 0..1: độ mở mắt trung bình
  eyeStateVi: string;
  mouthSmile: number;     // 0..1: độ kéo khóe miệng cười
  mouthFrown: number;     // 0..1: độ trễ môi / nhăn mũi
  jawOpen: number;        // 0..1: độ mở hàm / miệng
  lipAsymmetry: number;   // 0..1: độ lệch nhếch một bên mép
  mouthStateVi: string;
}

export interface TrackedFace {
  id: number;
  bbox: BoundingBox;
  detectorScore: number;
  className: EmotionKey;
  confidence: number;
  cnnClassName: EmotionKey;
  cnnConfidence: number;
  probabilities: EmotionProbabilities;
  contours?: FacialContours;
  features?: FacialFeatureMetrics;
}

export type FusionMethod = 'geometric' | 'arithmetic';

export type PitchRegister = 'low' | 'mid' | 'high' | 'unvoiced';
export type IntonationTrend = 'rising' | 'falling' | 'dynamic' | 'steady';

export interface VoicePitchMetrics {
  voiced: boolean;
  f0MeanHz: number;
  f0CurrentHz: number;
  f0MinHz: number;
  f0MaxHz: number;
  pitchSpanSemitones: number;
  noteLabel: string;
  minNoteLabel: string;
  maxNoteLabel: string;
  register: PitchRegister;
  registerVi: string;
  intonation: IntonationTrend;
  intonationVi: string;
  spectralCentroidHz: number;
  lowBandRatio: number;
  midBandRatio: number;
  highBandRatio: number;
  pitchContourNorm: number[]; // 32 mốc chuẩn hóa [0..1] (-1 nếu khoảng lặng)
}

export interface VoiceSegmentPrediction {
  startSec: number;
  endSec: number;
  className: EmotionKey;
  confidence: number;
  cnnClassName: EmotionKey;
  cnnConfidence: number;
  probabilities: EmotionProbabilities;
  pitch?: VoicePitchMetrics;
}

export interface TimelineRecord {
  id: string;
  timeLabel: string;
  emotion: EmotionKey;
  confidence: number;
  sourceMode: 'fusion' | 'face' | 'voice';
}

export interface DemoSampleItem {
  id: string;
  emotion: EmotionKey;
  labelVi: string;
  url: string;
  dataset: string;
  runsConfidence: number;
}

export interface DemoManifest {
  faces: DemoSampleItem[];
  voices: DemoSampleItem[];
}

export interface RunsMetadata {
  num_classes?: number;
  combined_sources?: string;
  face_cnn: {
    checkpoint: string;
    architecture: string;
    params: number;
    best_epoch: number;
    mean?: number;
    std?: number;
    input_size?: number;
    test_acc: number;
    test_macro_f1: number;
  };
  audio_cnn: {
    checkpoint: string;
    architecture: string;
    params: number;
    best_epoch: number;
    mean?: number;
    std?: number;
    mel_size?: number;
    test_acc: number;
    test_macro_f1: number;
  };
  fusion: {
    run: string;
    method: string;
    w_face_best: number;
    test_acc: number;
    test_macro_f1: number;
    f1_per_class: Record<EmotionKey, number>;
    curve: Array<{
      w_face: number;
      val_macro_f1_mean: number;
      test_macro_f1_mean: number;
      test_acc_mean: number;
    }>;
  };
}

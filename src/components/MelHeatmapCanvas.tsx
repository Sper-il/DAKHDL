import React, { useEffect, useRef } from 'react';

interface MelHeatmapCanvasProps {
  melPreview: Uint8Array | null;
}

/**
 * Hiển thị trực tiếp bản đồ Mel-Spectrogram (thang màu Magma/Inferno) mà AudioCNN đang nhìn thấy.
 */
export const MelHeatmapCanvas: React.FC<MelHeatmapCanvasProps> = ({
  melPreview,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(64, 64);
    const data = img.data;

    for (let i = 0; i < 64 * 64; i++) {
      const v = melPreview ? melPreview[i] : 14; // 0..255
      const t = v / 255;
      // Bảng màu Magma sắc nét trên nền tối
      const r = Math.min(255, Math.round(255 * Math.pow(t, 0.85)));
      const g = Math.min(255, Math.round(215 * Math.pow(t, 1.85)));
      const b = Math.min(
        255,
        Math.round(90 * Math.sin(Math.PI * Math.min(1, t * 1.15)) + 35 * t),
      );
      const p = i * 4;
      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;
      data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [melPreview]);

  return (
    <div className="flex flex-col items-center gap-1">
      <canvas
        ref={canvasRef}
        width={64}
        height={64}
        className="h-20 w-24 shrink-0 rounded-lg border border-slate-800 bg-slate-950 object-fill"
      />
      <span className="text-[10px] font-medium text-slate-400">
        Mel 128×128
      </span>
    </div>
  );
};

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// Script nằm ở `scripts/` (gốc repo) -> thư mục web client là `web/`
const repoDir = path.resolve(__dirname, '..');
const rootDir = path.join(repoDir, 'web');
const modelsDir = path.join(rootDir, 'public', 'models');
const ortWasmDir = path.join(rootDir, 'public', 'wasm', 'ort');
const mpWasmDir = path.join(rootDir, 'public', 'wasm', 'mediapipe');

fs.mkdirSync(modelsDir, { recursive: true });
fs.mkdirSync(ortWasmDir, { recursive: true });
fs.mkdirSync(mpWasmDir, { recursive: true });

async function downloadWithFallback(urls, destPath, minBytes = 50_000) {
  if (fs.existsSync(destPath) && fs.statSync(destPath).size >= minBytes) {
    console.log(`[OK] Already exists: ${path.basename(destPath)} (${(fs.statSync(destPath).size / 1024 / 1024).toFixed(2)} MB)`);
    return;
  }

  for (const url of urls) {
    try {
      console.log(`Downloading ${url} ...`);
      const res = await fetch(url, { redirect: 'follow' });
      if (!res.ok) {
        console.warn(`  -> HTTP ${res.status} for ${url}`);
        continue;
      }
      const buf = Buffer.from(await res.arrayBuffer());
      if (buf.length < minBytes) {
        console.warn(`  -> File too small (${buf.length} bytes), skipping.`);
        continue;
      }
      fs.writeFileSync(destPath, buf);
      console.log(`[SAVED] ${path.basename(destPath)} (${(buf.length / 1024 / 1024).toFixed(2)} MB)`);
      return;
    } catch (err) {
      console.warn(`  -> Error fetching ${url}: ${err.message}`);
    }
  }
  throw new Error(`Failed to download ${path.basename(destPath)} from all candidate URLs.`);
}

function copyMatchingFiles(srcDir, destDir, exts) {
  if (!fs.existsSync(srcDir)) {
    throw new Error(`Source directory not found: ${srcDir}`);
  }
  let count = 0;
  for (const entry of fs.readdirSync(srcDir)) {
    if (exts.some((ext) => entry.endsWith(ext))) {
      fs.copyFileSync(path.join(srcDir, entry), path.join(destDir, entry));
      count++;
    }
  }
  console.log(`[COPIED] ${count} runtime files from ${path.relative(rootDir, srcDir)} -> ${path.relative(rootDir, destDir)}`);
}

async function main() {
  // 1. Copy ONNX Runtime Web WASM + MJS workers
  copyMatchingFiles(
    path.join(rootDir, 'node_modules', 'onnxruntime-web', 'dist'),
    ortWasmDir,
    ['.wasm', '.mjs']
  );

  // 2. Copy MediaPipe Vision WASM runtime
  copyMatchingFiles(
    path.join(rootDir, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm'),
    mpWasmDir,
    ['.wasm', '.js']
  );

  // 3. Download MediaPipe BlazeFace Short-Range TFLite fallback detector
  await downloadWithFallback(
    [
      'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
    ],
    path.join(modelsDir, 'blaze_face_short_range.tflite'),
    100_000
  );

  // 4. Download MediaPipe FaceLandmarker (478 facial landmarks + 52 blendshapes for eyebrows, eyes, mouth)
  await downloadWithFallback(
    [
      'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    ],
    path.join(modelsDir, 'face_landmarker.task'),
    1_000_000
  );

  // 5. Remove legacy extra face classifier so system uses strictly 1 FaceCNN + 1 AudioCNN
  const legacyHse = path.join(modelsDir, 'enet_b0_8_best_afew.onnx');
  if (fs.existsSync(legacyHse)) {
    fs.unlinkSync(legacyHse);
    console.log('[REMOVED] Legacy extra classifier enet_b0_8_best_afew.onnx');
  }

  console.log('All local AI runtime assets & landmarkers are ready!');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

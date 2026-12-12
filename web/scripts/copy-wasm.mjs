import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, '..');
const ortSrc = path.join(webDir, 'node_modules', 'onnxruntime-web', 'dist', 'ort-wasm-simd-threaded.wasm');
const ortDestDir = path.join(webDir, 'public', 'wasm', 'ort');
const mpSrcDir = path.join(webDir, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const mpDestDir = path.join(webDir, 'public', 'wasm', 'mediapipe');

fs.mkdirSync(ortDestDir, { recursive: true });
fs.mkdirSync(mpDestDir, { recursive: true });

if (fs.existsSync(ortSrc)) {
  fs.copyFileSync(ortSrc, path.join(ortDestDir, 'ort-wasm-simd-threaded.wasm'));
}

if (fs.existsSync(mpSrcDir)) {
  for (const entry of fs.readdirSync(mpSrcDir)) {
    if (entry.endsWith('.wasm') || entry.endsWith('.js')) {
      fs.copyFileSync(path.join(mpSrcDir, entry), path.join(mpDestDir, entry));
    }
  }
}

console.log('[prebuild] Copied ONNX WASM & MediaPipe runtime assets to public/wasm/');

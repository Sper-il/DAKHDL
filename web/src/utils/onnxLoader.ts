import * as ort from 'onnxruntime-web/wasm';

const MODEL_CACHE_NAME = 'emotion-ai-onnx-cache-v2';
const LEGACY_CACHE_NAMES = ['emotion-ai-onnx-cache-v1'];
const ORT_WASM_URL = '/wasm/ort/ort-wasm-simd-threaded.wasm';

let ortConfigured = false;
const inflightFetches = new Map<string, Promise<Uint8Array>>();

/**
 * Cấu hình ONNX Runtime Web (bản thuần WASM `onnxruntime-web/wasm`) tối ưu tốc độ khởi tạo:
 * - Bản `/wasm` dùng `ort.wasm.bundle.min.mjs` (77 KB thay vì 418 KB) và chỉ nạp
 *   `ort-wasm-simd-threaded.wasm` (~14.8 MB thay vì bản JSEP ~29.5 MB).
 * - Gán `wasmPaths` dạng object `{ wasm: ... }` chỉ ghi đè đường dẫn file `.wasm` (fetch),
 *   không dynamic-import `.mjs` trong `public/` nên tương thích hoàn toàn với Vite 6
 *   và khớp đúng URL `<link rel="preload">` trong `index.html` để trình duyệt dùng
 *   `WebAssembly.instantiateStreaming` ngay khi đang tải.
 */
function configureOrtWasm(): void {
  if (!ortConfigured) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = {
      wasm: ORT_WASM_URL,
    };
    ortConfigured = true;

    // Dọn cache cũ (model FP32 45 MB) ở chế độ nền
    if (typeof caches !== 'undefined' && typeof caches.delete === 'function') {
      for (const oldName of LEGACY_CACHE_NAMES) {
        void caches.delete(oldName).catch(() => undefined);
      }
    }
  }
}

/**
 * Tải file ONNX kèm bộ nhớ đệm Cache API của trình duyệt.
 * - Lần nạp sau đọc thẳng từ ổ đĩa/cache nội bộ thay vì tải lại qua mạng/Vite.
 * - Dùng `new Response(buf)` thay cho `res.clone()` để tránh nhân đôi bộ nhớ khi tải lần đầu.
 */
async function fetchModelBytesCached(url: string): Promise<Uint8Array> {
  const existing = inflightFetches.get(url);
  if (existing) return existing;

  const task = (async () => {
    const canUseCache =
      typeof caches !== 'undefined' && typeof caches.open === 'function';

    if (canUseCache) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        const cached = await cache.match(url);
        if (cached && cached.ok) {
          const buf = await cached.arrayBuffer();
          if (buf.byteLength > 1024) {
            return new Uint8Array(buf);
          }
        }

        const res = await fetch(url, { cache: 'force-cache' });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} khi tải ${url}`);
        }
        const buf = await res.arrayBuffer();
        if (buf.byteLength > 1024) {
          const toCache = new Response(buf, {
            headers: { 'Content-Type': 'application/octet-stream' },
          });
          void cache.put(url, toCache).catch(() => undefined);
        }
        return new Uint8Array(buf);
      } catch {
        // Fallback sang fetch thường nếu Cache API bị giới hạn (ví dụ HTTP/Private mode)
      }
    }

    const res = await fetch(url, { cache: 'force-cache' });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} khi tải ${url}`);
    }
    return new Uint8Array(await res.arrayBuffer());
  })();

  inflightFetches.set(url, task);
  try {
    return await task;
  } finally {
    inflightFetches.delete(url);
  }
}

/**
 * Khởi tạo InferenceSession nhanh:
 * - Đọc từ Cache API nếu đã tải trước đó.
 * - Dùng `graphOptimizationLevel: 'basic'` để constant-fold `DequantizeLinear`/`Cast`
 *   một lần duy nhất lúc khởi tạo (~5 ms) và giữ tốc độ suy luận FP32 SIMD tối đa.
 */
export async function createFastOnnxSession(
  modelUrl: string,
): Promise<{ session: ort.InferenceSession; loadMs: number }> {
  const t0 = performance.now();
  configureOrtWasm();
  const modelBytes = await fetchModelBytesCached(modelUrl);

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'basic',
    enableMemPattern: true,
    enableCpuMemArena: true,
  });

  const loadMs = Math.max(1, Math.round(performance.now() - t0));
  return { session, loadMs };
}

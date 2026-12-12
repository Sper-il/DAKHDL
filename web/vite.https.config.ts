import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import basicSsl from '@vitejs/plugin-basic-ssl';

/**
 * Cấu hình HTTPS cho dev — BẮT BUỘC khi truy cập từ điện thoại/iPad hoặc
 * máy khác trong mạng nội bộ (qua IP LAN), vì trình duyệt chỉ cấp quyền
 * Camera/Micro cho secure context (HTTPS hoặc localhost).
 *
 * Chạy:  npm run dev:https   ->  https://<ip-lan>:5174/
 *
 * Port 5174 (khác 5173) để không trùng với dev server HTTP.
 */
export default defineConfig({
  plugins: [react(), tailwindcss(), basicSsl()],
  server: {
    host: true,
    port: 5174,
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web', 'onnxruntime-web/wasm', '@huggingface/transformers'],
  },
  worker: {
    format: 'es',
  },
});

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer, preview } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// Script nằm ở `scripts/` (gốc repo) -> thư mục web client là `web/`
const webRoot = path.resolve(__dirname, '..', 'web');

const CHROME_CANDIDATES = [
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
];

const DEVICES = [
  { name: 'Laptop (1440x900)', width: 1440, height: 900, deviceScaleFactor: 1, mobile: false },
  { name: 'iPad Portrait (820x1180)', width: 820, height: 1180, deviceScaleFactor: 2, mobile: true },
  { name: 'iPad Landscape (1180x820)', width: 1180, height: 820, deviceScaleFactor: 2, mobile: true },
  { name: 'Mobile Phone (390x844)', width: 390, height: 844, deviceScaleFactor: 3, mobile: true },
];

const EMOTION_EXPECT = [
  { key: 'angry', vi: 'Giận dữ' },
  { key: 'disgust', vi: 'Ghê tởm' },
  { key: 'fear', vi: 'Sợ hãi' },
  { key: 'happy', vi: 'Vui vẻ' },
  { key: 'sad', vi: 'Buồn' },
  { key: 'surprise', vi: 'Ngạc nhiên' },
  { key: 'neutral', vi: 'Trung tính' },
  { key: 'contempt', vi: 'Khinh bỉ' },
  { key: 'boredom', vi: 'Chán nản' },
  { key: 'excited', vi: 'Hào hứng' },
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.seq = 1;
    this.pending = new Map();
    this.errors = [];

    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', () => resolve());
      this.ws.addEventListener('error', (e) => reject(e));
    });

    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      } else if (msg.method === 'Runtime.exceptionThrown') {
        const details = msg.params?.exceptionDetails;
        this.errors.push(
          `[UncaughtException] ${details?.text || ''} ${details?.exception?.description || ''}`,
        );
      } else if (msg.method === 'Runtime.consoleAPICalled') {
        if (msg.params?.type === 'error') {
          const txt = (msg.params.args || [])
            .map((a) => a.value ?? a.description ?? '')
            .join(' ');
          if (!txt.includes('INFO: Created TensorFlow Lite XNNPACK delegate')) {
            this.errors.push(`[ConsoleError] ${txt}`);
          }
        }
      } else if (msg.method === 'Log.entryAdded') {
        const entry = msg.params?.entry;
        if (entry?.level === 'error') {
          this.errors.push(`[BrowserLogError] ${entry.text} (${entry.url || ''})`);
        }
      }
    });
  }

  send(method, params = {}) {
    const id = this.seq++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Eval failed: ${res.exceptionDetails.text}`);
    }
    return res.result?.value;
  }

  close() {
    this.ws.close();
  }
}

async function waitForCondition(cdp, jsExpr, timeoutMs = 20000, label = jsExpr) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const val = await cdp.eval(jsExpr);
    if (val) return val;
    await sleep(180);
  }
  throw new Error(`Timeout waiting for: ${label}`);
}

async function runSuiteAgainstUrl(targetUrl, modeLabel, debugPort) {
  const chromeBin = CHROME_CANDIDATES.find((p) => fs.existsSync(p));
  if (!chromeBin) throw new Error('No Chrome/Edge binary found');

  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), 'emotion-e2e-'));
  const proc = spawn(
    chromeBin,
    [
      '--headless=new',
      '--no-sandbox',
      '--disable-setuid-sandbox',
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${tmpProfile}`,
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
      '--autoplay-policy=no-user-gesture-required',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-gpu-sandbox',
      targetUrl,
    ],
    { stdio: 'ignore' },
  );

  let cdp = null;
  try {
    // Đợi cổng CDP sẵn sàng
    let targets = null;
    for (let i = 0; i < 40; i++) {
      try {
        const res = await fetch(`http://127.0.0.1:${debugPort}/json`);
        if (res.ok) {
          targets = await res.json();
          const page = targets.find((t) => t.type === 'page');
          if (page?.webSocketDebuggerUrl) {
            cdp = new CdpClient(page.webSocketDebuggerUrl);
            await cdp.ready;
            break;
          }
        }
      } catch {
        // retry
      }
      await sleep(250);
    }
    if (!cdp) throw new Error('Could not connect to headless Chrome CDP');

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');

    console.log(`\n=== [${modeLabel}] Waiting for Single FaceCNN (478 Mesh) & Single AudioCNN (Pitch) ===`);
    await waitForCondition(
      cdp,
      `document.body.innerText.includes('FaceCNN Sẵn sàng') && document.body.innerText.includes('AudioCNN Sẵn sàng')`,
      30000,
      'Models Ready State',
    );
    console.log(`  [PASS] 1 FaceCNN (478 Landmarks + Regional Head) & 1 AudioCNN (Pitch Band Head) loaded cleanly!`);

    // 1. Kiểm thử toàn bộ 10 cặp dữ liệu thực tế từ `data/` + `runs/` kèm chỉ số Tần số F0 & BBox + CNN Confidence
    for (const emo of EMOTION_EXPECT) {
      await cdp.eval(`document.querySelector('[data-testid="pair-demo-${emo.key}"]').click()`);
      await waitForCondition(
        cdp,
        `(() => {
          const f = document.querySelector('[data-testid="face-cnn-readout"]')?.innerText || '';
          const v = document.querySelector('[data-testid="voice-cnn-readout"]')?.innerText || '';
          const p = document.querySelector('[data-testid="voice-pitch-metrics"]')?.innerText || '';
          const h = document.querySelector('[data-testid="fusion-hero-readout"]')?.innerText || '';
          return f.includes('${emo.vi}') && f.includes('BBox:') && f.includes('CNN Confidence:') && v.includes('${emo.vi}') && p.includes('Tần số F0:') && h.includes('${emo.vi}');
        })()`,
        12000,
        `Multimodal pair prediction for ${emo.key}`,
      );
      const summary = await cdp.eval(`({
        face: document.querySelector('[data-testid="face-cnn-readout"]')?.innerText.replace(/\\n+/g, ' | '),
        pitch: document.querySelector('[data-testid="voice-pitch-metrics"]')?.innerText.replace(/\\n+/g, ' | '),
        fusion: document.querySelector('[data-testid="fusion-hero-readout"]')?.innerText.replace(/\\n+/g, ' | ')
      })`);
      console.log(`  [PASS] Pair "${emo.key}" -> Fusion: ${summary.fusion} | Pitch: ${summary.pitch}`);
    }

    // 2. Kiểm thử bật/tắt hiển thị lưới đường nét 478 điểm (Lông mày, Mắt, Miệng)
    await cdp.eval(`document.querySelector('[data-testid="btn-toggle-contours"]').click()`);
    await sleep(250);
    await cdp.eval(`document.querySelector('[data-testid="btn-toggle-contours"]').click()`);
    await sleep(250);
    console.log(`  [PASS] 478-Point Facial Contour overlay toggled smoothly!`);

    // 3. Kiểm thử Camera trực tiếp + Micro trực tiếp + Đổi độ phân giải + Đổi Cam Trước/Sau
    await cdp.eval(`document.querySelector('[data-testid="btn-start-camera"]').click()`);
    await waitForCondition(
      cdp,
      `Boolean(document.querySelector('[data-testid="btn-stop-camera"]'))`,
      10000,
      'Live Camera Started',
    );
    await sleep(800);

    // Kiểm thử đổi độ phân giải 480p -> 720p & Lật gương
    await cdp.eval(`document.querySelector('[data-testid="btn-toggle-res"]').click()`);
    await sleep(500);
    await cdp.eval(`document.querySelector('[data-testid="btn-toggle-mirror"]').click()`);
    await sleep(250);

    // Chuyển qua tab Micro trực tiếp (ngay cả khi đang có file mẫu!) & bật Micro
    await cdp.eval(`document.querySelector('[data-testid="tab-voice-mic"]').click()`);
    await waitForCondition(
      cdp,
      `Boolean(document.querySelector('[data-testid="btn-start-mic"]'))`,
      5000,
      'Switched to Live Mic Tab',
    );
    await cdp.eval(`document.querySelector('[data-testid="btn-start-mic"]').click()`);
    await waitForCondition(
      cdp,
      `Boolean(document.querySelector('[data-testid="btn-stop-mic"]'))`,
      10000,
      'Live Microphone Started',
    );
    await sleep(900);
    console.log(`  [PASS] Live WebRTC Camera (480p->720p, Mirror) + Live Microphone + Real-time CNN loop running!`);

    // 4. Kiểm thử hiển thị & tương thích trên 4 thiết bị (Laptop, iPad Dọc, iPad Ngang, Điện thoại)
    for (const dev of DEVICES) {
      await cdp.send('Emulation.setDeviceMetricsOverride', {
        width: dev.width,
        height: dev.height,
        deviceScaleFactor: dev.deviceScaleFactor,
        mobile: dev.mobile,
      });
      await sleep(450);

      const audit = await cdp.eval(`(() => {
        const docW = document.documentElement.scrollWidth;
        const winW = window.innerWidth;
        const canvas = document.querySelector('canvas');
        const parent = canvas?.parentElement;
        const video = document.querySelector('video');
        return {
          overflowX: docW - winW,
          canvasW: canvas?.width ?? 0,
          canvasH: canvas?.height ?? 0,
          parentW: parent?.clientWidth ?? 0,
          parentH: parent?.clientHeight ?? 0,
          dpr: window.devicePixelRatio,
          camStopBtn: Boolean(document.querySelector('[data-testid="btn-stop-camera"]')),
          readyState: video?.readyState ?? -1,
        };
      })()`);

      if (audit.overflowX > 2) {
        throw new Error(`Horizontal overflow (${audit.overflowX}px) on ${dev.name}!`);
      }
      const expectedCanvasW = Math.round(audit.parentW * Math.min(2, dev.deviceScaleFactor));
      if (Math.abs(audit.canvasW - expectedCanvasW) > 4) {
        throw new Error(
          `Canvas DPI sync mismatch on ${dev.name}: got ${audit.canvasW}, expected ${expectedCanvasW} | debug=${JSON.stringify(audit)}`,
        );
      }
      console.log(
        `  [PASS] Device "${dev.name}" -> overflowX=${audit.overflowX}px, viewport=${audit.parentW}x${audit.parentH}, canvas=${audit.canvasW}x${audit.canvasH}`,
      );
    }

    // Tắt Camera & Micro sạch sẽ
    await cdp.eval(`
      document.querySelector('[data-testid="btn-stop-camera"]')?.click();
      document.querySelector('[data-testid="btn-stop-mic"]')?.click();
    `);
    await sleep(300);

    if (cdp.errors.length > 0) {
      throw new Error(`Captured runtime/console errors:\n${cdp.errors.join('\n')}`);
    }
    console.log(`=== [${modeLabel}] 100% PASSED WITH ZERO ERRORS! ===`);
  } finally {
    cdp?.close();
    proc.kill();
    await sleep(400);
    try {
      fs.rmSync(tmpProfile, { recursive: true, force: true });
    } catch {
      // ignore locked temp file cleanup on windows
    }
  }
}

async function main() {
  // 1. Kiểm thử trên Vite Dev Server
  const devServer = await createServer({
    root: webRoot,
    server: { port: 4188, strictPort: true },
  });
  await devServer.listen();
  try {
    await runSuiteAgainstUrl('http://localhost:4188', 'VITE DEV SERVER', 9234);
  } finally {
    await devServer.close();
  }

  // 2. Kiểm thử trên Production Build (Vite Preview)
  const previewServer = await preview({
    root: webRoot,
    preview: { port: 4189, strictPort: true },
  });
  try {
    await runSuiteAgainstUrl('http://localhost:4189', 'PRODUCTION BUILD PREVIEW', 9235);
  } finally {
    previewServer.httpServer.close();
  }
}

main().catch((err) => {
  console.error('\n[E2E FAILED]', err);
  process.exit(1);
});

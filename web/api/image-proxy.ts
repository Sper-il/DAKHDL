import type { IncomingMessage, ServerResponse } from 'node:http';

const MAX_BYTES = 10 * 1024 * 1024; // 10 MB

function isPrivateHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  if (
    h === 'localhost' ||
    h === '127.0.0.1' ||
    h === '0.0.0.0' ||
    h === '::1' ||
    h.endsWith('.local')
  ) {
    return true;
  }
  const ipv4 = h.match(/^(\d+)\.(\d+)\.(\d+)\.(\d+)$/);
  if (ipv4) {
    const a = Number(ipv4[1]);
    const b = Number(ipv4[2]);
    if (a === 10 || a === 127 || a === 0) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
  }
  return false;
}

export default async function handler(
  req: IncomingMessage & { query?: Record<string, string | string[]> },
  res: ServerResponse,
): Promise<void> {
  try {
    const urlObj = new URL(req.url ?? '/', 'http://localhost');
    const rawTarget = urlObj.searchParams.get('url') ?? '';
    if (!rawTarget) {
      res.statusCode = 400;
      res.end('Missing url parameter');
      return;
    }

    let target: URL;
    try {
      target = new URL(rawTarget);
    } catch {
      res.statusCode = 400;
      res.end('Invalid url');
      return;
    }

    if ((target.protocol !== 'http:' && target.protocol !== 'https:') || isPrivateHost(target.hostname)) {
      res.statusCode = 403;
      res.end('Blocked URL');
      return;
    }

    const upstream = await fetch(target.toString(), {
      headers: {
        'User-Agent': 'Mozilla/5.0 (compatible; EmotionFusionProxy/1.0)',
        Accept: 'image/*,*/*;q=0.8',
      },
      redirect: 'follow',
    });

    if (!upstream.ok) {
      res.statusCode = upstream.status;
      res.end(`Upstream error ${upstream.status}`);
      return;
    }

    const contentType = upstream.headers.get('content-type') || 'image/jpeg';
    if (!contentType.toLowerCase().startsWith('image/')) {
      res.statusCode = 415;
      res.end('URL did not return an image');
      return;
    }

    const buf = Buffer.from(await upstream.arrayBuffer());
    if (buf.byteLength > MAX_BYTES) {
      res.statusCode = 413;
      res.end('Image too large');
      return;
    }

    res.statusCode = 200;
    res.setHeader('Content-Type', contentType);
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Cache-Control', 'public, max-age=3600');
    res.end(buf);
  } catch (err) {
    res.statusCode = 500;
    res.end(err instanceof Error ? err.message : 'Proxy error');
  }
}

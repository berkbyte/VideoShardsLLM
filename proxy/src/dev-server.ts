/**
 * Local mock CORS + Range server for end-to-end testing.
 * Serves MP4 shards and manifest.json from ../encoder/output/ and ../encoder/test_output/
 * with full HTTP Range / Accept-Ranges / Content-Range and CORS headers.
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const OUTPUT_DIR = path.join(REPO_ROOT, "encoder", "output");
const TEST_OUTPUT_DIR = path.join(REPO_ROOT, "encoder", "test_output");
const PORT = Number(process.env.PORT || 8787);

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Range, Content-Type, Accept",
  "Access-Control-Expose-Headers":
    "Accept-Ranges, Content-Range, Content-Length, Content-Type, ETag",
};

function contentTypeFor(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === ".mp4") return "video/mp4";
  if (ext === ".json") return "application/json; charset=utf-8";
  if (ext === ".bin") return "application/octet-stream";
  return "application/octet-stream";
}

function safeResolve(baseDir: string, relPath: string): string | null {
  const normalized = path.normalize(relPath).replace(/^(\.\.(\/|\\|$))+/, "");
  const full = path.resolve(baseDir, normalized);
  if (!full.startsWith(path.resolve(baseDir))) {
    return null;
  }
  return full;
}

function serveFileWithRange(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  filePath: string
): void {
  if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    res.writeHead(404, { ...CORS_HEADERS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "File not found", path: filePath }));
    return;
  }

  const stat = fs.statSync(filePath);
  const total = stat.size;
  const contentType = contentTypeFor(filePath);
  const rangeHeader = req.headers.range;

  if (rangeHeader) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
    if (!match) {
      res.writeHead(416, {
        ...CORS_HEADERS,
        "Content-Range": `bytes */${total}`,
      });
      res.end();
      return;
    }

    let start = match[1] ? parseInt(match[1], 10) : 0;
    let end = match[2] ? parseInt(match[2], 10) : total - 1;
    if (!match[1] && match[2]) {
      // suffix range bytes=-N
      const suffix = parseInt(match[2], 10);
      start = Math.max(0, total - suffix);
      end = total - 1;
    }
    if (start >= total || end >= total || start > end) {
      res.writeHead(416, {
        ...CORS_HEADERS,
        "Content-Range": `bytes */${total}`,
      });
      res.end();
      return;
    }

    const chunkSize = end - start + 1;
    res.writeHead(206, {
      ...CORS_HEADERS,
      "Content-Type": contentType,
      "Content-Length": String(chunkSize),
      "Content-Range": `bytes ${start}-${end}/${total}`,
      "Accept-Ranges": "bytes",
    });

    if (req.method === "HEAD") {
      res.end();
      return;
    }
    fs.createReadStream(filePath, { start, end }).pipe(res);
    return;
  }

  res.writeHead(200, {
    ...CORS_HEADERS,
    "Content-Type": contentType,
    "Content-Length": String(total),
    "Accept-Ranges": "bytes",
  });

  if (req.method === "HEAD") {
    res.end();
    return;
  }
  fs.createReadStream(filePath).pipe(res);
}

const server = http.createServer((req, res) => {
  if (!req.url) {
    res.writeHead(400, CORS_HEADERS);
    res.end();
    return;
  }

  if (req.method === "OPTIONS") {
    res.writeHead(204, CORS_HEADERS);
    res.end();
    return;
  }

  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
  const pathname = decodeURIComponent(url.pathname);

  if (pathname === "/health") {
    res.writeHead(200, { ...CORS_HEADERS, "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        ok: true,
        mode: "local-dev-server",
        outputDir: OUTPUT_DIR,
        testOutputDir: TEST_OUTPUT_DIR,
      })
    );
    return;
  }

  // Mock /api/tweet?id=local-dev -> returns local manifest text and video URLs
  if (pathname === "/api/tweet") {
    const id = url.searchParams.get("id") || "dev";
    const profile = id === "prod" ? "prod" : "dev";
    const manifestPath = path.join(OUTPUT_DIR, profile, "manifest.json");
    if (!fs.existsSync(manifestPath)) {
      res.writeHead(404, { ...CORS_HEADERS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: `Manifest not found for ${profile}` }));
      return;
    }
    const text = fs.readFileSync(manifestPath, "utf-8");
    const parsed = JSON.parse(text);
    const videos = (parsed.shards || []).map(
      (s: { video: string }) => `http://127.0.0.1:${PORT}/${profile}/${s.video}`
    );
    res.writeHead(200, { ...CORS_HEADERS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ id, text, videos, proxied_videos: videos }));
    return;
  }

  // Serve /test/* from encoder/test_output/
  if (pathname.startsWith("/test/")) {
    const rel = pathname.slice("/test/".length);
    const full = safeResolve(TEST_OUTPUT_DIR, rel);
    if (!full) {
      res.writeHead(403, CORS_HEADERS);
      res.end();
      return;
    }
    serveFileWithRange(req, res, full);
    return;
  }

  // Serve everything else from encoder/output/
  const rel = pathname.replace(/^\/+/, "");
  const full = safeResolve(OUTPUT_DIR, rel);
  if (!full) {
    res.writeHead(403, CORS_HEADERS);
    res.end();
    return;
  }
  serveFileWithRange(req, res, full);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`[dev-server] Serving encoder/output & encoder/test_output on http://127.0.0.1:${PORT}`);
});

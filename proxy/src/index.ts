/**
 * X-Native Local LLM — Stateless Cloudflare Worker CORS & X Syndication Proxy
 *
 * - Never stores model files or weights.
 * - Strict hostname allowlist: video.twimg.com, cdn.syndication.twimg.com, pbs.twimg.com
 * - Preserves Range / Accept-Ranges / Content-Range for parallel chunked MP4 fetching.
 * - /api/tweet?id=<tweetId> resolves tweet text (manifest) and highest-quality MP4 variant URLs.
 */

const ALLOWED_HOSTS = new Set([
  "video.twimg.com",
  "cdn.syndication.twimg.com",
  "pbs.twimg.com",
]);

function corsHeaders(origin = "*"): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range, Content-Type, Accept",
    "Access-Control-Expose-Headers":
      "Accept-Ranges, Content-Range, Content-Length, Content-Type, ETag",
    "Access-Control-Max-Age": "86400",
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...corsHeaders(),
    },
  });
}

function syndicationToken(tweetId: string): string {
  return ((Number(tweetId) / 1e15) * Math.PI)
    .toString(36)
    .replace(/(0+|\.)/g, "");
}

interface SyndicationVariant {
  bitrate?: number;
  content_type?: string;
  type?: string;
  url?: string;
  src?: string;
}

interface SyndicationMedia {
  type?: string;
  video_info?: {
    variants?: SyndicationVariant[];
  };
}

interface SyndicationTweet {
  id_str?: string;
  text?: string;
  full_text?: string;
  note_tweet?: {
    text?: string;
  };
  video?: {
    variants?: SyndicationVariant[];
  };
  mediaDetails?: SyndicationMedia[];
}

function extractBestMp4Urls(tweet: SyndicationTweet): string[] {
  const urls: string[] = [];

  const pickBest = (variants?: SyndicationVariant[]): string | null => {
    if (!Array.isArray(variants)) return null;
    const mp4s = variants
      .filter((v) => {
        const ct = v.content_type || v.type || "";
        const u = v.url || v.src || "";
        return ct.includes("video/mp4") || u.includes(".mp4");
      })
      .sort((a, b) => (b.bitrate ?? 0) - (a.bitrate ?? 0));
    const best = mp4s[0];
    return best ? best.url || best.src || null : null;
  };

  if (Array.isArray(tweet.mediaDetails)) {
    for (const m of tweet.mediaDetails) {
      const best = pickBest(m.video_info?.variants);
      if (best && !urls.includes(best)) urls.push(best);
    }
  }

  const topBest = pickBest(tweet.video?.variants);
  if (topBest && !urls.includes(topBest)) {
    urls.push(topBest);
  }

  return urls;
}

async function handleTweetLookup(url: URL, workerOrigin: string): Promise<Response> {
  const id = url.searchParams.get("id")?.trim();
  if (!id || !/^\d{1,25}$/.test(id)) {
    return jsonResponse({ error: "Invalid or missing numeric tweet id" }, 400);
  }

  const token = syndicationToken(id);
  const upstreamUrl = `https://cdn.syndication.twimg.com/tweet-result?id=${encodeURIComponent(
    id
  )}&lang=en&token=${encodeURIComponent(token)}`;

  const upstream = await fetch(upstreamUrl, {
    headers: {
      "User-Agent": "Mozilla/5.0 (compatible; XNativeLLMProxy/1.0)",
      Accept: "application/json",
    },
  });

  if (!upstream.ok) {
    return jsonResponse(
      { error: "Upstream syndication lookup failed", status: upstream.status },
      upstream.status === 404 ? 404 : 502
    );
  }

  const tweet = (await upstream.json()) as SyndicationTweet;
  const text = tweet.note_tweet?.text || tweet.full_text || tweet.text || "";
  const mp4Urls = extractBestMp4Urls(tweet);
  const proxiedVideos = mp4Urls.map(
    (u) => `${workerOrigin}/proxy?url=${encodeURIComponent(u)}`
  );

  return jsonResponse({
    id,
    text,
    videos: mp4Urls,
    proxied_videos: proxiedVideos,
  });
}

async function handleProxy(request: Request, url: URL): Promise<Response> {
  const targetParam = url.searchParams.get("url");
  if (!targetParam) {
    return jsonResponse({ error: "Missing ?url= parameter" }, 400);
  }

  let targetUrl: URL;
  try {
    targetUrl = new URL(targetParam);
  } catch {
    return jsonResponse({ error: "Malformed target URL" }, 400);
  }

  if (targetUrl.protocol !== "https:" || !ALLOWED_HOSTS.has(targetUrl.hostname)) {
    return jsonResponse(
      {
        error: "Host not in allowlist",
        allowed_hosts: Array.from(ALLOWED_HOSTS),
      },
      403
    );
  }

  const upstreamHeaders = new Headers();
  const range = request.headers.get("Range");
  if (range) {
    upstreamHeaders.set("Range", range);
  }
  const ifNoneMatch = request.headers.get("If-None-Match");
  if (ifNoneMatch) {
    upstreamHeaders.set("If-None-Match", ifNoneMatch);
  }
  upstreamHeaders.set("User-Agent", "Mozilla/5.0 (compatible; XNativeLLMProxy/1.0)");

  const upstream = await fetch(targetUrl.toString(), {
    method: request.method === "HEAD" ? "HEAD" : "GET",
    headers: upstreamHeaders,
    redirect: "follow",
  });

  const respHeaders = new Headers(corsHeaders());
  const passthrough = [
    "content-type",
    "content-length",
    "content-range",
    "accept-ranges",
    "etag",
    "last-modified",
    "cache-control",
  ];
  for (const h of passthrough) {
    const val = upstream.headers.get(h);
    if (val !== null) {
      respHeaders.set(h, val);
    }
  }
  if (!respHeaders.has("accept-ranges")) {
    respHeaders.set("accept-ranges", "bytes");
  }

  return new Response(request.method === "HEAD" ? null : upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: respHeaders,
  });
}

export default {
  async fetch(request: Request): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders() });
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResponse({ error: "Method not allowed" }, 405);
    }

    const url = new URL(request.url);

    if (url.pathname === "/health") {
      return jsonResponse({
        ok: true,
        service: "x-native-llm-proxy",
        allowlist: Array.from(ALLOWED_HOSTS),
      });
    }

    if (url.pathname === "/api/tweet") {
      return handleTweetLookup(url, url.origin);
    }

    if (url.pathname === "/proxy" || url.pathname === "/") {
      if (url.searchParams.has("url")) {
        return handleProxy(request, url);
      }
      return jsonResponse({
        service: "x-native-llm-proxy",
        endpoints: [
          "/health",
          "/api/tweet?id=<tweet_id>",
          "/proxy?url=<allowlisted_https_url>",
        ],
      });
    }

    return jsonResponse({ error: "Not found" }, 404);
  },
};

/**
 * Cloudflare Pages Function: /api/tweet?id=<tweetId>
 * Stateless X syndication lookup returning tweet text (manifest) + best MP4 variant URLs.
 */

function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range, Content-Type, Accept",
    "Access-Control-Expose-Headers":
      "Accept-Ranges, Content-Range, Content-Length, Content-Type, ETag",
  };
}

function jsonResp(body: unknown, status = 200): Response {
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

interface Variant {
  bitrate?: number;
  content_type?: string;
  type?: string;
  url?: string;
  src?: string;
}

interface TweetPayload {
  text?: string;
  full_text?: string;
  note_tweet?: { text?: string };
  video?: { variants?: Variant[] };
  mediaDetails?: Array<{ video_info?: { variants?: Variant[] } }>;
}

function extractBestMp4Urls(tweet: TweetPayload): string[] {
  const urls: string[] = [];
  const pickBest = (variants?: Variant[]): string | null => {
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
  if (topBest && !urls.includes(topBest)) urls.push(topBest);
  return urls;
}

export const onRequest = async (context: { request: Request }): Promise<Response> => {
  const { request } = context;
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders() });
  }
  const url = new URL(request.url);
  const id = url.searchParams.get("id")?.trim();
  if (!id || !/^\d{1,25}$/.test(id)) {
    return jsonResp({ error: "Invalid or missing numeric tweet id" }, 400);
  }

  const token = syndicationToken(id);
  const upstreamUrl = `https://cdn.syndication.twimg.com/tweet-result?id=${encodeURIComponent(
    id
  )}&lang=en&token=${encodeURIComponent(token)}`;

  const upstream = await fetch(upstreamUrl, {
    headers: {
      "User-Agent": "Mozilla/5.0 (compatible; VideoShardsLLMProxy/1.0)",
      Accept: "application/json",
    },
  });

  if (!upstream.ok) {
    return jsonResp(
      { error: "Upstream syndication lookup failed", status: upstream.status },
      upstream.status === 404 ? 404 : 502
    );
  }

  const tweet = (await upstream.json()) as TweetPayload;
  const text = tweet.note_tweet?.text || tweet.full_text || tweet.text || "";
  const mp4Urls = extractBestMp4Urls(tweet);
  const proxiedVideos = mp4Urls.map(
    (u) => `${url.origin}/proxy?url=${encodeURIComponent(u)}`
  );

  return jsonResp({
    id,
    text,
    videos: mp4Urls,
    proxied_videos: proxiedVideos,
  });
};

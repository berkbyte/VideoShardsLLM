/**
 * Cloudflare Pages Function: /proxy?url=<allowlisted_https_url>
 * Stateless CORS + HTTP Range proxy restricted strictly to X video/media hosts.
 */

const ALLOWED_HOSTS = new Set([
  "video.twimg.com",
  "cdn.syndication.twimg.com",
  "pbs.twimg.com",
]);

function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range, Content-Type, Accept",
    "Access-Control-Expose-Headers":
      "Accept-Ranges, Content-Range, Content-Length, Content-Type, ETag",
    "Access-Control-Max-Age": "86400",
  };
}

export const onRequest = async (context: { request: Request }): Promise<Response> => {
  const { request } = context;
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders() });
  }
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response(JSON.stringify({ error: "Method not allowed" }), {
      status: 405,
      headers: { "Content-Type": "application/json", ...corsHeaders() },
    });
  }

  const url = new URL(request.url);
  const targetParam = url.searchParams.get("url");
  if (!targetParam) {
    return new Response(JSON.stringify({ error: "Missing ?url= parameter" }), {
      status: 400,
      headers: { "Content-Type": "application/json", ...corsHeaders() },
    });
  }

  let targetUrl: URL;
  try {
    targetUrl = new URL(targetParam);
  } catch {
    return new Response(JSON.stringify({ error: "Malformed target URL" }), {
      status: 400,
      headers: { "Content-Type": "application/json", ...corsHeaders() },
    });
  }

  if (targetUrl.protocol !== "https:" || !ALLOWED_HOSTS.has(targetUrl.hostname)) {
    return new Response(
      JSON.stringify({
        error: "Host not in allowlist",
        allowed_hosts: Array.from(ALLOWED_HOSTS),
      }),
      {
        status: 403,
        headers: { "Content-Type": "application/json", ...corsHeaders() },
      }
    );
  }

  const upstreamHeaders = new Headers();
  const range = request.headers.get("Range");
  if (range) upstreamHeaders.set("Range", range);
  const ifNoneMatch = request.headers.get("If-None-Match");
  if (ifNoneMatch) upstreamHeaders.set("If-None-Match", ifNoneMatch);
  upstreamHeaders.set("User-Agent", "Mozilla/5.0 (compatible; VideoShardsLLMProxy/1.0)");

  const upstream = await fetch(targetUrl.toString(), {
    method: request.method === "HEAD" ? "HEAD" : "GET",
    headers: upstreamHeaders,
    redirect: "follow",
  });

  const respHeaders = new Headers(corsHeaders());
  for (const h of [
    "content-type",
    "content-length",
    "content-range",
    "accept-ranges",
    "etag",
    "last-modified",
    "cache-control",
  ]) {
    const val = upstream.headers.get(h);
    if (val !== null) respHeaders.set(h, val);
  }
  if (!respHeaders.has("accept-ranges")) {
    respHeaders.set("accept-ranges", "bytes");
  }

  return new Response(request.method === "HEAD" ? null : upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: respHeaders,
  });
};

import { NextRequest, NextResponse } from "next/server";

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

export async function OPTIONS() {
  return new NextResponse(null, { status: 204, headers: corsHeaders() });
}

export async function GET(request: NextRequest) {
  const targetParam = request.nextUrl.searchParams.get("url");
  if (!targetParam) {
    return NextResponse.json(
      { error: "Missing ?url= parameter" },
      { status: 400, headers: corsHeaders() }
    );
  }

  let targetUrl: URL;
  try {
    targetUrl = new URL(targetParam);
  } catch {
    return NextResponse.json(
      { error: "Malformed target URL" },
      { status: 400, headers: corsHeaders() }
    );
  }

  if (targetUrl.protocol !== "https:" || !ALLOWED_HOSTS.has(targetUrl.hostname)) {
    return NextResponse.json(
      { error: "Host not in allowlist", allowed_hosts: Array.from(ALLOWED_HOSTS) },
      { status: 403, headers: corsHeaders() }
    );
  }

  const upstreamHeaders = new Headers();
  const range = request.headers.get("range");
  if (range) upstreamHeaders.set("Range", range);
  const ifNoneMatch = request.headers.get("if-none-match");
  if (ifNoneMatch) upstreamHeaders.set("If-None-Match", ifNoneMatch);
  upstreamHeaders.set("User-Agent", "Mozilla/5.0 (compatible; VideoShardsLLM/1.0)");

  const upstream = await fetch(targetUrl.toString(), {
    method: "GET",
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

  return new NextResponse(upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: respHeaders,
  });
}

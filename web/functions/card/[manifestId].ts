/**
 * Cloudflare Pages Function for /card/:manifestId
 * Returns server-rendered HTML with X Player Card <meta> tags (640x480)
 * so Twitterbot reads them without executing JavaScript.
 */

interface PagesContext {
  request: Request;
  params: { manifestId?: string };
  env: {
    NEXT_PUBLIC_PROXY_URL?: string;
  };
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

export const onRequestGet = async (context: PagesContext): Promise<Response> => {
  const url = new URL(context.request.url);
  const origin = url.origin;
  const rawId = decodeURIComponent(context.params.manifestId || "prod");
  const isTweetId = /^\d{10,25}$/.test(rawId);

  const proxyParam = context.env.NEXT_PUBLIC_PROXY_URL
    ? `&proxy=${encodeURIComponent(context.env.NEXT_PUBLIC_PROXY_URL)}`
    : "";

  const playerUrl = isTweetId
    ? `${origin}/embed?tweet=${encodeURIComponent(rawId)}${proxyParam}`
    : `${origin}/embed?manifest=${encodeURIComponent(rawId)}${proxyParam}`;

  const imageUrl = `${origin}/card-preview.png`;
  const title = "VideoShardsLLM — AI Stored Inside X Videos";
  const description =
    "Zero installs, no downloads, no external AI server. Qwen3-1.7B streams directly from X videos via WebCodecs and runs in your browser on desktop & mobile.";

  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${escapeHtml(title)}</title>
  <meta name="description" content="${escapeHtml(description)}" />
  <meta name="twitter:card" content="player" />
  <meta name="twitter:title" content="${escapeHtml(title)}" />
  <meta name="twitter:description" content="${escapeHtml(description)}" />
  <meta name="twitter:image" content="${escapeHtml(imageUrl)}" />
  <meta name="twitter:player" content="${escapeHtml(playerUrl)}" />
  <meta name="twitter:player:width" content="640" />
  <meta name="twitter:player:height" content="480" />
  <style>
    body { margin:0; background:#FAF8F4; color:#12141A; font-family:-apple-system,BlinkMacSystemFont,sans-serif; display:flex; align-items:center; justify-content:center; min-height:100vh; padding:24px; }
    .card { max-width:640px; width:100%; border:1px solid #E6E1D8; border-radius:24px; background:#FFFFFF; padding:20px; text-align:center; box-shadow:0 12px 32px rgba(18,20,26,0.06); }
    img { width:100%; border-radius:16px; border:1px solid #EFECE4; display:block; margin-bottom:16px; }
    a.btn { display:inline-block; padding:12px 22px; border-radius:12px; background:#2563EB; color:#FFFFFF; text-decoration:none; font-size:13px; font-weight:600; }
    a.btn:hover { background:#1D4ED8; }
    .sub { color:#5A5F6D; font-size:13px; margin:10px 0 18px; line-height:1.6; }
  </style>
</head>
<body>
  <div class="card">
    <img src="${escapeHtml(imageUrl)}" alt="VideoShardsLLM X Player Card" />
    <div style="font-size:22px;font-weight:700;">VideoShardsLLM</div>
    <p class="sub">${escapeHtml(description)}</p>
    <a class="btn" href="${escapeHtml(playerUrl)}">Launch Qwen3-1.7B →</a>
  </div>
</body>
</html>`;

  return new Response(html, {
    status: 200,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "public, max-age=300",
    },
  });
};

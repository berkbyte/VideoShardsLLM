import type { NextConfig } from "next";

const isPagesExport = process.env.CLOUDFLARE_PAGES === "1";

const nextConfig: NextConfig = {
  ...(isPagesExport
    ? {
        output: "export",
        images: { unoptimized: true },
      }
    : {}),
  // Ensure @huggingface/transformers works cleanly in browser & Web Workers
  webpack: (config, { isServer }) => {
    if (!isServer) {
      config.resolve.alias = {
        ...config.resolve.alias,
        sharp$: false,
        "onnxruntime-node$": false,
      };
    }
    return config;
  },
  ...(isPagesExport
    ? {}
    : {
        async headers() {
          return [
            {
              source: "/embed/:path*",
              headers: [
                {
                  key: "Content-Security-Policy",
                  value:
                    "frame-ancestors https://x.com https://*.x.com https://twitter.com https://*.twitter.com;",
                },
                {
                  key: "Referrer-Policy",
                  value: "strict-origin-when-cross-origin",
                },
              ],
            },
            {
              source: "/embed",
              headers: [
                {
                  key: "Content-Security-Policy",
                  value:
                    "frame-ancestors https://x.com https://*.x.com https://twitter.com https://*.twitter.com;",
                },
                {
                  key: "Referrer-Policy",
                  value: "strict-origin-when-cross-origin",
                },
              ],
            },
          ];
        },
      }),
};

export default nextConfig;

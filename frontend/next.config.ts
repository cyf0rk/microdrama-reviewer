import type { NextConfig } from "next";

// both are read at build time and default to the normal dev setup, the e2e run overrides them
// so its build never replaces .next and never points at a real API
const apiOrigin = process.env.API_ORIGIN ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  distDir: process.env.NEXT_DIST_DIR ?? ".next",
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${apiOrigin}/api/:path*` }];
  },
  experimental: {
    // by default only the first 10 MB of a proxied body is forwarded and the upload then hangs
    // the backend enforces the real 500 MB limit, this only has to sit above it
    proxyClientMaxBodySize: "600mb",
    // the default of 30 s is shorter than a slow large upload
    proxyTimeout: 10 * 60 * 1000,
  },
};

export default config;

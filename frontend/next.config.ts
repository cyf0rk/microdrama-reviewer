import type { NextConfig } from "next";

const config: NextConfig = {
  async rewrites() {
    return [{ source: "/api/:path*", destination: "http://127.0.0.1:8000/api/:path*" }];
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

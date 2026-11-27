/** @type {import('next').NextConfig} */
const isCapacitorExport = process.env.CAPACITOR_BUILD === "1";

const nextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  ...(isCapacitorExport
    ? {
        output: "export",
        trailingSlash: true,
        images: { unoptimized: true },
      }
    : {
        async headers() {
          return [
            {
              source: "/_next/static/:path*",
              headers: [
                {
                  key: "Cache-Control",
                  value: "public, max-age=31536000, immutable",
                },
              ],
            },
            {
              source: "/((?!_next/static|_next/image|api|ws|favicon.ico).*)",
              headers: [
                {
                  key: "Cache-Control",
                  value: "no-cache, no-store, must-revalidate",
                },
              ],
            },
          ];
        },
      }),
};

export default nextConfig;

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
    : {}),
};

export default nextConfig;

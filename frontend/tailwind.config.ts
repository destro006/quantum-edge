import type { Config } from "tailwindcss";
import plugin from "tailwindcss/plugin";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        canvas: "#080B0F",
        panel: "#0F141B",
        elevated: "#151C26",
        hairline: "#1E2733",
        ink: "#E6EDF3",
        muted: "#8B98A9",
        long: "#00C896",
        short: "#F2495C",
        gold: "#D4A84B",
      },
      fontFamily: {
        sans: ['"Space Grotesk"', '"Inter"', "Segoe UI", "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', '"Cascadia Mono"', "Consolas", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [
    plugin(({ addVariant }) => {
      // Pointer devices that can truly hover (desktop mouse / trackpad)
      addVariant("can-hover", "@media (hover: hover) and (pointer: fine)");
    }),
  ],
};

export default config;

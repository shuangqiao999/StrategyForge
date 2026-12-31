/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      // 深空指挥台配色（2026-12 UI 改版）：深海军蓝底 + periwinkle 靛蓝主色。
      // 层级：page #0a0f1e → 面板 #131b31 → 输入 #0d1526 → 抬升 #1a2440；
      // 边框两级（常规/强调），状态色（success/danger/warn）语义化。
      colors: {
        bg: { DEFAULT: "#0a0f1e", card: "#131b31", input: "#0d1526", raise: "#1a2440" },
        border: { DEFAULT: "#223050", bold: "#2d3d63" },
        accent: { DEFAULT: "#6d7ffb", hover: "#5666ee", light: "#93a4fb", soft: "rgba(109,127,251,0.14)" },
        muted: { DEFAULT: "#8fa0c2", weak: "#5b6a8c" },
        text: { DEFAULT: "#e8edf8", bright: "#f7f9fe" },
        danger: "#fb7185",
        success: "#34d399",
        warn: "#f5b942",
      },
      boxShadow: {
        card: "0 2px 10px rgba(0,0,0,0.25)",
        modal: "0 24px 64px rgba(0,0,0,0.5)",
        accent: "0 2px 10px rgba(109,127,251,0.25)",
      },
    },
  },
  plugins: [],
}
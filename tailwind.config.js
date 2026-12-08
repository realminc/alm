/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/frontend/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        realm: {
          "bg-base": "#0a0a0a",
          "bg-raised": "#141414",
          "bg-overlay": "#1c1c1c",
          "text-primary": "#f5f5f5",
          "text-secondary": "#a3a3a3",
          "text-muted": "#8a8a8a",
          border: "rgba(255, 255, 255, 0.1)",
          accent: "#4f9cf7",
          ok: "#4ade80",
          warn: "#facc15",
          error: "#f87171",
        },
      },
      fontFamily: {
        sans: ["'IBM Plex Sans'", "system-ui", "sans-serif"],
        mono: ["'Intel One Mono'", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};

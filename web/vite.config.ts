import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies /api to the FastAPI backend (`uv run robustlab serve`).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
    fs: { allow: [".", "../assets/go1", "../policies", "../presets/m6-candidates-v1"] },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 1200 },
});

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// In dev, the bridge runs on :8765 and we proxy API + SSE to it.
// Build output is plain static files served by the bridge in prod.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/healthz": "http://127.0.0.1:8765",
      "/input": "http://127.0.0.1:8765",
      "/events": {
        target: "http://127.0.0.1:8765",
        changeOrigin: false,
        ws: false,
      },
    },
  },
});

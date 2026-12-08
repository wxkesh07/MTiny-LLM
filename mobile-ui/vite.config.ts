import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  // Relative paths so the built bundle can be opened from a WebView asset
  // directory (file:///android_asset/www/, iOS bundle resources) without a server.
  base: "./",
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5180,
    strictPort: true,
  },
});

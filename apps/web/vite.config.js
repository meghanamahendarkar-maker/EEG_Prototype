import { defineConfig } from "vite";
export default defineConfig(({ mode }) => ({
  base: "./",
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  build:
    mode === "offline"
      ? {
          outDir: "offline",
          rollupOptions: { output: { inlineDynamicImports: true } },
          cssCodeSplit: false,
        }
      : {},
}));

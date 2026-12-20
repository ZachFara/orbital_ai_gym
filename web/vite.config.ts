import { defineConfig } from "vitest/config";

// SITE_URL (e.g. https://example.org/orbital/, trailing slash) fills the absolute og:image / og:url. Empty until hosting
// is decided: then og:url is dropped and og:image is the relative preview.png (no crawler can use it yet).
const siteUrl = process.env.SITE_URL ?? "";
const socialMeta = {
  name: "social-meta",
  transformIndexHtml: (html: string) => (siteUrl ? html : html.replace(/<!--og-url-->.*\n/, "")).replaceAll("%SITE_URL%", siteUrl),
};

// `vite build` makes the static web app (relative paths: host it anywhere); `vite build --mode lib` the library.
export default defineConfig(({ mode }) => ({
  base: "./",
  plugins: [socialMeta],
  build: mode === "lib" ? { lib: { entry: "src/index.ts", formats: ["es"], fileName: "orbital-gym" }, outDir: "dist-lib" } : { outDir: "dist", target: "es2022" },
  server: { fs: { allow: [".."] } }, // the app reads ../tests/golden/replays
  test: { include: ["test/**/*.test.ts"] },
}));

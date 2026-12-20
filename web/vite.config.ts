import { defineConfig } from "vitest/config";

// `vite build` makes the static web app (relative paths: host it anywhere); `vite build --mode lib` the library.
export default defineConfig(({ mode }) => ({
  base: "./",
  build: mode === "lib" ? { lib: { entry: "src/index.ts", formats: ["es"], fileName: "orbital-gym" }, outDir: "dist-lib" } : { outDir: "dist", target: "es2022" },
  server: { fs: { allow: [".."] } }, // the app reads ../tests/golden/replays
  test: { include: ["test/**/*.test.ts"] },
}));

import { defineConfig } from "vitest/config";

export default defineConfig({
  build: { lib: { entry: "src/index.ts", formats: ["es"], fileName: "orbital-gym" } },
  server: { fs: { allow: [".."] } }, // the dev page reads ../tests/golden/replays
  test: { include: ["test/**/*.test.ts"] },
});

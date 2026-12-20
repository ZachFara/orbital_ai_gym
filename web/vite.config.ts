import { defineConfig } from "vitest/config";

export default defineConfig({
  build: { lib: { entry: "src/index.ts", formats: ["es"], fileName: "orbital-gym" } },
  test: { include: ["test/**/*.test.ts"] },
});

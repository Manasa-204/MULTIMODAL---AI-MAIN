import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // Global setup file (loads .env, stubs console.error)
    setupFiles: ["./tests/setup.ts"],

    // Environment: node (not jsdom) since we're testing a server
    environment: "node",

    // Test file patterns
    include: [
      "tests/unit/**/*.test.ts",
      "tests/integration/**/*.test.ts",
      "tests/e2e/**/*.test.ts",
    ],

    // Timeout per test (e2e tests call real APIs)
    testTimeout: 60_000,

    // Coverage configuration
    coverage: {
      provider: "v8",
      reporter: ["text", "html"],
      include: ["server.ts", "src/**/*.ts", "src/**/*.tsx"],
      exclude: ["node_modules", "dist", "tests"],
    },

    // Reporter
    reporters: "verbose",
  },
});

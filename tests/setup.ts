/**
 * Global Vitest setup file.
 * - Loads .env so GEMINI_API_KEY is available in integration/e2e tests.
 * - Stubs console.error to keep test output clean (re-enabled for e2e).
 */
import { config } from "dotenv";
import { beforeAll, vi } from "vitest";

// Load environment variables from .env
config();

beforeAll(() => {
  // Suppress noisy console.error from Express error handlers during tests.
  // Individual test files can restore this if they need to assert on errors.
  vi.spyOn(console, "error").mockImplementation(() => {});
});

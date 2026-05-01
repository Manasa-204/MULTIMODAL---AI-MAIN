/**
 * Shared mock data and factory helpers used across all test suites.
 * Keeps tests DRY and makes intent clear.
 */

// ── Knowledge Graph ──────────────────────────────────────────────────────────

/** The exact graph shipped in server.ts — copy kept here so unit tests
 *  don't import the live server (which would start Express + Vite). */
export const KNOWLEDGE_GRAPH: Record<string, string[]> = {
  "Neural Networks":    ["Backpropagation", "Neurons", "Activation Functions", "Layers"],
  "Backpropagation":    ["Gradients", "Chain Rule", "Loss Function", "Weight Update"],
  "CNN":                ["Convolution", "Pooling", "Feature Maps", "Computer Vision"],
  "Deep Learning":      ["Neural Networks", "SGD", "Optimization", "Machine Learning"],
  "Activation Functions": ["ReLU", "Sigmoid", "Softmax", "Tanh"],
};

// ── Intent strings returned by the classifier ────────────────────────────────

export type Intent = "explanation" | "summary" | "quiz";

export const INTENT_KEYWORDS: Record<Intent, string[]> = {
  summary:     ["summary", "summarize", "overview", "brief"],
  quiz:        ["quiz", "mcq", "question", "test me"],
  explanation: ["explain", "what is", "how does", "describe"],
};

// ── Fake LLM responses ───────────────────────────────────────────────────────

export const MOCK_LLM_EXPLANATION =
  "A neural network is a computational model inspired by the human brain...";

export const MOCK_LLM_SUMMARY =
  "Backpropagation is the algorithm used to train neural networks by computing gradients...";

export const MOCK_LLM_QUIZ = `
1. What does CNN stand for?
   A) Convolutional Neural Network ✓
   B) Cyclic Node Network
   C) Computed Neuron Net
   D) None of the above

2. Which activation function outputs values between 0 and 1?
   A) ReLU
   B) Tanh
   C) Sigmoid ✓
   D) Softmax

3. What is the purpose of Backpropagation?
   A) Forward pass computation
   B) Weight update via gradient descent ✓
   C) Data augmentation
   D) Feature extraction
`.trim();

// ── HTTP response shapes ─────────────────────────────────────────────────────

export interface QueryApiResponse {
  answer: string;
  intent: Intent;
  related: string[];
  contextUsed: boolean;
}

export interface UploadApiResponse {
  message: string;
}

export interface ErrorApiResponse {
  error: string;
}

// ── Helper: build a minimal multipart FormData body ─────────────────────────

export function makePdfBuffer(): Buffer {
  // Minimal valid-ish PDF bytes (enough for multer to accept the MIME type)
  return Buffer.from(
    "%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj " +
    "2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj " +
    "3 0 obj<</Type/Page/MediaBox[0 0 612 792]>>endobj\n" +
    "xref\n0 4\n0000000000 65535 f\n" +
    "trailer<</Size 4/Root 1 0 R>>\nstartxref\n9\n%%EOF"
  );
}

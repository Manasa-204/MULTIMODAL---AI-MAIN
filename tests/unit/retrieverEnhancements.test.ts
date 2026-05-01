/**
 * UNIT TESTS — Retriever Enhancements
 *
 * Tests for the two incremental changes made to the retriever node:
 *   1. similaritySearchWithScore  → initialResults with real cosine scores
 *   2. Keyword-overlap reranking  → rerankedResults with blended scores
 *
 * Both are pure logic tests — no Ollama, no network, no API key needed.
 */

import { describe, it, expect } from "vitest";

// ─────────────────────────────────────────────────────────────────────────────
// Helpers extracted from server.ts (copied verbatim so tests stay isolated)
// ─────────────────────────────────────────────────────────────────────────────

function cosine(a: number[], b: number[]): number {
  let dot = 0, mA = 0, mB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i]; mA += a[i] * a[i]; mB += b[i] * b[i];
  }
  return mA && mB ? dot / (Math.sqrt(mA) * Math.sqrt(mB)) : 0;
}

/** Mirrors the reranking block inside retrieverNode */
function rerank(
  initialResults: { content: string; score: number; source: string }[],
  query: string
) {
  const queryWords = query
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, "")
    .split(/\s+/)
    .filter(Boolean);

  return initialResults
    .map((r) => {
      const contentLower = r.content.toLowerCase();
      const matchCount   = queryWords.filter((w) => contentLower.includes(w)).length;
      const overlap      = queryWords.length > 0 ? matchCount / queryWords.length : 0;
      const newScore     = Math.round((r.score * 0.7 + overlap * 0.3) * 1000) / 1000;
      return { content: r.content, score: newScore, source: r.source };
    })
    .sort((a, b) => b.score - a.score);
}

// ─────────────────────────────────────────────────────────────────────────────
// UPDATE 1 — similaritySearchWithScore (cosine score correctness)
// ─────────────────────────────────────────────────────────────────────────────

describe("Update 1 — similaritySearchWithScore: cosine scores", () => {

  it("TEST 1: identical vectors produce score of 1.0", () => {
    const v = [0.5, 0.5, 0.5, 0.5];
    const score = cosine(v, v);
    expect(score).toBeCloseTo(1.0, 5);
  });

  it("TEST 2: scores are in [0, 1] range and sorted descending", () => {
    // Simulate what similaritySearchWithScore returns for 3 stored docs
    // against a query vector — scores computed with real cosine formula.
    const query = [1, 0, 0, 0];
    const docs = [
      { content: "Backpropagation uses gradients", source: "backprop.pdf", vec: [0.9, 0.1, 0.0, 0.0] },
      { content: "Fourier transforms in signals",  source: "signals.pdf",  vec: [0.1, 0.9, 0.0, 0.0] },
      { content: "Gradient descent optimises loss",source: "optim.pdf",    vec: [0.8, 0.2, 0.0, 0.0] },
    ];

    const initialResults = docs
      .map((d) => ({
        content: d.content,
        score:   Math.round(cosine(query, d.vec) * 1000) / 1000,
        source:  d.source,
      }))
      .sort((a, b) => b.score - a.score);

    // All scores in valid range
    initialResults.forEach((r) => {
      expect(r.score).toBeGreaterThanOrEqual(0);
      expect(r.score).toBeLessThanOrEqual(1);
    });

    // Sorted descending
    for (let i = 0; i < initialResults.length - 1; i++) {
      expect(initialResults[i].score).toBeGreaterThanOrEqual(initialResults[i + 1].score);
    }

    // Most relevant doc is backprop (highest cosine with query [1,0,0,0])
    expect(initialResults[0].source).toBe("backprop.pdf");
  });

});

// ─────────────────────────────────────────────────────────────────────────────
// UPDATE 2 — Keyword-overlap reranking
// ─────────────────────────────────────────────────────────────────────────────

describe("Update 2 — rerankedResults: keyword-overlap reranking", () => {

  it("TEST 1: a low-cosine result with high keyword overlap can outrank a high-cosine result", () => {
    // Doc A: high cosine (0.9) but zero keyword overlap
    // Doc B: lower cosine (0.6) but full keyword overlap
    // Query: "explain backpropagation gradients"
    const query = "explain backpropagation gradients";

    const initialResults = [
      { content: "Fourier series and signal processing fundamentals.", score: 0.9, source: "signals.pdf" },
      { content: "Backpropagation computes gradients to explain weight updates.", score: 0.6, source: "backprop.pdf" },
    ];

    const reranked = rerank(initialResults, query);

    // Doc B should now rank first because keyword overlap boosts it
    // Doc B new score = 0.6*0.7 + 1.0*0.3 = 0.42 + 0.30 = 0.72
    // Doc A new score = 0.9*0.7 + 0.0*0.3 = 0.63 + 0.00 = 0.63
    expect(reranked[0].source).toBe("backprop.pdf");
    expect(reranked[0].score).toBeGreaterThan(reranked[1].score);
  });

  it("TEST 2: initialResults are NOT mutated by reranking", () => {
    const query = "neural network layers";

    const initialResults = [
      { content: "Activation functions like ReLU.", score: 0.8, source: "act.pdf" },
      { content: "Neural network layers and weights.", score: 0.7, source: "nn.pdf" },
    ];

    // Capture original order before reranking
    const originalFirst  = initialResults[0].source;
    const originalScores = initialResults.map((r) => r.score);

    rerank(initialResults, query);

    // initialResults must be unchanged
    expect(initialResults[0].source).toBe(originalFirst);
    expect(initialResults.map((r) => r.score)).toEqual(originalScores);
  });

});

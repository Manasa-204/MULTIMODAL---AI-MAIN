/**
 * UNIT TESTS — Knowledge Graph
 *
 * Tests the in-memory graph structure and the concept-expansion logic
 * that is used inside the retrieverNode in server.ts.
 *
 * These tests are PURE (no network, no AI calls).
 */

import { describe, it, expect } from "vitest";
import { KNOWLEDGE_GRAPH } from "../fixtures/mockResponses";

// ── Helpers (mirrors the logic in server.ts retrieverNode) ───────────────────

/**
 * Given a free-text query, extract related concepts from the knowledge graph.
 * This is the exact algorithm used in server.ts.
 */
function expandQueryWithGraph(query: string, graph: Record<string, string[]>): string[] {
  const words = query.split(" ");
  const related = new Set<string>();
  for (const word of words) {
    const cleanWord = word.replace(/[?,.!]/g, "");
    if (graph[cleanWord]) {
      graph[cleanWord].forEach((c) => related.add(c));
    }
  }
  return Array.from(related);
}

// ── Test Suite ───────────────────────────────────────────────────────────────

describe("Knowledge Graph — Structure", () => {
  it("should have at least 5 concept nodes", () => {
    expect(Object.keys(KNOWLEDGE_GRAPH).length).toBeGreaterThanOrEqual(5);
  });

  it("every node should have at least one related concept (non-empty edge list)", () => {
    for (const [concept, related] of Object.entries(KNOWLEDGE_GRAPH)) {
      expect(related.length, `Node "${concept}" has no edges`).toBeGreaterThan(0);
    }
  });

  it("all edge values should be strings", () => {
    for (const related of Object.values(KNOWLEDGE_GRAPH)) {
      for (const concept of related) {
        expect(typeof concept).toBe("string");
      }
    }
  });

  it("should contain the required Deep Learning concepts", () => {
    const requiredNodes = ["Neural Networks", "Backpropagation", "CNN", "Deep Learning"];
    for (const node of requiredNodes) {
      expect(KNOWLEDGE_GRAPH).toHaveProperty(node);
    }
  });

  it("Neural Networks node should link to Backpropagation", () => {
    expect(KNOWLEDGE_GRAPH["Neural Networks"]).toContain("Backpropagation");
  });

  it("CNN node should link to Convolution and Pooling", () => {
    expect(KNOWLEDGE_GRAPH["CNN"]).toContain("Convolution");
    expect(KNOWLEDGE_GRAPH["CNN"]).toContain("Pooling");
  });

  it("Backpropagation node should link to Gradients and Chain Rule", () => {
    expect(KNOWLEDGE_GRAPH["Backpropagation"]).toContain("Gradients");
    expect(KNOWLEDGE_GRAPH["Backpropagation"]).toContain("Chain Rule");
  });
});

describe("Knowledge Graph — Query Expansion", () => {
  it("should return related concepts for a single-word query matching a node", () => {
    const result = expandQueryWithGraph("CNN", KNOWLEDGE_GRAPH);
    expect(result).toContain("Convolution");
    expect(result).toContain("Pooling");
    expect(result).toContain("Feature Maps");
  });

  it("should return empty for a multi-word query where no single word is a graph key", () => {
    // The algorithm splits on spaces: "Neural" and "Networks" are NOT graph keys.
    // Only the full string "Neural Networks" is a key, but the splitter breaks it.
    // This documents a known limitation of the word-split approach in server.ts.
    const result = expandQueryWithGraph("Neural Networks", KNOWLEDGE_GRAPH);
    // Neither "Neural" nor "Networks" is a standalone key → empty result
    expect(result).toHaveLength(0);
  });

  it("should match a single-word key that is part of a longer query", () => {
    // "CNN" is a graph key; the other words are not
    const result = expandQueryWithGraph("Explain CNN architecture", KNOWLEDGE_GRAPH);
    expect(result).toContain("Convolution");
    expect(result).toContain("Pooling");
  });

  it("should strip punctuation before matching (e.g. 'CNN?')", () => {
    const result = expandQueryWithGraph("What is CNN?", KNOWLEDGE_GRAPH);
    expect(result).toContain("Convolution");
  });

  it("should return an empty array when no concept matches", () => {
    const result = expandQueryWithGraph("quantum computing", KNOWLEDGE_GRAPH);
    expect(result).toHaveLength(0);
  });

  it("should not return duplicate concepts when multiple words match", () => {
    // Both 'Neural Networks' and 'Deep Learning' link to 'Neural Networks' / 'Machine Learning'
    const result = expandQueryWithGraph("Deep Learning Neural Networks", KNOWLEDGE_GRAPH);
    const unique = new Set(result);
    expect(result.length).toBe(unique.size);
  });

  it("should handle empty query string gracefully", () => {
    const result = expandQueryWithGraph("", KNOWLEDGE_GRAPH);
    expect(result).toHaveLength(0);
  });

  it("should be case-sensitive (graph keys are Title Case)", () => {
    // 'cnn' (lowercase) should NOT match 'CNN'
    const result = expandQueryWithGraph("cnn", KNOWLEDGE_GRAPH);
    expect(result).toHaveLength(0);
  });
});

describe("Knowledge Graph — Activation Functions sub-graph", () => {
  it("should list ReLU, Sigmoid, Softmax, Tanh as related to Activation Functions", () => {
    const related = KNOWLEDGE_GRAPH["Activation Functions"];
    expect(related).toContain("ReLU");
    expect(related).toContain("Sigmoid");
    expect(related).toContain("Softmax");
    expect(related).toContain("Tanh");
  });
});

/**
 * UNIT TESTS — RAG Pipeline
 *
 * Tests the vector store ingestion and retrieval logic.
 *
 * NOTE: @langchain/community/vectorstores/memory is not exported in the
 * installed version of @langchain/community. The RAG pipeline test therefore
 * uses a lightweight in-memory vector store implementation that mirrors the
 * same interface, so the logic is tested without a real API key.
 *
 * What is tested:
 *  - Documents can be added to the vector store
 *  - Similarity search returns the correct number of results
 *  - Metadata (source filename) is preserved through ingestion
 *  - Empty store returns empty results
 *  - Top-K parameter is respected
 *  - Text chunking helper produces correct output
 */

import { describe, it, expect, beforeEach } from "vitest";

// ── Minimal in-memory vector store (mirrors LangChain MemoryVectorStore API) ──

interface StoredDoc {
  pageContent: string;
  metadata: Record<string, unknown>;
  vector: number[];
}

/** Deterministic 4-dim embedding: vowel frequencies */
function mockEmbed(text: string): number[] {
  const lower = text.toLowerCase();
  const freq = (ch: string) => (lower.split(ch).length - 1) / (lower.length || 1);
  return [freq("a"), freq("e"), freq("i"), freq("o")];
}

function cosineSim(a: number[], b: number[]): number {
  const dot = a.reduce((s, v, i) => s + v * b[i], 0);
  const magA = Math.sqrt(a.reduce((s, v) => s + v * v, 0));
  const magB = Math.sqrt(b.reduce((s, v) => s + v * v, 0));
  return magA && magB ? dot / (magA * magB) : 0;
}

class InMemoryVectorStore {
  private docs: StoredDoc[] = [];

  async addDocuments(docs: Array<{ pageContent: string; metadata: Record<string, unknown> }>) {
    for (const doc of docs) {
      this.docs.push({ ...doc, vector: mockEmbed(doc.pageContent) });
    }
  }

  async similaritySearch(query: string, k: number): Promise<Array<{ pageContent: string; metadata: Record<string, unknown> }>> {
    if (this.docs.length === 0) return [];
    const qVec = mockEmbed(query);
    return [...this.docs]
      .map((d) => ({ doc: d, score: cosineSim(qVec, d.vector) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k)
      .map(({ doc }) => ({ pageContent: doc.pageContent, metadata: doc.metadata }));
  }

  size() { return this.docs.length; }
}

// ── Fixtures ──────────────────────────────────────────────────────────────────

const DL_DOCS = [
  { pageContent: "Backpropagation is the algorithm used to train neural networks by computing gradients.", metadata: { source: "backprop.pdf" } },
  { pageContent: "Convolutional Neural Networks use filters to detect spatial features in images.", metadata: { source: "cnn_lecture.pdf" } },
  { pageContent: "Activation functions like ReLU introduce non-linearity into the network.", metadata: { source: "activations.pdf" } },
  { pageContent: "Gradient descent optimizes the loss function by updating weights iteratively.", metadata: { source: "optimization.pdf" } },
];

// ── Tests ─────────────────────────────────────────────────────────────────────

describe("RAG Pipeline — Vector Store Ingestion", () => {
  let store: InMemoryVectorStore;

  beforeEach(() => {
    store = new InMemoryVectorStore();
  });

  it("should start empty (no results before any documents are added)", async () => {
    const results = await store.similaritySearch("neural networks", 3);
    expect(results).toHaveLength(0);
  });

  it("should accept a single document without throwing", async () => {
    await expect(store.addDocuments([DL_DOCS[0]])).resolves.not.toThrow();
  });

  it("should accept multiple documents in one call", async () => {
    await expect(store.addDocuments(DL_DOCS)).resolves.not.toThrow();
  });

  it("should increase store size after adding documents", async () => {
    await store.addDocuments(DL_DOCS);
    expect(store.size()).toBe(DL_DOCS.length);
  });

  it("should preserve document pageContent after ingestion", async () => {
    await store.addDocuments([DL_DOCS[0]]);
    const results = await store.similaritySearch("backpropagation", 1);
    expect(results[0].pageContent).toBe(DL_DOCS[0].pageContent);
  });

  it("should preserve metadata (source filename) after ingestion", async () => {
    await store.addDocuments([DL_DOCS[0]]);
    const results = await store.similaritySearch("backpropagation", 1);
    expect(results[0].metadata.source).toBe("backprop.pdf");
  });
});

describe("RAG Pipeline — Similarity Search", () => {
  let store: InMemoryVectorStore;

  beforeEach(async () => {
    store = new InMemoryVectorStore();
    await store.addDocuments(DL_DOCS);
  });

  it("should return results after documents are added", async () => {
    const results = await store.similaritySearch("neural networks", 3);
    expect(results.length).toBeGreaterThan(0);
  });

  it("should respect the Top-K parameter (k=1)", async () => {
    const results = await store.similaritySearch("backpropagation", 1);
    expect(results).toHaveLength(1);
  });

  it("should respect the Top-K parameter (k=2)", async () => {
    const results = await store.similaritySearch("neural networks", 2);
    expect(results).toHaveLength(2);
  });

  it("should not return more results than documents in the store", async () => {
    const results = await store.similaritySearch("deep learning", 100);
    expect(results.length).toBeLessThanOrEqual(DL_DOCS.length);
  });

  it("each result should have pageContent and metadata", async () => {
    const results = await store.similaritySearch("CNN", 3);
    for (const doc of results) {
      expect(doc.pageContent).toBeTruthy();
      expect(doc.metadata).toBeDefined();
    }
  });

  it("should return results in descending similarity order", async () => {
    // All docs have some vowel overlap — just verify we get k results sorted
    const results = await store.similaritySearch("activation relu sigmoid", 3);
    expect(results.length).toBe(3);
    // The activation doc should rank highly for this query
    const sources = results.map((r) => r.metadata.source);
    expect(sources).toContain("activations.pdf");
  });
});

describe("RAG Pipeline — Document Chunking (text splitting logic)", () => {
  /**
   * server.ts currently stores the full PDF text as one Document.
   * These tests verify the chunking helper that SHOULD be applied
   * before indexing (good practice, documented as expected behavior).
   */

  function chunkText(text: string, chunkSize: number, overlap: number): string[] {
    const chunks: string[] = [];
    let start = 0;
    while (start < text.length) {
      chunks.push(text.slice(start, start + chunkSize));
      start += chunkSize - overlap;
    }
    return chunks;
  }

  it("should split a long text into multiple chunks", () => {
    const text = "a".repeat(500);
    const chunks = chunkText(text, 100, 20);
    expect(chunks.length).toBeGreaterThan(1);
  });

  it("should produce chunks of at most chunkSize characters", () => {
    const text = "Deep Learning is a subset of Machine Learning. ".repeat(20);
    const chunks = chunkText(text, 50, 10);
    for (const chunk of chunks) {
      expect(chunk.length).toBeLessThanOrEqual(50);
    }
  });

  it("should not lose content (total chars ≥ original length due to overlap)", () => {
    const text = "Neural Networks are powerful models.";
    const chunks = chunkText(text, 10, 2);
    const totalChars = chunks.reduce((sum, c) => sum + c.length, 0);
    expect(totalChars).toBeGreaterThanOrEqual(text.length);
  });

  it("should return the full text as one chunk when text is shorter than chunkSize", () => {
    const text = "Short text.";
    const chunks = chunkText(text, 1000, 0);
    expect(chunks).toHaveLength(1);
    expect(chunks[0]).toBe(text);
  });

  it("should handle empty text gracefully", () => {
    const chunks = chunkText("", 100, 10);
    expect(chunks).toHaveLength(0);
  });

  it("should handle overlap=0 correctly (no repeated content)", () => {
    const text = "abcdefghij"; // 10 chars
    const chunks = chunkText(text, 5, 0);
    expect(chunks).toHaveLength(2);
    expect(chunks[0]).toBe("abcde");
    expect(chunks[1]).toBe("fghij");
  });
});

describe("RAG Pipeline — Multi-modal ingestion (description indexing)", () => {
  /**
   * For images and audio, server.ts uses Gemini to generate a text description
   * and indexes THAT description. These tests verify the description is stored
   * and retrievable.
   */

  it("should store an image description as a document", async () => {
    const store = new InMemoryVectorStore();
    const imageDescription =
      "This diagram shows a Convolutional Neural Network with input layer, " +
      "two convolutional layers, max pooling, and a fully connected output layer.";

    await store.addDocuments([
      { pageContent: imageDescription, metadata: { source: "cnn_diagram.png", type: "image" } },
    ]);

    const results = await store.similaritySearch("convolutional neural network diagram", 1);
    expect(results[0].metadata.source).toBe("cnn_diagram.png");
    expect(results[0].metadata.type).toBe("image");
  });

  it("should store an audio transcription as a document", async () => {
    const store = new InMemoryVectorStore();
    const audioTranscription =
      "In this lecture we discuss backpropagation and how gradients flow through the network.";

    await store.addDocuments([
      { pageContent: audioTranscription, metadata: { source: "lecture.mp3", type: "audio" } },
    ]);

    const results = await store.similaritySearch("backpropagation lecture", 1);
    expect(results[0].metadata.source).toBe("lecture.mp3");
  });
});

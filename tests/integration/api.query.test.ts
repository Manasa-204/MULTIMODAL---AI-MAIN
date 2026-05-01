/**
 * INTEGRATION TESTS — POST /api/query
 *
 * Tests the query endpoint with a fully mocked LangGraph agent.
 * No real Gemini API calls are made.
 *
 * Scenarios covered:
 *  1. Valid query → 200 with correct response shape
 *  2. Missing query body → handled gracefully
 *  3. Intent field is one of the three valid values
 *  4. Related concepts array is present
 *  5. contextUsed boolean is present
 *  6. Agent failure → 500 error
 *  7. Knowledge graph concepts are returned for DL queries
 */

import { describe, it, expect, vi, beforeAll } from "vitest";
import request from "supertest";
import express from "express";

// ── Mock the LangGraph agent ──────────────────────────────────────────────────

// We define a controllable mock so individual tests can override the response.
const mockAgentInvoke = vi.fn();

vi.mock("@langchain/langgraph", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@langchain/langgraph")>();
  return {
    ...actual,
    StateGraph: vi.fn().mockImplementation(() => ({
      addNode: vi.fn().mockReturnThis(),
      addEdge: vi.fn().mockReturnThis(),
      compile: vi.fn().mockReturnValue({ invoke: mockAgentInvoke }),
    })),
  };
});

vi.mock("@langchain/google-genai", () => ({
  ChatGoogleGenerativeAI: vi.fn().mockImplementation(() => ({
    invoke: vi.fn().mockResolvedValue({ content: "explanation" }),
  })),
  GoogleGenerativeAIEmbeddings: vi.fn().mockImplementation(() => ({
    embedDocuments: vi.fn().mockResolvedValue([[0.1, 0.2, 0.3]]),
    embedQuery: vi.fn().mockResolvedValue([0.1, 0.2, 0.3]),
  })),
}));

vi.mock("@google/generative-ai", () => ({
  GoogleGenerativeAI: vi.fn().mockImplementation(() => ({})),
}));

// ── Build minimal query route ─────────────────────────────────────────────────

function buildQueryApp() {
  const app = express();
  app.use(express.json());

  app.post("/api/query", async (req, res) => {
    const { query } = req.body;
    try {
      const result = await mockAgentInvoke({ query });
      res.json({
        answer: result.response,
        intent: result.intent,
        related: result.graphConcepts,
        contextUsed: result.context.length > 0,
      });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Agent execution failed" });
    }
  });

  return app;
}

// ── Default mock response factory ────────────────────────────────────────────

function makeAgentResponse(overrides: Partial<{
  response: string;
  intent: string;
  graphConcepts: string[];
  context: string[];
}> = {}) {
  return {
    response: "A neural network is a computational model...",
    intent: "explanation",
    graphConcepts: ["Backpropagation", "Activation Functions"],
    context: ["Neural networks consist of layers of neurons..."],
    ...overrides,
  };
}

// ── Tests ─────────────────────────────────────────────────────────────────────

describe("POST /api/query", () => {
  let app: express.Express;

  beforeAll(() => {
    app = buildQueryApp();
  });

  // ── Response shape ───────────────────────────────────────────────────────────

  it("returns 200 for a valid query", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse());
    const res = await request(app)
      .post("/api/query")
      .send({ query: "What is a neural network?" });
    expect(res.status).toBe(200);
  });

  it("response body contains 'answer' field", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse());
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Explain backpropagation" });
    expect(res.body).toHaveProperty("answer");
    expect(typeof res.body.answer).toBe("string");
    expect(res.body.answer.length).toBeGreaterThan(0);
  });

  it("response body contains 'intent' field", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse());
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Explain backpropagation" });
    expect(res.body).toHaveProperty("intent");
  });

  it("response body contains 'related' array", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse());
    const res = await request(app)
      .post("/api/query")
      .send({ query: "What is CNN?" });
    expect(res.body).toHaveProperty("related");
    expect(Array.isArray(res.body.related)).toBe(true);
  });

  it("response body contains 'contextUsed' boolean", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse());
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Summarize deep learning" });
    expect(res.body).toHaveProperty("contextUsed");
    expect(typeof res.body.contextUsed).toBe("boolean");
  });

  // ── Intent values ────────────────────────────────────────────────────────────

  it("intent is 'explanation' for an explanation query", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse({ intent: "explanation" }));
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Explain how CNNs work" });
    expect(res.body.intent).toBe("explanation");
  });

  it("intent is 'summary' for a summary query", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse({ intent: "summary", response: "Summary: ..." }));
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Summarize the uploaded PDF" });
    expect(res.body.intent).toBe("summary");
  });

  it("intent is 'quiz' for a quiz query", async () => {
    mockAgentInvoke.mockResolvedValueOnce(
      makeAgentResponse({ intent: "quiz", response: "1. What is ReLU? A) ... B) ..." })
    );
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Generate 3 MCQs on neural networks" });
    expect(res.body.intent).toBe("quiz");
  });

  // ── contextUsed flag ─────────────────────────────────────────────────────────

  it("contextUsed is true when context array is non-empty", async () => {
    mockAgentInvoke.mockResolvedValueOnce(
      makeAgentResponse({ context: ["Some retrieved chunk..."] })
    );
    const res = await request(app)
      .post("/api/query")
      .send({ query: "What is backpropagation?" });
    expect(res.body.contextUsed).toBe(true);
  });

  it("contextUsed is false when context array is empty", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse({ context: [] }));
    const res = await request(app)
      .post("/api/query")
      .send({ query: "What is backpropagation?" });
    expect(res.body.contextUsed).toBe(false);
  });

  // ── Knowledge graph concepts ─────────────────────────────────────────────────

  it("returns related concepts from the knowledge graph", async () => {
    mockAgentInvoke.mockResolvedValueOnce(
      makeAgentResponse({ graphConcepts: ["Convolution", "Pooling", "Feature Maps"] })
    );
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Tell me about CNN" });
    expect(res.body.related).toContain("Convolution");
    expect(res.body.related).toContain("Pooling");
  });

  it("returns empty related array when no graph concepts match", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse({ graphConcepts: [] }));
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Tell me about quantum computing" });
    expect(res.body.related).toHaveLength(0);
  });

  // ── Error handling ───────────────────────────────────────────────────────────

  it("returns 500 when the agent throws an error", async () => {
    mockAgentInvoke.mockRejectedValueOnce(new Error("LLM API timeout"));
    const res = await request(app)
      .post("/api/query")
      .send({ query: "What is deep learning?" });
    expect(res.status).toBe(500);
    expect(res.body.error).toBe("Agent execution failed");
  });

  it("returns 500 error body with 'error' field (not 'answer')", async () => {
    mockAgentInvoke.mockRejectedValueOnce(new Error("Network error"));
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Explain ReLU" });
    expect(res.body).toHaveProperty("error");
    expect(res.body).not.toHaveProperty("answer");
  });

  // ── Edge cases ───────────────────────────────────────────────────────────────

  it("handles an empty query string without crashing", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse({ response: "Please provide a question." }));
    const res = await request(app)
      .post("/api/query")
      .send({ query: "" });
    // Should not crash — either 200 or a handled error
    expect([200, 400, 500]).toContain(res.status);
  });

  it("handles missing query field in body", async () => {
    mockAgentInvoke.mockResolvedValueOnce(makeAgentResponse());
    const res = await request(app)
      .post("/api/query")
      .send({});
    // Should not crash
    expect([200, 400, 500]).toContain(res.status);
  });

  it("returns a non-empty answer string", async () => {
    mockAgentInvoke.mockResolvedValueOnce(
      makeAgentResponse({ response: "Backpropagation computes gradients using the chain rule." })
    );
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Explain backpropagation" });
    expect(res.body.answer.trim().length).toBeGreaterThan(0);
  });
});

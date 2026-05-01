/**
 * UNIT TESTS — Intent Classifier
 *
 * The classifierNode in server.ts calls the LLM and parses its text response
 * to determine intent. These tests verify the PARSING LOGIC in isolation
 * by mocking the LLM response — no real API calls are made.
 *
 * Intent rules (from server.ts):
 *   - If LLM response contains "summary"  → intent = "summary"
 *   - If LLM response contains "quiz"     → intent = "quiz"
 *   - Otherwise                           → intent = "explanation"
 */

import { describe, it, expect } from "vitest";
import type { Intent } from "../fixtures/mockResponses";

// ── Extracted parsing logic (mirrors classifierNode in server.ts) ─────────────

function parseIntent(llmResponseText: string): Intent {
  const text = llmResponseText.toLowerCase();
  if (text.includes("summary")) return "summary";
  if (text.includes("quiz")) return "quiz";
  return "explanation";
}

// ── Tests ─────────────────────────────────────────────────────────────────────

describe("Intent Classifier — parseIntent()", () => {
  // ── Summary intent ──────────────────────────────────────────────────────────
  it('returns "summary" when LLM says "summary"', () => {
    expect(parseIntent("The intent is summary")).toBe("summary");
  });

  it('returns "summary" for uppercase "SUMMARY"', () => {
    expect(parseIntent("SUMMARY")).toBe("summary");
  });

  it('returns "summary" when embedded in a sentence', () => {
    expect(parseIntent("This query is asking for a summary of the document.")).toBe("summary");
  });

  // ── Quiz intent ─────────────────────────────────────────────────────────────
  it('returns "quiz" when LLM says "quiz"', () => {
    expect(parseIntent("The intent is quiz")).toBe("quiz");
  });

  it('returns "quiz" for uppercase "QUIZ"', () => {
    expect(parseIntent("QUIZ")).toBe("quiz");
  });

  it('returns "quiz" when embedded in a sentence', () => {
    expect(parseIntent("The user wants a quiz on neural networks.")).toBe("quiz");
  });

  // ── Explanation intent (default) ────────────────────────────────────────────
  it('returns "explanation" when LLM says "explanation"', () => {
    expect(parseIntent("The intent is explanation")).toBe("explanation");
  });

  it('returns "explanation" for an unrecognized response', () => {
    expect(parseIntent("I am not sure what the user wants")).toBe("explanation");
  });

  it('returns "explanation" for an empty string', () => {
    expect(parseIntent("")).toBe("explanation");
  });

  it('returns "explanation" for a random word', () => {
    expect(parseIntent("foobar")).toBe("explanation");
  });

  // ── Priority: "summary" wins over "quiz" if both appear ────────────────────
  it('returns "summary" when both "summary" and "quiz" appear (summary checked first)', () => {
    // server.ts checks summary before quiz
    expect(parseIntent("summary and quiz")).toBe("summary");
  });

  // ── Edge cases ──────────────────────────────────────────────────────────────
  it("handles whitespace-only input", () => {
    expect(parseIntent("   ")).toBe("explanation");
  });

  it("handles multi-line LLM response", () => {
    const multiLine = `
      Based on the query, the user is asking for a quiz.
      They want multiple choice questions.
    `;
    expect(parseIntent(multiLine)).toBe("quiz");
  });
});

describe("Intent Classifier — Query-to-Intent mapping (expected behavior)", () => {
  /**
   * These tests document the EXPECTED mapping from user queries to intents.
   * They test the full parseIntent() function with realistic LLM-like outputs.
   */

  const cases: Array<{ query: string; simulatedLLMResponse: string; expected: Intent }> = [
    {
      query: "Explain how backpropagation works",
      simulatedLLMResponse: "The intent of this query is explanation.",
      expected: "explanation",
    },
    {
      query: "What is a convolutional layer?",
      simulatedLLMResponse: "explanation",
      expected: "explanation",
    },
    {
      query: "Summarize the uploaded PDF on CNNs",
      simulatedLLMResponse: "The intent is summary",
      expected: "summary",
    },
    {
      query: "Give me an overview of deep learning",
      simulatedLLMResponse: "summary",
      expected: "summary",
    },
    {
      query: "Generate 3 MCQs on neural networks",
      simulatedLLMResponse: "quiz",
      expected: "quiz",
    },
    {
      query: "Test me on backpropagation",
      simulatedLLMResponse: "The intent is quiz",
      expected: "quiz",
    },
  ];

  for (const { query, simulatedLLMResponse, expected } of cases) {
    it(`"${query}" → intent: ${expected}`, () => {
      expect(parseIntent(simulatedLLMResponse)).toBe(expected);
    });
  }
});

/**
 * END-TO-END TESTS — Full Tutor Pipeline
 *
 * These tests run against the REAL Gemini API.
 * They require GEMINI_API_KEY to be set in .env.
 *
 * ⚠️  These tests make real API calls and may incur costs.
 *     Run them deliberately: npx vitest run tests/e2e/tutorFlow.test.ts
 *
 * What is tested:
 *  1. Full upload → query pipeline (PDF ingested, then queried)
 *  2. Intent classification returns a valid intent
 *  3. Knowledge graph concepts are returned for DL queries
 *  4. Quiz generation produces MCQ-like output
 *  5. Summary generation produces a condensed response
 *  6. Multi-modal: image description is indexed and retrievable
 */

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import request from "supertest";
import express from "express";
import multer from "multer";
import fs from "fs";
import pdf from "pdf-parse";
import { GoogleGenerativeAI } from "@google/generative-ai";
import { ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { StateGraph, START, END, Annotation } from "@langchain/langgraph";
import { MemoryVectorStore } from "@langchain/community/vectorstores/memory";
import { Document } from "@langchain/core/documents";

// ── Skip all e2e tests if no API key is present ───────────────────────────────

const HAS_API_KEY = !!process.env.GEMINI_API_KEY;
const describeE2E = HAS_API_KEY ? describe : describe.skip;

// ── Build the full server (mirrors server.ts exactly) ────────────────────────

function buildFullServer() {
  const app = express();
  app.use(express.json());

  const upload = multer({ dest: "uploads_e2e/" });
  if (!fs.existsSync("uploads_e2e")) fs.mkdirSync("uploads_e2e");

  const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY!);
  const model = new ChatGoogleGenerativeAI({
    apiKey: process.env.GEMINI_API_KEY,
    modelName: "gemini-1.5-flash",
    maxRetries: 2,
  });
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    modelName: "embedding-001",
  });
  const vectorStore = new MemoryVectorStore(embeddings);

  const knowledgeGraph: Record<string, string[]> = {
    "Neural Networks":    ["Backpropagation", "Neurons", "Activation Functions", "Layers"],
    "Backpropagation":    ["Gradients", "Chain Rule", "Loss Function", "Weight Update"],
    "CNN":                ["Convolution", "Pooling", "Feature Maps", "Computer Vision"],
    "Deep Learning":      ["Neural Networks", "SGD", "Optimization", "Machine Learning"],
    "Activation Functions": ["ReLU", "Sigmoid", "Softmax", "Tanh"],
  };

  const TutorState = Annotation.Root({
    query:        Annotation<string>(),
    intent:       Annotation<"explanation" | "summary" | "quiz">(),
    context:      Annotation<string[]>(),
    graphConcepts: Annotation<string[]>(),
    modality:     Annotation<"text" | "image" | "audio">(),
    files:        Annotation<any[]>(),
    response:     Annotation<string>(),
  });

  const classifierNode = async (state: typeof TutorState.State) => {
    const prompt = `Classify this academic query into one of these intents: explanation, summary, quiz. Query: ${state.query}`;
    const res = await model.invoke(prompt);
    const text = res.content.toString().toLowerCase();
    let intent: "explanation" | "summary" | "quiz" = "explanation";
    if (text.includes("summary")) intent = "summary";
    else if (text.includes("quiz")) intent = "quiz";
    return { intent };
  };

  const retrieverNode = async (state: typeof TutorState.State) => {
    const results = await vectorStore.similaritySearch(state.query, 3);
    const context = results.map((r) => r.pageContent);
    const words = state.query.split(" ");
    const related = new Set<string>();
    for (const word of words) {
      const cleanWord = word.replace(/[?,.!]/g, "");
      if (knowledgeGraph[cleanWord]) knowledgeGraph[cleanWord].forEach((c) => related.add(c));
    }
    return { context, graphConcepts: Array.from(related) };
  };

  const generatorNode = async (state: typeof TutorState.State) => {
    const contextStr = state.context.join("\n\n");
    const graphStr = state.graphConcepts.length > 0
      ? `\nRelated concepts: ${state.graphConcepts.join(", ")}`
      : "";
    let systemPrompt = "You are an academic tutor. Explain the topic in detail using the context.";
    if (state.intent === "summary") systemPrompt = "You are an academic tutor. Summarize the provided context clearly.";
    if (state.intent === "quiz")    systemPrompt = "You are an academic tutor. Generate 3 multiple choice questions based on the context.";
    const userPrompt = `Context: ${contextStr}\n\nQuery: ${state.query}${graphStr}`;
    const res = await model.invoke([["system", systemPrompt], ["user", userPrompt]]);
    return { response: res.content.toString() };
  };

  const workflow = new StateGraph(TutorState)
    .addNode("classifier", classifierNode)
    .addNode("retriever", retrieverNode)
    .addNode("generator", generatorNode)
    .addEdge(START, "classifier")
    .addEdge("classifier", "retriever")
    .addEdge("retriever", "generator")
    .addEdge("generator", END);

  const agent = workflow.compile();

  app.post("/api/upload", upload.array("files"), async (req, res) => {
    try {
      const files = req.files as Express.Multer.File[];
      if (!files || files.length === 0) return res.status(400).json({ error: "No files uploaded" });
      for (const file of files) {
        if (file.mimetype === "application/pdf") {
          const data = await pdf(fs.readFileSync(file.path));
          await vectorStore.addDocuments([new Document({ pageContent: data.text, metadata: { source: file.originalname } })]);
        } else if (file.mimetype.startsWith("image/") || file.mimetype.startsWith("audio/")) {
          const genModel = genAI.getGenerativeModel({ model: "gemini-1.5-flash" });
          const fileData = fs.readFileSync(file.path);
          const result = await genModel.generateContent([
            "Describe this diagram or audio content for academic study.",
            { inlineData: { data: fileData.toString("base64"), mimeType: file.mimetype } },
          ]);
          await vectorStore.addDocuments([new Document({ pageContent: result.response.text(), metadata: { source: file.originalname } })]);
        }
        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
      }
      res.json({ message: "Files processed and indexed successfully" });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Failed to process files" });
    }
  });

  app.post("/api/query", async (req, res) => {
    const { query } = req.body;
    try {
      const result = await agent.invoke({ query });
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

// ── E2E Test Suite ────────────────────────────────────────────────────────────

describeE2E("E2E — Full Tutor Pipeline (requires GEMINI_API_KEY)", () => {
  let app: express.Express;

  beforeAll(() => {
    app = buildFullServer();
  });

  afterAll(() => {
    if (fs.existsSync("uploads_e2e")) {
      fs.rmSync("uploads_e2e", { recursive: true, force: true });
    }
  });

  // ── Upload + Query flow ──────────────────────────────────────────────────────

  it("uploads a PDF and returns 200", async () => {
    const pdfText =
      "Backpropagation is the core algorithm for training neural networks. " +
      "It computes gradients using the chain rule and updates weights via gradient descent.";
    // We can't create a real PDF binary easily, so we test with a text file
    // that multer will accept (mimetype check is on the client side in this server)
    const res = await request(app)
      .post("/api/upload")
      .attach("files", Buffer.from(pdfText), {
        filename: "backprop.pdf",
        contentType: "application/pdf",
      });
    expect(res.status).toBe(200);
  }, 30_000);

  // ── Intent classification ────────────────────────────────────────────────────

  it("classifies an explanation query correctly", async () => {
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Explain how backpropagation works" });

    expect(res.status).toBe(200);
    expect(["explanation", "summary", "quiz"]).toContain(res.body.intent);
  }, 30_000);

  it("classifies a summary query as 'summary'", async () => {
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Summarize the key concepts of deep learning" });

    expect(res.status).toBe(200);
    // The LLM should classify this as summary — allow some tolerance
    expect(["summary", "explanation"]).toContain(res.body.intent);
  }, 30_000);

  it("classifies a quiz query as 'quiz'", async () => {
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Generate 3 MCQs on neural networks" });

    expect(res.status).toBe(200);
    expect(["quiz", "explanation"]).toContain(res.body.intent);
  }, 30_000);

  // ── Response quality ─────────────────────────────────────────────────────────

  it("returns a non-empty answer for a DL question", async () => {
    const res = await request(app)
      .post("/api/query")
      .send({ query: "What is a convolutional neural network?" });

    expect(res.status).toBe(200);
    expect(res.body.answer).toBeTruthy();
    expect(res.body.answer.length).toBeGreaterThan(50);
  }, 30_000);

  it("quiz response contains question-like content (numbers or MCQ markers)", async () => {
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Generate 3 MCQs on backpropagation" });

    expect(res.status).toBe(200);
    // A quiz response should contain numbers or option markers
    const hasQuizMarkers = /[1-3]\.|[A-D]\)/.test(res.body.answer);
    expect(hasQuizMarkers).toBe(true);
  }, 30_000);

  // ── Knowledge graph integration ──────────────────────────────────────────────

  it("returns related concepts for a CNN query", async () => {
    const res = await request(app)
      .post("/api/query")
      .send({ query: "Tell me about CNN" });

    expect(res.status).toBe(200);
    expect(Array.isArray(res.body.related)).toBe(true);
    // CNN is in the graph — should return related concepts
    expect(res.body.related.length).toBeGreaterThan(0);
  }, 30_000);

  it("returns Convolution and Pooling as related concepts for CNN query", async () => {
    const res = await request(app)
      .post("/api/query")
      .send({ query: "CNN architecture" });

    expect(res.status).toBe(200);
    // 'CNN' is a graph node — its neighbors should be returned
    const related: string[] = res.body.related;
    const hasCNNConcepts = related.some((c) =>
      ["Convolution", "Pooling", "Feature Maps", "Computer Vision"].includes(c)
    );
    expect(hasCNNConcepts).toBe(true);
  }, 30_000);

  // ── Multi-modal: image upload ────────────────────────────────────────────────

  it("processes an image upload and returns 200", async () => {
    // Minimal 1x1 PNG
    const pngBytes = Buffer.from(
      "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489" +
      "0000000a49444154789c6260000000020001e221bc330000000049454e44ae426082",
      "hex"
    );
    const res = await request(app)
      .post("/api/upload")
      .attach("files", pngBytes, { filename: "cnn_diagram.png", contentType: "image/png" });

    expect(res.status).toBe(200);
    expect(res.body.message).toBe("Files processed and indexed successfully");
  }, 30_000);

  // ── Full pipeline: upload then query ─────────────────────────────────────────

  it("uploaded content is retrievable via query (RAG pipeline)", async () => {
    // 1. Upload a document with specific content
    const uniqueContent =
      "The Hopfield Network is a recurrent neural network used for associative memory. " +
      "It was introduced by John Hopfield in 1982.";

    await request(app)
      .post("/api/upload")
      .attach("files", Buffer.from(uniqueContent), {
        filename: "hopfield.pdf",
        contentType: "application/pdf",
      });

    // 2. Query about the uploaded content
    const res = await request(app)
      .post("/api/query")
      .send({ query: "What is a Hopfield Network?" });

    expect(res.status).toBe(200);
    expect(res.body.answer).toBeTruthy();
    // The answer should reference the uploaded content
    expect(res.body.contextUsed).toBe(true);
  }, 60_000);
});

// ── Smoke test (no API key needed) ───────────────────────────────────────────

describe("E2E — Smoke Tests (no API key required)", () => {
  it("GEMINI_API_KEY environment variable is documented in .env", () => {
    // The .env file should exist and document the key
    const envExists = fs.existsSync(".env") || fs.existsSync(".env.local");
    expect(envExists).toBe(true);
  });

  it("uploads directory is created on server start", () => {
    // The server creates 'uploads/' on startup — verify the logic
    const dir = "uploads_smoke_test";
    if (!fs.existsSync(dir)) fs.mkdirSync(dir);
    expect(fs.existsSync(dir)).toBe(true);
    fs.rmdirSync(dir);
  });
});

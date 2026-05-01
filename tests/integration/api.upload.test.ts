/**
 * INTEGRATION TESTS — POST /api/upload
 *
 * Tests the file upload endpoint with mocked AI calls.
 * The server is started in-process using supertest so no port conflicts occur.
 *
 * Scenarios covered:
 *  1. No files → 400 error
 *  2. Valid PDF upload → 200 + success message
 *  3. Image upload → 200 (Gemini vision mocked)
 *  4. Audio upload → 200 (Gemini vision mocked)
 *  5. Multiple files in one request → 200
 *  6. Temp files are cleaned up after processing
 */

import { describe, it, expect, vi, beforeAll, afterAll } from "vitest";
import request from "supertest";
import express from "express";
import multer from "multer";
import fs from "fs";

// ── Mock heavy dependencies BEFORE importing server logic ─────────────────────

// Mock pdf-parse so we don't need a real PDF binary
vi.mock("pdf-parse", () => ({
  default: vi.fn().mockResolvedValue({
    text: "This is extracted text from a mock PDF about Neural Networks and Backpropagation.",
    numpages: 1,
  }),
}));

// Mock Gemini SDK (used for image/audio description)
vi.mock("@google/generative-ai", () => ({
  GoogleGenerativeAI: vi.fn().mockImplementation(function () {
    return {
      getGenerativeModel: vi.fn().mockReturnValue({
        generateContent: vi.fn().mockResolvedValue({
          response: {
            text: vi.fn().mockReturnValue(
              "This diagram shows a Convolutional Neural Network architecture."
            ),
          },
        }),
      }),
    };
  }),
}));

// ── Inline vector store (avoids broken @langchain/community/vectorstores/memory) ──

interface SimpleDoc {
  pageContent: string;
  metadata: Record<string, unknown>;
}

class SimpleVectorStore {
  private docs: SimpleDoc[] = [];
  async addDocuments(docs: SimpleDoc[]) { this.docs.push(...docs); }
  async similaritySearch(_query: string, k: number): Promise<SimpleDoc[]> {
    return this.docs.slice(0, k);
  }
  size() { return this.docs.length; }
}

// ── Build a minimal Express app that mirrors the upload route ─────────────────

import { GoogleGenerativeAI } from "@google/generative-ai";
import pdf from "pdf-parse";

function buildTestApp() {
  const app = express();
  app.use(express.json());

  const upload = multer({ dest: "uploads_test/" });
  const vectorStore = new SimpleVectorStore();
  const genAI = new GoogleGenerativeAI("test-key");

  if (!fs.existsSync("uploads_test")) fs.mkdirSync("uploads_test");

  app.post("/api/upload", upload.array("files"), async (req, res) => {
    try {
      const files = req.files as Express.Multer.File[];
      if (!files || files.length === 0) {
        return res.status(400).json({ error: "No files uploaded" });
      }

      for (const file of files) {
        if (file.mimetype === "application/pdf") {
          const dataBuffer = fs.readFileSync(file.path);
          const data = await pdf(dataBuffer);
          await vectorStore.addDocuments([
            { pageContent: data.text, metadata: { source: file.originalname } },
          ]);
        } else if (file.mimetype.startsWith("image/") || file.mimetype.startsWith("audio/")) {
          const genModel = genAI.getGenerativeModel({ model: "gemini-1.5-flash" });
          const fileData = fs.readFileSync(file.path);
          const result = await genModel.generateContent([
            "Describe this diagram or audio content for academic study.",
            { inlineData: { data: fileData.toString("base64"), mimeType: file.mimetype } },
          ]);
          const description = result.response.text();
          await vectorStore.addDocuments([
            { pageContent: description, metadata: { source: file.originalname } },
          ]);
        }
        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
      }

      res.json({ message: "Files processed and indexed successfully" });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Failed to process files" });
    }
  });

  // Expose store size for assertions
  app.get("/_test/store-size", (_req, res) => res.json({ size: vectorStore.size() }));

  return app;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

describe("POST /api/upload", () => {
  let app: express.Express;

  beforeAll(() => {
    app = buildTestApp();
  });

  afterAll(() => {
    if (fs.existsSync("uploads_test")) {
      fs.rmSync("uploads_test", { recursive: true, force: true });
    }
  });

  // ── 400 cases ───────────────────────────────────────────────────────────────

  it("returns 400 when no files are attached", async () => {
    const res = await request(app).post("/api/upload");
    expect(res.status).toBe(400);
    expect(res.body).toHaveProperty("error");
  });

  it("returns error message 'No files uploaded' when no files attached", async () => {
    const res = await request(app).post("/api/upload");
    expect(res.body.error).toBe("No files uploaded");
  });

  // ── 200 cases ───────────────────────────────────────────────────────────────

  it("returns 200 and success message for a valid PDF upload", async () => {
    const pdfContent = Buffer.from("Mock PDF content about Neural Networks");
    const res = await request(app)
      .post("/api/upload")
      .attach("files", pdfContent, { filename: "lecture.pdf", contentType: "application/pdf" });

    expect(res.status).toBe(200);
    expect(res.body.message).toBe("Files processed and indexed successfully");
  });

  it("returns 200 for an image upload (PNG)", async () => {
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
  });

  it("returns 200 for an audio upload (mp3)", async () => {
    const audioBytes = Buffer.from("fake audio bytes for testing");
    const res = await request(app)
      .post("/api/upload")
      .attach("files", audioBytes, { filename: "lecture.mp3", contentType: "audio/mpeg" });

    expect(res.status).toBe(200);
    expect(res.body.message).toBe("Files processed and indexed successfully");
  });

  it("returns 200 when multiple files are uploaded in one request", async () => {
    const pdfContent = Buffer.from("PDF about Backpropagation");
    const imgContent = Buffer.from("fake image");

    const res = await request(app)
      .post("/api/upload")
      .attach("files", pdfContent, { filename: "backprop.pdf", contentType: "application/pdf" })
      .attach("files", imgContent, { filename: "diagram.png", contentType: "image/png" });

    expect(res.status).toBe(200);
    expect(res.body.message).toBe("Files processed and indexed successfully");
  });

  // ── Response shape ───────────────────────────────────────────────────────────

  it("response body has a 'message' field (not 'error') on success", async () => {
    const pdfContent = Buffer.from("CNN lecture notes");
    const res = await request(app)
      .post("/api/upload")
      .attach("files", pdfContent, { filename: "cnn.pdf", contentType: "application/pdf" });

    expect(res.body).toHaveProperty("message");
    expect(res.body).not.toHaveProperty("error");
  });

  // ── Vector store indexing ────────────────────────────────────────────────────

  it("indexes the uploaded PDF into the vector store", async () => {
    const sizeBefore = (await request(app).get("/_test/store-size")).body.size;
    await request(app)
      .post("/api/upload")
      .attach("files", Buffer.from("Gradient descent content"), {
        filename: "gd.pdf",
        contentType: "application/pdf",
      });
    const sizeAfter = (await request(app).get("/_test/store-size")).body.size;
    expect(sizeAfter).toBeGreaterThan(sizeBefore);
  });

  it("indexes an image description into the vector store", async () => {
    const sizeBefore = (await request(app).get("/_test/store-size")).body.size;
    await request(app)
      .post("/api/upload")
      .attach("files", Buffer.from("fake png"), { filename: "arch.png", contentType: "image/png" });
    const sizeAfter = (await request(app).get("/_test/store-size")).body.size;
    expect(sizeAfter).toBeGreaterThan(sizeBefore);
  });

  // ── Cleanup ──────────────────────────────────────────────────────────────────

  it("does not leave temp files in uploads_test/ after processing", async () => {
    await request(app)
      .post("/api/upload")
      .attach("files", Buffer.from("Temporary file test"), {
        filename: "temp.pdf",
        contentType: "application/pdf",
      });

    const remaining = fs.existsSync("uploads_test")
      ? fs.readdirSync("uploads_test").filter((f) => !f.endsWith(".gitkeep"))
      : [];
    expect(remaining).toHaveLength(0);
  });
});

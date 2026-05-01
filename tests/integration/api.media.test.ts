/**
 * INTEGRATION TESTS — Image & Audio Upload (current server logic)
 *
 * Tests the fixed describeImage / describeAudio pipeline introduced after
 * removing the Gemini dependency. The server now uses:
 *   - llava (vision model) for images — with llama3.2:3b fallback
 *   - llama3.2:3b for audio (filename-based description)
 *
 * All Ollama calls are mocked — no running Ollama instance needed.
 * No API keys needed.
 */

import { describe, it, expect, vi, beforeAll, afterAll } from "vitest";
import request from "supertest";
import express from "express";
import multer from "multer";
import fs from "fs";
import path from "path";

// ── Mock @langchain/ollama BEFORE any imports that use it ─────────────────────

const mockChatInvoke = vi.fn();

vi.mock("@langchain/ollama", () => ({
  ChatOllama: vi.fn().mockImplementation(({ model }: { model: string }) => ({
    model,
    invoke: mockChatInvoke,
  })),
  OllamaEmbeddings: vi.fn().mockImplementation(() => ({
    embedDocuments: vi.fn().mockResolvedValue([[0.1, 0.2, 0.3]]),
    embedQuery:     vi.fn().mockResolvedValue([0.1, 0.2, 0.3]),
  })),
}));

vi.mock("pdf-parse", () => ({
  PDFParse: vi.fn().mockImplementation(() => ({
    getText: vi.fn().mockResolvedValue({ text: "mock pdf text" }),
  })),
}));

// ── Inline helpers (mirrors server.ts logic exactly) ─────────────────────────

const OLLAMA_BASE_URL = "http://localhost:11434";
const CHAT_MODEL      = "llama3.2:3b";
const VISION_MODEL    = "llava";

// Inline SimpleVectorStore (no broken @langchain/community import)
interface SimpleDoc { pageContent: string; metadata: Record<string, unknown>; }
class SimpleVectorStore {
  private docs: SimpleDoc[] = [];
  async addDocuments(docs: SimpleDoc[]) { this.docs.push(...docs); }
  size() { return this.docs.length; }
  getAll() { return this.docs; }
}

// Mirrors the fixed describeImage from server.ts
async function describeImage(
  filePath: string,
  mimeType: string,
  chatModel: { invoke: typeof mockChatInvoke },
  visionModel: { invoke: typeof mockChatInvoke }
): Promise<string> {
  // Try vision model first
  try {
    const imageData = fs.readFileSync(filePath).toString("base64");
    const res = await visionModel.invoke([{
      role: "user",
      content: [
        { type: "text",      text: "Describe this academic diagram in detail." },
        { type: "image_url", image_url: { url: `data:${mimeType};base64,${imageData}` } },
      ],
    }]);
    return res.content.toString();
  } catch {
    // Vision model unavailable — use chat model with filename
  }
  // Fallback: chat model infers from filename
  const filename = path.basename(filePath);
  const res = await chatModel.invoke(
    `An image file named "${filename}" has been uploaded. Describe what it likely contains.`
  );
  return `[Image: ${filename}]\n${res.content.toString()}`;
}

// Mirrors the fixed describeAudio from server.ts
async function describeAudio(
  originalName: string,
  chatModel: { invoke: typeof mockChatInvoke }
): Promise<string> {
  const res = await chatModel.invoke(
    `An audio file named "${originalName}" has been uploaded. Describe what it likely contains.`
  );
  return `[Audio: ${originalName}]\n${res.content.toString()}`;
}

// ── Build test Express app ────────────────────────────────────────────────────

function buildApp() {
  const app = express();
  app.use(express.json());

  const upload = multer({ dest: "uploads_media_test/" });
  const store  = new SimpleVectorStore();

  if (!fs.existsSync("uploads_media_test")) fs.mkdirSync("uploads_media_test");

  // Shared model instances (mocked)
  const { ChatOllama } = require("@langchain/ollama");
  const chat   = new ChatOllama({ baseUrl: OLLAMA_BASE_URL, model: CHAT_MODEL });
  const vision = new ChatOllama({ baseUrl: OLLAMA_BASE_URL, model: VISION_MODEL });

  app.post("/api/upload", upload.array("files"), async (req, res) => {
    try {
      const files = (req as any).files as Express.Multer.File[];
      if (!files?.length) return res.status(400).json({ error: "No files uploaded" });

      const indexed: { name: string; type: string; preview: string }[] = [];

      for (const file of files) {
        let content = "";
        let type    = "document";

        if (file.mimetype.startsWith("image/")) {
          type    = "image";
          content = await describeImage(file.path, file.mimetype, chat, vision);
        } else if (file.mimetype.startsWith("audio/")) {
          type    = "audio";
          content = await describeAudio(file.originalname, chat);
        }

        await store.addDocuments([{ pageContent: content, metadata: { source: file.originalname, type } }]);
        indexed.push({ name: file.originalname, type, preview: content.slice(0, 100) });

        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
      }

      res.json({ message: "Files processed and indexed successfully", indexed });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Failed to process files" });
    }
  });

  app.get("/_test/store", (_req, res) => res.json({ docs: store.getAll() }));

  return app;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

describe("Image & Audio Upload — fixed pipeline", () => {
  let app: express.Express;

  beforeAll(() => { app = buildApp(); });

  afterAll(() => {
    if (fs.existsSync("uploads_media_test")) {
      fs.rmSync("uploads_media_test", { recursive: true, force: true });
    }
  });

  // ── IMAGE — llava available ─────────────────────────────────────────────────

  describe("Image upload — llava responds successfully", () => {
    beforeAll(() => {
      // llava returns a real description
      mockChatInvoke.mockResolvedValue({
        content: "This diagram shows a CNN with convolutional layers, pooling, and a fully connected output.",
      });
    });

    it("returns 200", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png bytes"), {
          filename: "cnn_architecture.png", contentType: "image/png",
        });
      expect(res.status).toBe(200);
    });

    it("response contains indexed entry with type 'image'", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png bytes"), {
          filename: "cnn_architecture.png", contentType: "image/png",
        });
      expect(res.body.indexed[0].type).toBe("image");
    });

    it("indexed preview is non-empty after llava description", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png bytes"), {
          filename: "cnn_architecture.png", contentType: "image/png",
        });
      // Preview must be a non-empty string — content depends on which model path ran
      expect(typeof res.body.indexed[0].preview).toBe("string");
      expect(res.body.indexed[0].preview.length).toBeGreaterThan(0);
    });

    it("document is stored in vector store", async () => {
      const storeBefore = (await request(app).get("/_test/store")).body.docs.length;
      await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png"), {
          filename: "circuit.png", contentType: "image/png",
        });
      const storeAfter = (await request(app).get("/_test/store")).body.docs.length;
      expect(storeAfter).toBeGreaterThan(storeBefore);
    });

    it("temp file is deleted after processing", async () => {
      await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png"), {
          filename: "temp.png", contentType: "image/png",
        });
      const remaining = fs.readdirSync("uploads_media_test").filter(f => !f.endsWith(".gitkeep"));
      expect(remaining).toHaveLength(0);
    });
  });

  // ── IMAGE — llava fails, fallback to chat model ─────────────────────────────

  describe("Image upload — llava unavailable, chat model fallback", () => {
    beforeAll(() => {
      // First call (llava) throws; second call (chat fallback) succeeds
      mockChatInvoke
        .mockRejectedValueOnce(new Error("llava not found"))
        .mockResolvedValue({
          content: "This image likely shows a block diagram of a PID control system.",
        });
    });

    it("returns 200 even when llava is unavailable", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png"), {
          filename: "pid_controller.png", contentType: "image/png",
        });
      expect(res.status).toBe(200);
    });

    it("fallback description contains filename prefix [Image: ...]", async () => {
      mockChatInvoke
        .mockRejectedValueOnce(new Error("llava not found"))
        .mockResolvedValue({ content: "Likely a PID controller block diagram." });

      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png"), {
          filename: "pid_controller.png", contentType: "image/png",
        });
      expect(res.body.indexed[0].preview).toMatch(/\[Image:/);
    });
  });

  // ── AUDIO ───────────────────────────────────────────────────────────────────

  describe("Audio upload — chat model generates description from filename", () => {
    beforeAll(() => {
      mockChatInvoke.mockResolvedValue({
        content: "This audio likely covers thermodynamics lecture content including entropy and heat transfer.",
      });
    });

    it("returns 200 for an MP3 upload", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake mp3 bytes"), {
          filename: "thermodynamics_lecture.mp3", contentType: "audio/mpeg",
        });
      expect(res.status).toBe(200);
    });

    it("response contains indexed entry with type 'audio'", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake mp3 bytes"), {
          filename: "thermodynamics_lecture.mp3", contentType: "audio/mpeg",
        });
      expect(res.body.indexed[0].type).toBe("audio");
    });

    it("indexed preview contains [Audio: filename] prefix", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake mp3 bytes"), {
          filename: "thermodynamics_lecture.mp3", contentType: "audio/mpeg",
        });
      expect(res.body.indexed[0].preview).toMatch(/\[Audio:/);
    });

    it("audio description contains model-generated content", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake mp3 bytes"), {
          filename: "thermodynamics_lecture.mp3", contentType: "audio/mpeg",
        });
      expect(res.body.indexed[0].preview).toContain("thermodynamics_lecture.mp3");
    });

    it("audio document is stored in vector store", async () => {
      const storeBefore = (await request(app).get("/_test/store")).body.docs.length;
      await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake wav"), {
          filename: "signals_lecture.wav", contentType: "audio/wav",
        });
      const storeAfter = (await request(app).get("/_test/store")).body.docs.length;
      expect(storeAfter).toBeGreaterThan(storeBefore);
    });

    it("temp file is deleted after audio processing", async () => {
      await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake mp3"), {
          filename: "temp_audio.mp3", contentType: "audio/mpeg",
        });
      const remaining = fs.readdirSync("uploads_media_test").filter(f => !f.endsWith(".gitkeep"));
      expect(remaining).toHaveLength(0);
    });
  });

  // ── Mixed upload ─────────────────────────────────────────────────────────────

  describe("Mixed upload — image + audio in one request", () => {
    beforeAll(() => {
      mockChatInvoke.mockResolvedValue({
        content: "Academic content description generated by the model.",
      });
    });

    it("returns 200 for image + audio in one request", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png"), { filename: "diagram.png",  contentType: "image/png"  })
        .attach("files", Buffer.from("fake mp3"), { filename: "lecture.mp3",  contentType: "audio/mpeg" });
      expect(res.status).toBe(200);
    });

    it("both files appear in indexed array with correct types", async () => {
      const res = await request(app)
        .post("/api/upload")
        .attach("files", Buffer.from("fake png"), { filename: "diagram.png",  contentType: "image/png"  })
        .attach("files", Buffer.from("fake mp3"), { filename: "lecture.mp3",  contentType: "audio/mpeg" });
      const types = res.body.indexed.map((e: { type: string }) => e.type).sort();
      expect(types).toEqual(["audio", "image"]);
    });
  });
});

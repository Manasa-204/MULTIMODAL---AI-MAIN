import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import multer from "multer";
import cors from "cors";
import fs from "fs";
import { config } from "dotenv";
config();
import { PDFParse } from "pdf-parse";
import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { StateGraph, START, END, Annotation } from "@langchain/langgraph";
import { Document } from "@langchain/core/documents";
import { Embeddings } from "@langchain/core/embeddings";
import weaviate, { type WeaviateClient } from "weaviate-client";

// ─────────────────────────────────────────────────────────────────────────────
// Config
// ─────────────────────────────────────────────────────────────────────────────
const OLLAMA_BASE_URL   = process.env.OLLAMA_BASE_URL    || "http://localhost:11434";
const CHAT_MODEL        = process.env.OLLAMA_CHAT_MODEL   || "llama3.2:3b";
const EMBED_MODEL       = process.env.OLLAMA_EMBED_MODEL  || "nomic-embed-text";
const VISION_MODEL      = process.env.OLLAMA_VISION_MODEL || "llava";
const WEAVIATE_URL      = process.env.WEAVIATE_URL        || "";   // e.g. https://xxx.weaviate.network
const WEAVIATE_API_KEY  = process.env.WEAVIATE_API_KEY    || "";
const WEAVIATE_CLASS    = process.env.WEAVIATE_CLASS      || "EduMindChunk";

// nomic-embed-text produces 768-dim vectors
const EMBED_DIMENSION   = 768;

// ─────────────────────────────────────────────────────────────────────────────
// Knowledge-base registry — tracks every indexed file so the UI can show it
// ─────────────────────────────────────────────────────────────────────────────
interface KBEntry {
  id:           string;
  name:         string;
  type:         "document" | "image" | "audio";
  size:         number;          // bytes
  indexedAt:    string;          // ISO string
  chunkCount:   number;
  preview:      string;          // first 200 chars of extracted content
}

const kbRegistry: KBEntry[] = [];

// ─────────────────────────────────────────────────────────────────────────────
// Vector Store — Pinecone (primary) with in-memory fallback
//
// Pinecone is used when PINECONE_API_KEY is set.
// Falls back to the in-memory cosine store so the app works without a key.
//
// Metadata stored per vector:
//   source   — original filename
//   type     — "document" | "image" | "audio"  (modality tag)
//   modality — same as type, explicit for the embedding layer
//   text     — the chunk content (stored for retrieval without a fetch)
// ─────────────────────────────────────────────────────────────────────────────

interface VectorRecord {
  id:       string;
  content:  string;
  source:   string;
  modality: "document" | "image" | "audio";
  score:    number;
}

// ── In-memory fallback ────────────────────────────────────────────────────────

interface MemEntry { vector: number[]; content: string; source: string; modality: string; }

function cosine(a: number[], b: number[]): number {
  let dot = 0, mA = 0, mB = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; mA += a[i]*a[i]; mB += b[i]*b[i]; }
  return mA && mB ? dot / (Math.sqrt(mA) * Math.sqrt(mB)) : 0;
}

class InMemoryStore {
  private store: MemEntry[] = [];
  constructor(private emb: Embeddings) {}

  async upsert(docs: Document[]): Promise<void> {
    const texts   = docs.map(d => d.pageContent);
    const vectors = await this.emb.embedDocuments(texts);
    for (let i = 0; i < docs.length; i++) {
      this.store.push({
        vector:   vectors[i],
        content:  docs[i].pageContent,
        source:   docs[i].metadata?.source ?? "unknown",
        modality: docs[i].metadata?.type   ?? "document",
      });
    }
  }

  async query(queryText: string, k: number): Promise<VectorRecord[]> {
    if (this.store.length === 0) return [];
    const qVec = await this.emb.embedQuery(queryText);
    return [...this.store]
      .map((e, idx) => ({ idx, score: cosine(qVec, e.vector) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k)
      .map(({ idx, score }) => ({
        id:       String(idx),
        content:  this.store[idx].content,
        source:   this.store[idx].source,
        modality: this.store[idx].modality as VectorRecord["modality"],
        score:    Math.round(score * 1000) / 1000,
      }));
  }
}

// ── Weaviate store ────────────────────────────────────────────────────────────
// Uses Weaviate Cloud (WCD) — free sandbox at https://console.weaviate.cloud
// Collection schema is created automatically on first use.
// ─────────────────────────────────────────────────────────────────────────────

class WeaviateStore {
  constructor(private emb: Embeddings, private client: WeaviateClient) {}

  // Ensure the collection exists (idempotent)
  private async ensureCollection(): Promise<void> {
    const exists = await this.client.collections.exists(WEAVIATE_CLASS);
    if (!exists) {
      await this.client.collections.create({
        name: WEAVIATE_CLASS,
        properties: [
          { name: "text",     dataType: "text"   as const },
          { name: "source",   dataType: "text"   as const },
          { name: "modality", dataType: "text"   as const },
        ],
        // We supply our own vectors (nomic-embed-text via Ollama)
        vectorizers: weaviate.configure.vectors.none(),
      });
    }
  }

  async upsert(docs: Document[]): Promise<void> {
    await this.ensureCollection();
    const texts   = docs.map(d => d.pageContent);
    const vectors = await this.emb.embedDocuments(texts);
    const collection = this.client.collections.get(WEAVIATE_CLASS);

    // Weaviate v3 batch insert
    const objects = docs.map((doc, i) => ({
      properties: {
        text:     doc.pageContent,
        source:   (doc.metadata?.source ?? "unknown") as string,
        modality: (doc.metadata?.type   ?? "document") as string,
      },
      vectors: vectors[i],
    }));

    await collection.data.insertMany(objects);
  }

  async query(queryText: string, k: number): Promise<VectorRecord[]> {
    await this.ensureCollection();
    const qVec       = await this.emb.embedQuery(queryText);
    const collection = this.client.collections.get(WEAVIATE_CLASS);

    const result = await collection.query.nearVector(qVec, {
      limit:              k,
      returnMetadata:     ["certainty"],
      returnProperties:   ["text", "source", "modality"],
    });

    return result.objects.map((obj, i) => ({
      id:       obj.uuid ?? String(i),
      content:  (obj.properties.text     ?? "") as string,
      source:   (obj.properties.source   ?? "unknown") as string,
      modality: (obj.properties.modality ?? "document") as VectorRecord["modality"],
      // certainty is cosine similarity mapped to [0,1]
      score:    Math.round(((obj.metadata?.certainty ?? 0) as number) * 1000) / 1000,
    }));
  }
}

// ── Unified interface ─────────────────────────────────────────────────────────

interface IVectorStore {
  upsert(docs: Document[]): Promise<void>;
  query(queryText: string, k: number): Promise<VectorRecord[]>;
}

// ── Legacy MemoryVectorStore wrapper (keeps existing similaritySearchWithScore API) ──

class MemoryVectorStore {
  private inner: InMemoryStore;
  constructor(emb: Embeddings) { this.inner = new InMemoryStore(emb); }

  async addDocuments(docs: Document[]): Promise<void> {
    return this.inner.upsert(docs);
  }
  async similaritySearch(query: string, k: number): Promise<Document[]> {
    return (await this.similaritySearchWithScore(query, k)).map(([doc]) => doc);
  }
  async similaritySearchWithScore(query: string, k: number): Promise<[Document, number][]> {
    const results = await this.inner.query(query, k);
    return results.map(r => [
      new Document({ pageContent: r.content, metadata: { source: r.source, type: r.modality } }),
      r.score,
    ]);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// PDF text extraction
// ─────────────────────────────────────────────────────────────────────────────
async function extractPdfText(buffer: Buffer): Promise<string> {
  const parser = new PDFParse({ data: buffer });
  const result = await parser.getText();
  return result.text;
}

// ─────────────────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
// Image description
// Tries llava first (multimodal). If not pulled, falls back to llama3.2:3b
// which generates a useful study note from the filename + mime type so the
// file is still meaningfully indexed and queryable.
// ─────────────────────────────────────────────────────────────────────────────
async function describeImage(
  filePath: string,
  mimeType: string,
  prompt = "Describe this academic diagram or image in detail. Identify all labels, axes, components, and relationships visible."
): Promise<string> {
  // ── Try llava (multimodal) ────────────────────────────────────────────────
  try {
    const visionModel = new ChatOllama({ baseUrl: OLLAMA_BASE_URL, model: VISION_MODEL });
    const imageData   = fs.readFileSync(filePath).toString("base64");
    const res = await visionModel.invoke([{
      role: "user",
      content: [
        { type: "text",      text: prompt },
        { type: "image_url", image_url: { url: `data:${mimeType};base64,${imageData}` } },
      ],
    }]);
    return res.content.toString();
  } catch {
    // llava not available — fall through to text fallback
  }

  // ── Fallback: ask the chat model to generate a study note from filename ───
  // This gives a real, searchable description even without a vision model.
  const filename = path.basename(filePath);
  try {
    const res = await model.invoke(
      `An image file named "${filename}" (${mimeType}) has been uploaded for academic study. ` +
      `Based on the filename alone, write a short paragraph describing what this image likely contains ` +
      `and what engineering or science concepts it probably illustrates. Be specific and useful.`
    );
    return `[Image: ${filename}]\n${res.content.toString()}`;
  } catch (err: any) {
    return `[Image file: ${filename}] — ${mimeType} image uploaded for study.`;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Audio description
// Ollama has no native audio transcription model. We use the chat model to
// generate a useful indexed description from the filename so the file is
// searchable and the user gets meaningful feedback.
// ─────────────────────────────────────────────────────────────────────────────
async function describeAudio(originalName: string): Promise<string> {
  try {
    const res = await model.invoke(
      `An audio file named "${originalName}" has been uploaded for academic study. ` +
      `Based on the filename alone, write a short paragraph describing what this audio likely contains ` +
      `and what engineering or science topics it probably covers. Be specific and useful. ` +
      `Also note that for full transcription, the user should install a Whisper-compatible model.`
    );
    return `[Audio: ${originalName}]\n${res.content.toString()}`;
  } catch (err: any) {
    return `[Audio file: ${originalName}] — audio file uploaded for study.`;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Chunk text into overlapping segments for better RAG recall
// ─────────────────────────────────────────────────────────────────────────────
function chunkText(text: string, size = 800, overlap = 100): string[] {
  const chunks: string[] = [];
  let start = 0;
  while (start < text.length) {
    chunks.push(text.slice(start, start + size));
    start += size - overlap;
  }
  return chunks;
}

// ─────────────────────────────────────────────────────────────────────────────
// AI clients
// ─────────────────────────────────────────────────────────────────────────────
const model      = new ChatOllama({ baseUrl: OLLAMA_BASE_URL, model: CHAT_MODEL });
const embeddings = new OllamaEmbeddings({ baseUrl: OLLAMA_BASE_URL, model: EMBED_MODEL });

if (!fs.existsSync("uploads")) fs.mkdirSync("uploads");

// ─────────────────────────────────────────────────────────────────────────────
// Vector store — Weaviate Cloud if URL+key present, in-memory otherwise
// ─────────────────────────────────────────────────────────────────────────────
let vectorStore: IVectorStore;

if (WEAVIATE_URL && WEAVIATE_API_KEY) {
  const wvClient = await weaviate.connectToWeaviateCloud(WEAVIATE_URL, {
    authCredentials: new weaviate.ApiKey(WEAVIATE_API_KEY),
  });
  vectorStore = new WeaviateStore(embeddings, wvClient);
  console.log(`🗄️  Vector DB : Weaviate Cloud (${WEAVIATE_URL})`);
} else {
  vectorStore = new InMemoryStore(embeddings);
  console.log("🗄️  Vector DB : In-memory (set WEAVIATE_URL + WEAVIATE_API_KEY to use Weaviate)");
}

// Legacy wrapper — kept for any code that still calls addDocuments/similaritySearchWithScore
const legacyVectorStore = new MemoryVectorStore(embeddings); // eslint-disable-line @typescript-eslint/no-unused-vars

// ─────────────────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
// Concept description map — enriches related concepts with a short definition
// ─────────────────────────────────────────────────────────────────────────────
const conceptDescriptions: Record<string, string> = {
  // Deep Learning
  "Backpropagation":      "Computes gradients by propagating error backward through the network",
  "Gradients":            "Partial derivatives indicating direction of steepest loss increase",
  "Chain Rule":           "Calculus rule for differentiating composed functions",
  "Loss Function":        "Measures prediction error; guides weight updates during training",
  "Weight Update":        "Adjusts model parameters using gradient descent each iteration",
  "Neurons":              "Basic computational units that apply a weighted sum and activation",
  "Activation Functions": "Introduce non-linearity; determine neuron output (ReLU, Sigmoid…)",
  "Layers":               "Stacked groups of neurons forming the depth of a neural network",
  "Weights":              "Learnable parameters that scale inputs at each connection",
  "Convolution":          "Sliding filter operation that extracts local spatial features",
  "Pooling":              "Downsamples feature maps to reduce spatial dimensions",
  "Feature Maps":         "Output of a convolutional layer representing detected patterns",
  "Computer Vision":      "Field enabling machines to interpret and understand visual data",
  "SGD":                  "Stochastic Gradient Descent — updates weights on mini-batches",
  "Optimization":         "Process of minimising the loss function to improve model accuracy",
  "Machine Learning":     "Algorithms that learn patterns from data without explicit rules",
  "ReLU":                 "Rectified Linear Unit — outputs max(0, x); avoids vanishing gradients",
  "Sigmoid":              "Squashes output to (0,1); used in binary classification outputs",
  "Softmax":              "Converts logits to a probability distribution over classes",
  "Tanh":                 "Hyperbolic tangent; outputs in (−1,1); zero-centred activation",
  // Control Systems
  "PID Controller":       "Proportional-Integral-Derivative controller for closed-loop systems",
  "Transfer Function":    "Laplace-domain ratio of output to input for a linear system",
  "Laplace Transform":    "Converts time-domain signals to the s-domain for analysis",
  "Stability":            "System property ensuring bounded output for bounded input",
  // Thermodynamics
  "Entropy":              "Measure of disorder or unavailable energy in a thermodynamic system",
  "Enthalpy":             "Total heat content of a system at constant pressure",
  "Carnot Cycle":         "Theoretical maximum-efficiency heat engine cycle",
  "Heat Transfer":        "Energy exchange via conduction, convection, or radiation",
  // Circuits
  "Ohm's Law":            "V = IR — relates voltage, current, and resistance",
  "Kirchhoff's Laws":     "KCL and KVL — conservation of current and voltage in circuits",
  "Capacitor":            "Stores energy in an electric field; opposes voltage changes",
  "Inductor":             "Stores energy in a magnetic field; opposes current changes",
  // Algorithms
  "Big-O Notation":       "Describes algorithm time/space complexity as input size grows",
  "Sorting":              "Arranging elements in order; e.g. quicksort O(n log n)",
  "Graph Traversal":      "BFS/DFS algorithms for visiting nodes in a graph",
  "Dynamic Programming":  "Solves problems by breaking them into overlapping subproblems",
  // Signals
  "Fourier Transform":    "Decomposes a signal into its constituent frequency components",
  "Sampling":             "Converting a continuous signal to discrete values at intervals",
  "Frequency Domain":     "Representation of a signal by its frequency content",
  "Filters":              "Systems that pass or attenuate specific frequency ranges",
};

// Knowledge Graph (engineering-focused)
// ─────────────────────────────────────────────────────────────────────────────
const knowledgeGraph: Record<string, string[]> = {
  "Neural Networks":      ["Backpropagation", "Activation Functions", "Layers", "Weights"],
  "Backpropagation":      ["Gradients", "Chain Rule", "Loss Function", "Weight Update"],
  "CNN":                  ["Convolution", "Pooling", "Feature Maps", "Computer Vision"],
  "Deep Learning":        ["Neural Networks", "SGD", "Optimization", "Machine Learning"],
  "Activation Functions": ["ReLU", "Sigmoid", "Softmax", "Tanh"],
  "Control Systems":      ["PID Controller", "Transfer Function", "Laplace Transform", "Stability"],
  "Thermodynamics":       ["Entropy", "Enthalpy", "Carnot Cycle", "Heat Transfer"],
  "Circuits":             ["Ohm's Law", "Kirchhoff's Laws", "Capacitor", "Inductor"],
  "Algorithms":           ["Big-O Notation", "Sorting", "Graph Traversal", "Dynamic Programming"],
  "Signals":              ["Fourier Transform", "Sampling", "Frequency Domain", "Filters"],
};

// ─────────────────────────────────────────────────────────────────────────────
// LangGraph workflow
// ─────────────────────────────────────────────────────────────────────────────
const TutorState = Annotation.Root({
  query:          Annotation<string>(),
  intent:         Annotation<"explanation" | "summary" | "quiz">(),
  context:        Annotation<string[]>(),
  sources:        Annotation<string[]>(),
  graphConcepts:  Annotation<string[]>(),
  initialResults:  Annotation<{ content: string; score: number; source: string }[]>(),
  rerankedResults: Annotation<{ content: string; score: number; source: string; used: boolean }[]>(),
  response:        Annotation<string>(),
});

const classifierNode = async (state: typeof TutorState.State) => {
  const prompt = `Classify this academic query into exactly one word — "explanation", "summary", or "quiz". Reply with only that one word.\n\nQuery: ${state.query}`;
  const res  = await model.invoke(prompt);
  const text = res.content.toString().toLowerCase().trim();
  let intent: "explanation" | "summary" | "quiz" = "explanation";
  if (text.includes("summary")) intent = "summary";
  else if (text.includes("quiz")) intent = "quiz";
  return { intent };
};

const retrieverNode = async (state: typeof TutorState.State) => {
  // Query the active vector store (Pinecone or in-memory)
  const results = await vectorStore.query(state.query, 4);

  const context = results.map(r => r.content);
  const sources = [...new Set(results.map(r => r.source).filter(Boolean))];

  const initialResults = results.map(r => ({
    content: r.content,
    score:   r.score,
    source:  r.source,
    modality: r.modality,
  }));

  const queryWords = state.query
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, "")
    .split(/\s+/)
    .filter(Boolean);

  const rerankedResults = initialResults
    .map((r) => {
      const contentLower = r.content.toLowerCase();
      const matchCount   = queryWords.filter((w) => contentLower.includes(w)).length;
      const overlap      = queryWords.length > 0 ? matchCount / queryWords.length : 0;
      const newScore     = Math.round((r.score * 0.7 + overlap * 0.3) * 1000) / 1000;
      return { content: r.content, score: newScore, source: r.source, modality: r.modality };
    })
    .sort((a, b) => b.score - a.score)
    .map((r, i) => ({ ...r, used: i < 2 }));

  const words   = state.query.split(" ");
  const related = new Set<string>();
  for (const word of words) {
    const clean = word.replace(/[?,.!]/g, "");
    if (knowledgeGraph[clean]) knowledgeGraph[clean].forEach((c) => related.add(c));
  }
  return { context, sources, initialResults, rerankedResults, graphConcepts: Array.from(related) };
};

const generatorNode = async (state: typeof TutorState.State) => {
  const contextStr = state.context.length > 0
    ? `Context from uploaded materials:\n${state.context.join("\n\n---\n")}`
    : "No uploaded materials — answer from your own knowledge.";
  const graphStr = state.graphConcepts.length > 0
    ? `\nRelated concepts: ${state.graphConcepts.join(", ")}`
    : "";

  let systemPrompt: string;
  if (state.intent === "summary") {
    systemPrompt = "You are an expert engineering tutor. Provide a clear, structured summary with key takeaways.";
  } else if (state.intent === "quiz") {
    systemPrompt = "You are an expert engineering tutor. Generate exactly 3 multiple choice questions (A/B/C/D) with the correct answer clearly marked.";
  } else {
    systemPrompt = "You are an expert engineering tutor. Give a thorough, well-structured explanation with examples where helpful.";
  }

  const res = await model.invoke([
    ["system", systemPrompt],
    ["user",   `${contextStr}${graphStr}\n\nQuestion: ${state.query}`],
  ]);
  return { response: res.content.toString() };
};

const workflow = new StateGraph(TutorState)
  .addNode("classifier", classifierNode)
  .addNode("retriever",  retrieverNode)
  .addNode("generator",  generatorNode)
  .addEdge(START,        "classifier")
  .addEdge("classifier", "retriever")
  .addEdge("retriever",  "generator")
  .addEdge("generator",  END);

const appletAgent = workflow.compile();

// ─────────────────────────────────────────────────────────────────────────────
// Express server
// ─────────────────────────────────────────────────────────────────────────────
async function startServer() {
  const app  = express();
  const PORT = Number(process.env.PORT) || 3000;

  app.use(cors());
  app.use(express.json({ limit: "50mb" }));

  const upload = multer({ dest: "uploads/", limits: { fileSize: 50 * 1024 * 1024 } });

  // ── GET /api/kb — return the knowledge base registry ─────────────────────
  app.get("/api/kb", (_req, res) => {
    res.json({ entries: kbRegistry });
  });

  // ── DELETE /api/kb/:id — remove an entry ─────────────────────────────────
  app.delete("/api/kb/:id", (req, res) => {
    const idx = kbRegistry.findIndex((e) => e.id === req.params.id);
    if (idx === -1) return res.status(404).json({ error: "Not found" });
    kbRegistry.splice(idx, 1);
    res.json({ ok: true });
  });

  // ── POST /api/kb/explain-image — explain an image already in the KB ──────
  // Body: { name: string, prompt?: string }
  // The image must have been uploaded; we re-describe it with a custom prompt.
  app.post("/api/kb/explain-image", express.json(), async (req, res) => {
    const { base64, mimeType, prompt } = req.body as {
      base64: string; mimeType: string; prompt?: string;
    };
    if (!base64 || !mimeType) return res.status(400).json({ error: "base64 and mimeType required" });
    try {
      const visionModel = new ChatOllama({ baseUrl: OLLAMA_BASE_URL, model: VISION_MODEL });
      const userPrompt  = prompt || "Explain this diagram or image in detail for an engineering student.";
      const tmpPath     = path.join("uploads", `tmp_${Date.now()}`);
      fs.writeFileSync(tmpPath, Buffer.from(base64, "base64"));
      const description = await describeImage(tmpPath, mimeType, userPrompt);
      fs.unlinkSync(tmpPath);
      res.json({ description });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Image explanation failed" });
    }
  });

  // ── POST /api/upload ──────────────────────────────────────────────────────
  app.post("/api/upload", upload.array("files"), async (req, res) => {
    try {
      const files = (req as any).files as Express.Multer.File[];
      if (!files || files.length === 0) return res.status(400).json({ error: "No files uploaded" });

      const indexed: KBEntry[] = [];

      for (const file of files) {
        let content  = "";
        let fileType: KBEntry["type"] = "document";

        if (file.mimetype === "application/pdf") {
          fileType = "document";
          const buffer = fs.readFileSync(file.path);
          content = await extractPdfText(buffer);

        } else if (file.mimetype.startsWith("image/")) {
          fileType = "image";
          content  = await describeImage(file.path, file.mimetype);

        } else if (file.mimetype.startsWith("audio/")) {
          fileType = "audio";
          content  = await describeAudio(file.originalname);

        } else {
          // Plain text / other
          fileType = "document";
          content  = fs.readFileSync(file.path, "utf-8");
        }

        // Chunk and index — tag each chunk with modality for the embedding layer
        const chunks = chunkText(content);
        const docs   = chunks.map((chunk) =>
          new Document({
            pageContent: chunk,
            metadata: {
              source:   file.originalname,
              type:     fileType,       // "document" | "image" | "audio"
              modality: fileType,       // explicit modality tag for retrieval
            },
          })
        );
        await vectorStore.upsert(docs);

        // Register in KB
        const entry: KBEntry = {
          id:         crypto.randomUUID(),
          name:       file.originalname,
          type:       fileType,
          size:       file.size,
          indexedAt:  new Date().toISOString(),
          chunkCount: chunks.length,
          preview:    content.slice(0, 200).replace(/\s+/g, " ").trim(),
        };
        kbRegistry.push(entry);
        indexed.push(entry);

        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
      }

      res.json({ message: "Files processed and indexed successfully", indexed });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Failed to process files" });
    }
  });

  // ── POST /api/query ───────────────────────────────────────────────────────
  app.post("/api/query", async (req, res) => {
    const { query } = req.body;
    if (!query?.trim()) return res.status(400).json({ error: "Query is required" });
    try {
      const result = await appletAgent.invoke({ query });
      res.json({
        answer:          result.response,
        intent:          result.intent,
        related:         result.graphConcepts.map((name: string) => ({
          name,
          description: conceptDescriptions[name] ?? "",
        })),
        sources:         result.sources ?? [],
        initialResults:  result.initialResults ?? [],
        rerankedResults: result.rerankedResults ?? [],
        contextUsed:     (result.context?.length ?? 0) > 0,
      });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Agent execution failed" });
    }
  });

  // ── Vite / static ─────────────────────────────────────────────────────────
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({ server: { middlewareMode: true }, appType: "spa" });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => res.sendFile(path.join(distPath, "index.html")));
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`\n🚀  http://localhost:${PORT}`);
    console.log(`    Chat    : ${CHAT_MODEL}`);
    console.log(`    Embed   : ${EMBED_MODEL} (dim=${EMBED_DIMENSION})`);
    console.log(`    Vision  : ${VISION_MODEL} (optional — pull with: ollama pull llava)`);
    console.log(`    VectorDB: ${WEAVIATE_URL ? `Weaviate [${WEAVIATE_CLASS}]` : "In-memory (fallback)"}\n`);
  });
}

startServer();

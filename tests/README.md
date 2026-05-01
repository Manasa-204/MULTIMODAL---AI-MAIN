# Test Suite — Agentic Multi-Modal Tutor

## Structure

```
tests/
├── README.md                  ← This file
├── unit/
│   ├── knowledgeGraph.test.ts ← Knowledge Graph logic
│   ├── intentClassifier.test.ts ← LangGraph classifier node
│   └── ragPipeline.test.ts    ← Vector store + retrieval
├── integration/
│   ├── api.upload.test.ts     ← POST /api/upload
│   └── api.query.test.ts      ← POST /api/query
├── e2e/
│   └── tutorFlow.test.ts      ← Full end-to-end flow
├── fixtures/
│   ├── sample.pdf             ← Minimal PDF for upload tests
│   └── mockResponses.ts       ← Shared mock data
└── setup.ts                   ← Global test setup
```

## Running Tests

```bash
# Install test dependencies first
npm install --save-dev vitest @vitest/coverage-v8 supertest @types/supertest

# Run all tests (single pass, no watch)
npx vitest run

# Run with coverage
npx vitest run --coverage

# Run a specific suite
npx vitest run tests/unit/knowledgeGraph.test.ts
```

## Test Categories

| Category    | What it tests                                      | Needs API key? |
|-------------|---------------------------------------------------|----------------|
| Unit        | Pure logic: graph, intent parsing, chunking        | No             |
| Integration | HTTP endpoints with mocked AI calls                | No (mocked)    |
| E2E         | Full pipeline against real Gemini API              | Yes            |

import { EMBED_MODEL } from "../src/ingest.js";
import { test, describe } from "node:test";
import assert from "node:assert/strict";
import worker, { LLM_MODEL, FALLBACK_LLM } from "../src/index.js";

function env({ fastError, fallbackOutput, fallbackError } = {}) {
  const calls = [];
  return {
    calls,
    AI: {
      run: async (model, input) => {
        calls.push(model);
        if (model === EMBED_MODEL) return { data: [[0.1, 0.2]] };
        if (model.includes("reranker")) return { response: [{ id: 0, score: 0.9 }] };
        if (model === FALLBACK_LLM) {
          if (fallbackError) throw new Error(fallbackError);
          return fallbackOutput;
        }
        if (model === LLM_MODEL) {
          if (fastError) throw new Error(fastError);
          calls.fastInputs = [...(calls.fastInputs || []), input];
          return { response: "Fast answer." };
        }
        throw new Error(`5028: ${model} was deprecated`);
      },
    },
    VECTORIZE: {
      query: async () => ({ matches: [{ score: 0.8, metadata: { text: "DataForge runs every day at 6am.", source: "profile" } }] }),
    },
  };
}

const ask = (body) =>
  new Request("https://rag.example/ask", {
    method: "POST",
    headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.7" },
    body: JSON.stringify(body),
  });

describe("POST /ask fast model", () => {
  test("uses a current Workers AI model, not the deprecated llama-3.1-8b", async () => {
    assert.doesNotMatch(LLM_MODEL, /llama-3\.1-8b/);
    const e = env();
    const data = await (await worker.fetch(ask({ question: "How often does DataForge run?" }), e)).json();
    assert.equal(data.answer, "Fast answer.");
    assert.equal(data.mode, "fast");
    assert.ok(e.calls.includes(LLM_MODEL));
  });

  test("adds the UTC clock to the system context only for date or time questions", async () => {
    const normal = env();
    await worker.fetch(ask({ question: "What technologies does DataForge use?" }), normal);
    assert.doesNotMatch(normal.calls.fastInputs[0].messages[0].content, /Текущая дата и время UTC/);

    const timeQ = env();
    await worker.fetch(ask({ question: "What is the date today?" }), timeQ);
    assert.match(timeQ.calls.fastInputs[0].messages[0].content, /Текущая дата и время UTC \d{4}-\d{2}-\d{2}T/);
  });

  test("tries the configured secondary model and removes thinking when the primary fails", async () => {
    const e = env({ fastError: "5028: model deprecated", fallbackOutput: { response: "<think>ok</think>Every day at 6am." } });
    const data = await (await worker.fetch(ask({ question: "How often does DataForge run?" }), e)).json();
    assert.equal(data.answer, "Every day at 6am.");
    assert.equal(data.mode, "fast");
    assert.deepEqual(e.calls.slice(-2), [LLM_MODEL, FALLBACK_LLM]);
    assert.equal(data.error, undefined);
  });

  test("returns an explicit error instead of a blank answer when every model fails", async () => {
    const e = env({ fastError: "down", fallbackError: "down" });
    const response = await worker.fetch(ask({ question: "q" }), e);
    assert.equal(response.status, 503);
    const data = await response.json();
    assert.equal(data.answer, undefined);
    assert.match(data.error, /ИИ пока не ответил/);
  });
});

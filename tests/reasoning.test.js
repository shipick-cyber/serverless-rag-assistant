import { EMBED_MODEL } from "../src/ingest.js";
import { test, describe } from "node:test";
import assert from "node:assert/strict";
import worker from "../src/index.js";
import { finalText, wantsReasoning, REASONING_MODEL, REASONING_MAX_TOKENS } from "../src/reasoning.js";

describe("finalText", () => {
  test("accepts a binding response but discards hidden blocks",()=>{
    assert.equal(finalText({response:"<think>private</think>Final."}),"Final.");
    assert.equal(finalText({response:"private</think>Final."}),"Final.");
    assert.equal(finalText({response:"<think>unfinished"}),"");
  });
  test("accepts chat completions and drops truncated answers",()=>{
    assert.equal(finalText({choices:[{message:{content:"Answer"},finish_reason:"stop"}]}),"Answer");
    assert.equal(finalText({choices:[{message:{content:"Partial"},finish_reason:"length"}]}),"");
  });
  test("extracts only final messages from Responses API output",()=>{
    const output=[{type:"reasoning",content:[{text:"private"}]},{type:"message",content:[{type:"output_text",text:"Answer"}]}];
    assert.equal(finalText({output}),"Answer");
    assert.equal(finalText({output,status:"incomplete"}),"");
  });
  test("uses a current reasoning model",()=>assert.equal(REASONING_MODEL,"@cf/openai/gpt-oss-20b"));
  test("rejects null and invalid outputs",()=>{assert.equal(finalText(null),"");assert.equal(finalText({response:{}}),"");});
});

describe("wantsReasoning", () => {
  const url = (qs = "") => new URL(`https://rag.example/ask${qs}`);
  test("is off by default", () => assert.equal(wantsReasoning({ question: "q" }, url()), false));
  test("turns on with reasoning: true in the body", () => assert.equal(wantsReasoning({ reasoning: true }, url()), true));
  test("turns on with ?reasoning=true", () => assert.equal(wantsReasoning({}, url("?reasoning=true")), true));
  test("stays off for reasoning=false", () => assert.equal(wantsReasoning({ reasoning: "false" }, url("?reasoning=0")), false));
});

function askEnv({ reasoningOutput, reasoningError } = {}) {
  const calls = [];
  return {
    calls,
    AI: {
      run: async (model, input) => {
        calls.push({ model, input });
        if (model === EMBED_MODEL) return { data: [[0.1, 0.2]] };
        if (model.includes("reranker")) return { response: [{ id: 0, score: 0.9 }] };
        if (model === REASONING_MODEL) {
          if (reasoningError) throw new Error(reasoningError);
          return reasoningOutput;
        }
        return { response: "Fast answer." };
      },
    },
    VECTORIZE: {
      query: async () => ({ matches: [{ score: 0.8, metadata: { text: "DataForge runs every day at 6am.", source: "profile" } }] }),
    },
  };
}

const ask = (body, qs = "") =>
  new Request(`https://rag.example/ask${qs}`, {
    method: "POST",
    headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.7" },
    body: JSON.stringify(body),
  });

const models = (env) => env.calls.map((c) => c.model);

describe("POST /ask reasoning mode", () => {
  test("uses the fast model unless reasoning is requested", async () => {
    const env = askEnv();
    const data = await (await worker.fetch(ask({ question: "How often does DataForge run?" }), env)).json();
    assert.equal(data.mode, "fast");
    assert.equal(data.answer, "Fast answer.");
    assert.equal(data.reasoning, undefined);
    assert.ok(!models(env).includes(REASONING_MODEL));
  });

  test("returns only the final answer and source labels in enhanced mode", async () => {
    const env = askEnv({ reasoningOutput: { response: "<think>Context [1] says 6am daily.</think>\n\nEvery day at 6am.", usage: { completion_tokens: 40 } } });
    const data = await (await worker.fetch(ask({ question: "How often does DataForge run?", reasoning: true }), env)).json();
    assert.equal(data.mode, "reasoning");
    assert.equal(data.answer, "Every day at 6am.");
    assert.equal(data.reasoning, undefined);
    assert.deepEqual(data.evidence, ["profile"]);
    assert.deepEqual(data.sources, ["profile"]);

    const call = env.calls.find((c) => c.model === REASONING_MODEL);
    assert.equal(call.input.max_tokens, REASONING_MAX_TOKENS);
    assert.deepEqual(call.input.messages.map((m) => m.role), ["system","user"]);
    assert.match(call.input.messages[0].content, /ONLY the context/);
    assert.match(call.input.messages[1].content, /DataForge runs every day at 6am\./);
  });

  test("accepts ?reasoning=true", async () => {
    const env = askEnv({ reasoningOutput: { response: "ok</think>Daily." } });
    const data = await (await worker.fetch(ask({ question: "q" }, "?reasoning=true"), env)).json();
    assert.equal(data.mode, "reasoning");
    assert.equal(data.answer, "Daily.");
  });

  test("falls back to the fast model when the reasoning provider fails", async () => {
    const env = askEnv({ reasoningError: "capacity exceeded" });
    const data = await (await worker.fetch(ask({ question: "q", reasoning: true }), env)).json();
    assert.equal(data.mode, "fast");
    assert.equal(data.fallback, true);
    assert.equal(data.answer, "Fast answer.");
  });

  test("falls back when the thinking runs out of tokens", async () => {
    const env = askEnv({ reasoningOutput: { response: "<think>Let me look at every chunk", usage: { completion_tokens: REASONING_MAX_TOKENS } } });
    const data = await (await worker.fetch(ask({ question: "q", reasoning: true }), env)).json();
    assert.equal(data.mode, "fast");
    assert.equal(data.fallback, true);
  });
});

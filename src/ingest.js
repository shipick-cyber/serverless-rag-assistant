// Ingestion helpers shared by POST /ingest and POST /ingest-url.
// Kept separate from the Worker entry so they can be unit-tested with `node --test`.

import { chunkText, CHUNK_SIZE, AVG_CHUNK_CHARS } from "./chunker.js";
import { sanitize } from "./guard.js";

export { chunkText, CHUNK_SIZE, AVG_CHUNK_CHARS };

export const EMBED_MODEL = "@cf/baai/bge-m3";
export const MAX_CHUNKS = 1500;
export const EMBED_BATCH = 50;
export const INSERT_BATCH = 100;
export const DELETE_BATCH = 100;
export const MAX_READER_CHARS = 500_000;
export const MAX_URL_LENGTH = 2048;
export const READER_URL = "https://r.jina.ai/";
export const READER_TIMEOUT_MS = 25_000;
export const DIRECT_TIMEOUT_MS = 20_000;
export const MAX_DIRECT_BYTES = 3_000_000;
export const DIRECT_USER_AGENT = "Mozilla/5.0 (compatible; serverless-rag-assistant/1.0; +https://github.com/juanberrio0399/serverless-rag-assistant)";

export async function ingestText(env, text, source) {
  const { text: clean, removed } = sanitize(text);
  const all = chunkText(clean);
  const chunks = all.slice(0, MAX_CHUNKS);
  const vectors = [];
  for (let i = 0; i < chunks.length; i += EMBED_BATCH) {
    const batch = chunks.slice(i, i + EMBED_BATCH);
    const { data } = await env.AI.run(EMBED_MODEL, { text: batch });
    if (!Array.isArray(data) || data.length !== batch.length) {
      throw new Error("Embedding model returned an unexpected response.");
    }
    vectors.push(...data);
  }
  const vectorIds = chunks.map(() => crypto.randomUUID());
  const records = chunks.map((chunk, i) => ({
    id: vectorIds[i],
    values: vectors[i],
    metadata: { text: chunk, source },
  }));
  for (let i = 0; i < records.length; i += INSERT_BATCH) {
    await env.VECTORIZE.insert(records.slice(i, i + INSERT_BATCH));
  }
  return {
    chunks: chunks.length,
    totalChunks: all.length,
    vectorIds,
    truncated: all.length > chunks.length,
    ...(Object.values(removed).some((n) => n > 0) ? { sanitized: removed } : {}),
  };
}

export async function deleteVectorsByIds(env, ids) {
  if (!env.VECTORIZE || typeof env.VECTORIZE.deleteByIds !== "function") {
    return { ok: false, reason: "deleteByIds_unsupported" };
  }
  const list = Array.isArray(ids) ? ids.filter(Boolean) : [];
  if (!list.length) return { ok: true, deleted: 0 };
  for (let i = 0; i < list.length; i += DELETE_BATCH) {
    await env.VECTORIZE.deleteByIds(list.slice(i, i + DELETE_BATCH));
  }
  return { ok: true, deleted: list.length };
}

export function cleanSource(source, fallback = "manual") {
  const s = typeof source === "string" ? source.trim() : "";
  return (s || fallback).slice(0, 300);
}

const PRIVATE_V4 = [/^127\./, /^10\./, /^192\.168\./, /^169\.254\./, /^172\.(1[6-9]|2\d|3[01])\./, /^0\./, /^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\./];
export function parseTargetUrl(raw) {
  const value = typeof raw === "string" ? raw.trim() : "";
  if (!value) return { error: "Missing 'url' in body." };
  if (value.length > MAX_URL_LENGTH) return { error: `URL is longer than ${MAX_URL_LENGTH} characters.` };
  let url;
  try {
    url = new URL(value);
  } catch {
    return { error: "Invalid URL." };
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return { error: "Only http and https URLs are supported." };
  if (url.username || url.password) return { error: "URLs with credentials are not allowed." };
  const host = url.hostname.toLowerCase();
  const isV6 = host.startsWith("[");
  if (
    host === "localhost" || host.endsWith(".localhost") || host.endsWith(".local") || host.endsWith(".internal") ||
    PRIVATE_V4.some((re) => re.test(host)) ||
    (isV6 && (host === "[::1]" || host === "[::]" || /^\[(fc|fd|fe8|fe9|fea|feb)/.test(host) || host.startsWith("[::ffff:")))
  ) {
    return { error: "Local and private network addresses are not allowed." };
  }
  return { url: url.toString() };
}

export async function fetchReadable(url, fetchImpl = fetch, { apiKey } = {}) {
  let res;
  try {
    res = await fetchImpl(READER_URL, {
      method: "POST",
      headers: {
        accept: "text/plain",
        "content-type": "application/json",
        ...(apiKey ? { authorization: `Bearer ${apiKey}` } : {}),
      },
      body: JSON.stringify({ url }),
      signal: AbortSignal.timeout(READER_TIMEOUT_MS),
    });
  } catch (e) {
    const timeout = e && (e.name === "TimeoutError" || e.name === "AbortError");
    return { status: 504, error: timeout ? "The page took too long to read." : "Could not reach the page reader." };
  }
  const raw = await res.text().catch(() => "");
  if (!res.ok) {
    const status = res.status === 422 || res.status === 400 ? 422 : res.status === 429 ? 429 : 502;
    return { status, error: `The page could not be read (${res.status}): ${raw.replace(/\s+/g, " ").slice(0, 200)}` };
  }
  const marker = raw.indexOf("Markdown Content:");
  const body = marker >= 0 ? raw.slice(marker + "Markdown Content:".length) : raw;
  const title = (raw.slice(0, marker >= 0 ? marker : 0).match(/^Title:[ \t]*(.+)$/m) || [])[1];
  const text = `${title ? `# ${title.trim()}\n\n` : ""}${body.trim()}`.slice(0, MAX_READER_CHARS);
  return { text };
}

const ENTITY = /&(nbsp|amp|lt|gt|quot|apos|#39|#x[0-9a-f]+|#\d+);/gi;
const NAMED = { nbsp: " ", amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", "#39": "'" };
function decodeEntity(match, name) {
  const key = name.toLowerCase();
  if (key in NAMED) return NAMED[key];
  const code = key.startsWith("#x") ? parseInt(key.slice(2), 16) : Number(key.slice(1));
  return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match;
}

export function htmlToText(html) {
  const title = (html.match(/<title[^>]*>([\s\S]*?)<\/title>/i) || [])[1];
  const text = html
    .replace(/<(script|style|noscript|template|svg|head)[^>]*>[\s\S]*?<\/\1>/gi, " ")
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(/<\/(p|div|section|article|li|tr|h[1-6]|blockquote|pre)>/gi, "\n")
    .replace(/<(br|hr)\s*\/?>/gi, "\n")
    .replace(/<[^>]+>/g, " ")
    .replace(ENTITY, decodeEntity)
    .replace(/[^\S\n]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return { title: title ? title.replace(/\s+/g, " ").trim() : "", text };
}

const MAX_REDIRECTS = 5;
export async function fetchDirect(url, fetchImpl = fetch) {
  let res;
  try {
    let target = url;
    for (let hop = 0; ; hop++) {
      res = await fetchImpl(target, {
        headers: { accept: "text/html,text/plain;q=0.9,*/*;q=0.1", "user-agent": DIRECT_USER_AGENT },
        redirect: "manual",
        signal: AbortSignal.timeout(DIRECT_TIMEOUT_MS),
      });
      if (res.status < 300 || res.status >= 400) break;
      const loc = res.headers.get("location");
      if (!loc) break;
      if (hop >= MAX_REDIRECTS) return { status: 502, error: "Too many redirects." };
      const next = parseTargetUrl(new URL(loc, target).toString());
      if (next.error) return { status: 400, error: `Redirect blocked: ${next.error}` };
      target = next.url;
    }
  } catch (e) {
    const timeout = e && (e.name === "TimeoutError" || e.name === "AbortError");
    return { status: timeout ? 504 : 502, error: timeout ? "The page took too long to load." : "Could not reach the page." };
  }
  if (!res.ok) return { status: res.status === 404 || res.status === 410 ? 422 : 502, error: `The page answered ${res.status}.` };
  const type = (res.headers.get("content-type") || "").toLowerCase();
  if (!type.includes("text/html") && !type.includes("text/plain") && !type.includes("xml")) {
    return { status: 415, error: `The page is not text (${type.split(";")[0] || "unknown type"}).` };
  }
  const raw = (await res.text().catch(() => "")).slice(0, MAX_DIRECT_BYTES);
  const parsed = type.includes("text/plain") ? { title: "", text: raw.trim() } : htmlToText(raw);
  return { text: `${parsed.title ? `# ${parsed.title}\n\n` : ""}${parsed.text}`.slice(0, MAX_READER_CHARS) };
}

export async function readPage(url, { fetchImpl = fetch, apiKey } = {}) {
  const read = await fetchReadable(url, fetchImpl, { apiKey });
  if (!read.error) return { ...read, via: "reader" };

  const direct = await fetchDirect(url, fetchImpl);
  if (!direct.error) return { ...direct, via: "direct" };
  return { status: read.status, error: `${read.error} Direct fetch also failed: ${direct.error}` };
}

export async function checkIngestToken(request, env) {
  const expected = env.INGEST_TOKEN;
  if (!expected) return "disabled";
  const header = request.headers.get("authorization") || "";
  const token = header.startsWith("Bearer ") ? header.slice(7).trim() : "";
  if (!token) return "unauthorized";
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(token)),
    crypto.subtle.digest("SHA-256", enc.encode(expected)),
  ]);
  const x = new Uint8Array(a);
  const y = new Uint8Array(b);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0 ? "ok" : "unauthorized";
}

export async function isRateLimited(request, env, scope) {
  if (!env.RATE_LIMITER) return false;
  const ip = request.headers.get("cf-connecting-ip") || "anonymous";
  const { success } = await env.RATE_LIMITER.limit({ key: `${scope}:${ip}` });
  return !success;
}

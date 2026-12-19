// Real Worker storage and signatures, with local AI and Vectorize bindings.
import { createExecutionContext, waitOnExecutionContext } from "cloudflare:test";
import { env } from "cloudflare:workers";
import { afterEach, expect, it, vi } from "vitest";
import worker from "../../src/index.js";
import { EMBED_MODEL } from "../../src/ingest.js";

const token="test-ingest-token";
const auth={authorization:"Bearer "+token};
const question={question:"Какого цвета метка?",correct:"Синяя",wrong1:"Красная",wrong2:"Белая",tags:["экзамен","АДС"]};
async function call(path,body,headers={}){
  const form=body instanceof FormData;
  const req=new Request("https://worker.test"+path,{
    method:body===undefined?"GET":"POST",
    headers:{...(!form?{"content-type":"application/json"}:{}),...headers},
    body:form?body:JSON.stringify(body)
  });
  const ctx=createExecutionContext();
  const response=await worker.fetch(req,{...env,DB:env.DB,KV_STORAGE:env.KV_STORAGE,AI:env.AI,VECTORIZE:env.VECTORIZE,
    INGEST_TOKEN:token,TELEGRAM_BOT_USERNAME:"local_test_bot"},ctx);
  await waitOnExecutionContext(ctx);
  return response;
}
async function account(id){
  // Create a local session only in the isolated D1 instance.
  await call("/quiz/api/me");
  const key=("local-session-"+id).padEnd(40,"A");
  const bytes=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(key));
  const hash=Array.from(new Uint8Array(bytes),b=>b.toString(16).padStart(2,"0")).join("");
  await env.DB.prepare("INSERT OR REPLACE INTO users VALUES(?,?,?,?)").bind(id,"Фамилия "+id,"Цех",Date.now()).run();
  await env.DB.prepare("INSERT OR REPLACE INTO quiz_access VALUES(?,?,'web',?)").bind(hash,id,Date.now()+60000).run();
  return (path,body)=>call("/quiz/api/"+path,body,{authorization:"Bearer "+key});
}
afterEach(()=>vi.restoreAllMocks());

it("keeps the form manual and separates the QR login, dashboard and source preview",async()=>{
  const quiz=await (await call("/quiz?tab=create")).text();
  expect(quiz).toContain('id="editor"');
  for(const marker of ['id="generate"','id="ask-q"','Создать или открыть экзамен'])expect(quiz).not.toContain(marker);
  expect(await (await call("/testing")).text()).toContain('id="new-qr"');
  expect(await (await call("/prepare")).text()).toContain('id="transfer"');
  const pair=await (await call("/quiz/api/pair",{})).json();
  expect(pair.link).toMatch(/^https:\/\/t\.me\/local_test_bot\?start=web_/);
  expect(pair.link).not.toContain(pair.proof);
  expect((await (await call("/quiz/api/pair/status",{proof:pair.proof})).json()).waiting).toBe(true);
});

it("limits exam-only questions to the author's editor and exam picker, even for direct ID requests",async()=>{
  const a=await account("1001"),b=await account("1002");
  const {id}=await (await a("create",question)).json();
  expect(id).toBeTruthy();
  const isMine=rows=>rows.questions.some(q=>q.id===id);
  expect(isMine(await (await a("bank",{tags:["экзамен"]})).json())).toBe(true);
  expect(isMine(await (await b("bank",{tags:["АДС"]})).json())).toBe(false);
  for(const who of [a,b]){
    expect(isMine(await (await who("questions")).json())).toBe(false);
    expect((await who("answer",{question_id:id,choice:question.correct})).status).toBe(400);
    expect((await who("rate",{question_id:id,rating:5})).status).toBe(404);
  }
  const config={title:"Закрыто",code:"EXAM17",questionIds:[id],roster:[]};
  expect((await b("exams",config)).status).toBe(409);
  expect((await a("exams",config)).status).toBe(201);
  expect((await b("exams/EXAM17/setup")).status).toBe(403);
});

it("downloads original bytes, keeps document context for retries, deletes only a confirmed version and ignores stale search hits",async()=>{
  const owner=await account("2001");
  const other=await account("2002");
  const original=new Uint8Array([37,80,68,70,45,49,46,54,10,0,254,13,10]);
  const form=new FormData();
  form.set("file",new File([original],"Инструкция.pdf",{type:"application/pdf"}));
  form.set("text","Глава 4. Инструктаж\n4.2.1 Синяя метка. Правило выбора до начала смены.");
  const drafts=[];
  vi.spyOn(env.AI,"run").mockImplementation(async(model,input)=>{
    if(model===EMBED_MODEL)return {data:input.text.map(()=>[.1,.2])};
    const prompt=JSON.parse(input.messages.at(-1).content);
    drafts.push(prompt);
    return {response:JSON.stringify({...question,question:drafts.length===1?"Какого цвета метка?":"Какую метку проверяют перед сменой?"})};
  });
  const insert=vi.spyOn(env.VECTORIZE,"insert").mockResolvedValue({});
  const remove=vi.spyOn(env.VECTORIZE,"deleteByIds").mockResolvedValue({});
  expect((await call("/ingest",form,auth)).status).toBe(200);
  const vectors=insert.mock.calls[0][0];
  vi.spyOn(env.VECTORIZE,"query").mockResolvedValue({matches:vectors});
  const docs=await (await call("/documents")).json();
  const file=docs.documents.find(d=>d.source==="Инструкция.pdf");
  expect(file.original).toBe(true);
  const res=await call(file.download);
  expect(res.headers.get("content-disposition")).toMatch(/^attachment/);
  expect(new Uint8Array(await res.arrayBuffer())).toEqual(original);
  const first=await (await owner("draft",{question:"Правило?",answer:"Синяя метка.",selection:"Синяя метка",sources:[file.source]})).json();
  expect(first.origin.section).toContain("Инструктаж");
  expect(first.origin.point).toBe("4.2.1");
  expect((await other("draft",{ticket:first.ticket})).status).toBe(410);
  const next=await (await owner("draft",{ticket:first.ticket})).json();
  expect(next.draft.question).not.toBe(first.draft.question);
  expect(drafts[0].text).toBe(drafts[1].text);
  expect(drafts[1].text).toContain("до начала смены");
  expect((await call("/documents/delete",file)).status).toBe(401);
  expect((await call("/documents/delete",{...file,version:"wrong"},auth)).status).toBe(409);
  expect(remove).not.toHaveBeenCalled();
  const deleted=await (await call("/documents/delete",file,auth)).json();
  expect(deleted.ok).toBe(true);
  expect(deleted.totals.chunks).toBe(docs.totals.chunks-file.total_chunks);
  expect(remove.mock.calls[0][0]).toEqual(vectors.map(v=>v.id));
  expect((await call(file.download)).status).toBe(404);
  expect((await owner("draft",{ticket:first.ticket})).status).toBe(409);
  expect((await (await call("/ask",{question:"Какого цвета метка?"})).json()).canCreate).toBe(false);
});

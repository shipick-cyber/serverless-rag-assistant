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

it("follows a clause to the entire PDF table and grounds repeat drafts in the selected row even if both models fail",async()=>{
  const owner=await account("3001");
  const source="Нормы примера.pdf";
  const rule="3.1.2   Для изготовления образцов применяют материалы из таблицы 9.7.";
  const page="===== Page 12 =====\nГлава 3. Изготовление\n"+rule+
    "  Таблица 9.7  Материалы (марка)  Толщина листа, мм   Назначение"+
    "  Первое (А)   От 1 до 4   Для первого образца"+
    "  Второе (Б)   От 3 до 5   Для второго образца";
  const original=page+"\n===== Page 13 =====\nПродолжение таблицы 9.7"+
    "  Третье (В)   От 2 до 6   Для третьего образца"+
    "  Четвёртое (Г)   От 2 до 5   Для четвёртого обра- зца"+
    "  Пятое (Д)   От 3 до 8   Только для проверки"+
    "  Примечание — Образцы маркируют.  3.1.3   Другая тема.";
  const decoy="2.1.1 Материалы для изготовления образцов применяют в другом процессе контроля изготовления.";
  await env.KV_STORAGE.put("doc:"+source,decoy+"\n"+original);
  vi.spyOn(env.VECTORIZE,"query")
    .mockResolvedValueOnce({matches:[{score:.8,metadata:{source,text:page}}]})
    .mockResolvedValue({matches:[{score:.8,metadata:{source,text:decoy}}]});
  const prompts=[];
  vi.spyOn(env.AI,"run").mockImplementation(async(model,input)=>{
    if(model===EMBED_MODEL)return {data:[[.1,.2]]};
    prompts.push(JSON.parse(input.messages.at(-1).content));
    return {response:"неполный JSON {"};
  });
  const result=await (await owner("ask",{question:"Какие материалы для изготовления образцов применяют?"})).json();
  expect(result.refs).toBeUndefined();
  expect(result.answer).toContain("5. Пятое");
  expect(result.answer).not.toContain("другом процессе");
  const plain=await (await call("/ask",{question:"какие материалы для изготовления образцов применяют"})).json();
  expect(plain.answer).toBe(result.answer);
  expect(result.answer).toContain("четвёртого образца");
  expect(result.answer).toContain("Образцы маркируют");
  expect(result.answer).not.toContain("Другая тема");
  expect(prompts).toHaveLength(0);
  const a=await (await owner("draft",{id:result.id,selection:"Пятое (Д)"})).json();
  expect(a.origin.point).toBe("3.1.2");
  expect(a.origin.section).toContain("9.7");
  expect(a.draft.correct).toBe("От 3 до 8 мм");
  const b=await (await owner("draft",{ticket:a.ticket})).json();
  expect(b.draft.question).not.toBe(a.draft.question);
  expect(prompts.at(-1).answer).toBe(result.answer);
  expect(prompts.at(-1).text).toBe(prompts[0].text);
  expect(prompts.at(-1).text).toContain("Только для проверки");
  expect(prompts.at(-1).text).toContain("3.1.2");
});

it("recovers a paraphrased selection from an older answer and retries malformed model output",async()=>{
  const owner=await account("3002");
  const source="Руководство.txt";
  await env.KV_STORAGE.put("doc:"+source,"Глава 8. Организация\n8.2.1 Контроль образца проводят перед началом смены. Результат вносят в журнал.");
  const answer="1. Перед началом смены проверяют образец.\n2. В журнал записывают результат.";
  const prompts=[];
  vi.spyOn(env.AI,"run").mockImplementation(async(model,input)=>{
    prompts.push(JSON.parse(input.messages.at(-1).content));
    return prompts.length===1?{response:"{}"}:{response:{question:"Когда проводят контроль образца?",
      correct_index:1,options:["В конце смены","Перед началом смены","Во время перерыва"]}};
  });
  const d=await (await owner("draft",{answer,selection:answer,question:"Когда проверяют образец?",sources:[source]})).json();
  expect(d.origin.point).toBe("8.2.1");
  expect(d.origin.exact).toBe(false);
  expect(d.draft.correct).toBe("Перед началом смены");
  expect(prompts).toHaveLength(2);
  expect(prompts[1].excerpt).toContain("Результат вносят в журнал");
});

it("keeps all items of an explicitly requested numbered rule without the next clause",async()=>{
  const source="Порядок.txt";
  const first="5.6.1 Проверка включает этапы:";
  await env.KV_STORAGE.put("doc:"+source,first+"\n1) Подготовка\n2) Измерение\n3) Запись результата\n5.6.2 Другая тема.");
  vi.spyOn(env.VECTORIZE,"query").mockResolvedValue({matches:[{score:.8,metadata:{source,text:first}}]});
  vi.spyOn(env.AI,"run").mockImplementation(async model=>model===EMBED_MODEL?{data:[[.1,.2]]}:{response:"Неполный ответ"});
  const data=await (await call("/ask",{question:"Перечисли этапы проверки по пункту 5.6.1",source})).json();
  expect(data.answer).toContain("3) Запись результата");
  expect(data.answer).not.toContain("Другая тема");
});

it("binds columns to each material and separates rules for different services without requesting inference",async()=>{
  const owner=await account("4141");
  const source="Нормы.pdf",other="Монтаж.pdf";
  const docs=[
    [source,"===== Page 88 =====\n16.4.4   Для уплотнения фланцевых соединений следует применять прокладки из материалов таблицы 16.2."+
      "  Таблица 16.2  Прокладочные листовые материалы для фланцевых соединений  Толщина листа, мм   Назначение"+
      "  Паронит (ПМБ)   От 1 до 4   Для газопроводов давлением до 1,6 МПа"+
      "  Резина маслобензостойкая (образец Б)   От 3 до 5   Для газопроводов давлением до 0,6 МПа"+
      "  Алюминий (образец В)   От 1 до 4   Для газопроводов всех давлений, в том числе транспортирующих сернистый газ"+
      "  Медь (образец Г)   От 1 до 4   Для газопроводов всех давлений, кроме газопроводов, транспортирующих сернистый газ"+
      "  Материал безасбестовый (образец Д)   От 1 до 5   Для газопроводов давлением до 1,6 МПа"+
      "  Примечание — Проверьте марку материала."],
    [other,"6.3 Внутренняя канализация\n6.3.6 При сборке фланцевых соединений следует применять мягкие прокладки из резины."+
      "\n6.4 Отопление\n6.4.16 Для фланцевых соединений мазутопроводов следует применять прокладки из паронита, натёртые графитом."]
  ];
  await call("/documents");
  for(const [name,text] of docs){
    await env.KV_STORAGE.put("doc:"+name,text);
    await env.DB.prepare("INSERT INTO documents VALUES(?,?,1,0)").bind(crypto.randomUUID(),name).run();
  }
  const ai=vi.spyOn(env.AI,"run").mockRejectedValue(Error("No inference expected"));
  const vectors=vi.spyOn(env.VECTORIZE,"query").mockResolvedValue({matches:[]});
  const gas=await (await owner("ask",{question:"Какие материалы можно применять для прокладок для газопроводов"})).json();
  const flange=await (await owner("ask",{question:"Какие прокладки можно использовать во фланцевых соединениях"})).json();
  for(const result of [gas,flange]){
    const lines=result.answer.split("\n");
    expect(lines.filter(x=>/^\d\. /.test(x))).toHaveLength(5);
    expect(lines.find(x=>x.startsWith("3."))).toContain("в том числе");
    expect(lines.find(x=>x.startsWith("4."))).toMatch(/Медь.+от 1 до 4 мм.+кроме газопроводов/);
    expect(lines.find(x=>x.startsWith("5."))).toMatch(/безасбестовый.+от 1 до 5 мм.+1,6 МПа/);
    expect(result.answer).not.toContain("от 1 до 4 МПа");
  }
  expect(gas.answer).not.toContain("графитом");
  expect(flange.answer).toContain("канализация");
  expect(flange.answer).toContain("соединений мазутопроводов");
  const fuel=await (await owner("ask",{question:"Какие прокладки можно использовать во фланцевых соединениях мазутопроводов?"})).json();
  expect(fuel.sources).toEqual([other]);
  expect(fuel.answer).not.toContain("канализация");
  const draft=await (await owner("draft",{id:gas.id,selection:"Резина маслобензостойкая"})).json();
  expect(draft.draft.correct).toBe("От 3 до 5 мм");
  const repeat=await (await owner("draft",{ticket:draft.ticket})).json();
  expect(repeat.draft.correct).toBe("0,6 МПа");
  expect(repeat.draft.wrong1).toContain("МПа");
  expect(ai).not.toHaveBeenCalled();
  expect(vectors).not.toHaveBeenCalled();
});

it("rejects completion tasks from either model and offers a meaning-based choice",async()=>{
  const owner=await account("4142");
  const source="Правило.txt",answer="Повторная установка элемента не допускается.";
  await env.KV_STORAGE.put("doc:"+source,"2.5.1 "+answer);
  const ai=vi.spyOn(env.AI,"run").mockResolvedValue({response:{...question,question:"Какое пропущено слово в правиле?"}});
  const res=await (await owner("draft",{question:"Можно повторить установку?",answer,sources:[source]})).json();
  expect(ai).toHaveBeenCalledTimes(2);
  expect(res.draft.question).not.toMatch(/пропущ|пропуск|…/i);
  expect(res.draft.correct).toContain("запрещается");
  expect(res.draft.wrong1).toContain("допускается");
});

it("uses the value and unit in a numbered clause before asking the model for a draft",async()=>{
  const owner=await account("4143");
  const source="Образец.txt",answer="Ширина образца должна быть не менее 25 мм.";
  await env.KV_STORAGE.put("doc:"+source,"3.2.1 "+answer);
  const ai=vi.spyOn(env.AI,"run").mockRejectedValue(Error("No inference expected"));
  const res=await (await owner("draft",{question:"Какова ширина образца?",answer,sources:[source]})).json();
  expect(res.draft.correct).toBe(answer);
  expect(res.draft.wrong1).toContain("мм");
  expect(res.draft.wrong1).not.toContain("25 мм");
  expect(ai).not.toHaveBeenCalled();
});

it("answers with the same full clauses in the site and Telegram, preserving exceptions and all pages of a long reply",async()=>{
  const uid=51516;
  await account(String(uid));
  await call("/documents");
  const source="Правила газоснабжения (пример).docx";
  for(let i=0;i<7;i++){
    await env.DB.prepare("INSERT INTO documents VALUES(?,?,1,0)").bind(crypto.randomUUID(),"Другой текст "+i+".txt").run();
  }
  await env.DB.prepare("INSERT INTO documents VALUES(?,?,1,0)").bind(crypto.randomUUID(),source).run();
  const raw=[
    "ГЛАВА 4ГАЗООПАСНЫЕ РАБОТЫ",
    "20. В организациях утверждается перечень газоопасных работ с оформлением наряда-допуска и без оформления наряда-допуска.",
    "21. К газоопасным работам относятся:","проверка;","осмотр;","обслуживание;","аварийные работы.",
    "22. Периодически повторяющиеся газоопасные работы могут выполняться без оформления наряда-допуска по инструкции с регистрацией в журнале.",
    "К таким работам относятся:",
    ...Array.from({length:64},(_,i)=>"повторяющаяся проверка по утверждённой инструкции с обязательным учётом, вариант "+i+";"),
    "Работы при инцидентах проводятся без нарядов-допусков до устранения угрозы.",
    "После устранения угрозы ремонт проводится по наряду-допуску.",
    "В случае ликвидации от начала до конца специализированным подразделением наряд-допуск не требуется.",
    "23. Наряд-допуск выдается на срок выполнения работ.",
    "Наряды-допуски выдаются не менее чем за сутки до выполнения работ.",
    "24. Наряды-допуски должны регистрироваться в журнале."
  ].join("\n\n");
  await env.KV_STORAGE.put("doc:"+source,raw);
  const ai=vi.spyOn(env.AI,"run").mockRejectedValue(Error("unneeded"));
  const text="надо выписывать наряд-допуск на газоопасные работы";
  const fast=await (await call("/ask",{question:text})).json();
  const full=await (await call("/ask",{question:text,reasoning:true,conversationId:fast.conversationId})).json();
  for(const d of [fast,full]){
    expect(d.mode).toBe("document");
    expect(d.fallback).toBeUndefined();
    for(const term of ["п. 20","п. 22","вариант 63","до устранения угрозы","После устранения угрозы","специализированным подразделением","за сутки"])expect(d.answer).toContain(term);
  }
  expect(full.answer.length).toBeGreaterThan(fast.answer.length);
  expect(full.evidence.join(" ")).toContain("п. 24");
  const sent=[];
  vi.spyOn(globalThis,"fetch").mockImplementation(async(_url,params)=>{
    sent.push(JSON.parse(params.body));
    return Response.json({ok:true,result:{message_id:sent.length}});
  });
  const ctx=createExecutionContext();
  const req=new Request("https://worker.test/telegram-webhook",{method:"POST",
    body:JSON.stringify({message:{chat:{type:"private",id:uid},from:{id:uid},text}})});
  await worker.fetch(req,{...env,DB:env.DB,KV_STORAGE:env.KV_STORAGE,AI:env.AI,TELEGRAM_BOT_TOKEN:"local-test-only",TELEGRAM_WEBHOOK_SECRET:""},ctx);
  await waitOnExecutionContext(ctx);
  expect(sent.length).toBeGreaterThan(1);
  expect(sent.every(p=>p.text.length<=3900)).toBe(true);
  expect(sent.map(p=>p.text).join("")).toBe(full.answer);
  expect(sent.at(-1).reply_markup.inline_keyboard[0][0].text).toBe("Создать вопрос");
  expect(ai).not.toHaveBeenCalled();
});

it("keeps a document filter and retries a short no-data response with evidence",async()=>{
  const name="Сроки для проверки.docx";
  await env.KV_STORAGE.put("doc:"+name,"ГЛАВА 2\n8. Наряд-допуск хранится один год после закрытия.");
  vi.spyOn(env.VECTORIZE,"query").mockResolvedValue({matches:[{score:.8,metadata:{source:name,text:"Наряд-допуск хранится один год после закрытия."}}]});
  vi.spyOn(env.AI,"run").mockImplementation(async(model,input)=>{
    if(model===EMBED_MODEL)return {data:[[.1,.2]]};
    if(model.includes("gpt-oss"))return {response:"Документ: Сроки. В выбранных документах не найдено информации по этому запросу."};
    return {response:"Срок хранения составляет один год после закрытия."};
  });
  const data=await (await call("/ask",{question:"Сколько хранится наряд-допуск на газоопасные работы?",reasoning:true,source:name},{"cf-connecting-ip":"192.0.2.90"})).json();
  expect(data.answer).toContain("один год");
  expect(data.fallback).toBe(true);
  expect(data.sources).toEqual([name]);
});

it("answers linked permit questions without merging issues of scope, duration and retention",async()=>{
  const source="Проверка связанных пунктов.docx";
  await env.KV_STORAGE.put("doc:"+source,[
    "ГЛАВА 8 ГАЗООПАСНЫЕ РАБОТЫ",
    "73. Назначаются лица, имеющие право выдачи нарядов-допусков.",
    "74. Наряд-допуск оформляется по форме из приложения.",
    "Наряды-допуски хранятся год.",
    "75. Наряд-допуск оформляется в двух экземплярах.",
    "Для сторонней организации наряд-допуск оформляется в трех экземплярах.",
    "76. Наряд-допуск выдается на срок, необходимый для выполнения работ.",
    "Правила продления указаны далее."
  ].join("\n\n"));
  const ai=vi.spyOn(env.AI,"run").mockRejectedValue(Error("No inference expected"));
  const query=async question=>(await call("/ask",{source,question,reasoning:true},{"cf-connecting-ip":"192.0.2.91"})).json();
  const copies=await query("Сколько экземпляров наряда-допуска оформляют для газоопасных работ при участии сторонней организации?");
  expect(copies.answer).toContain("в трех экземплярах");
  expect(copies.answer).not.toContain("хранятся");
  const conditions=await query("Каков порядок выдачи, продления и хранения нарядов-допусков на газоопасные работы?");
  expect(conditions.mode).toBe("document");
  for(const term of ["п. 73","п. 74","п. 76","хранятся год","Правила продления"])expect(conditions.answer).toContain(term);
  expect(ai).not.toHaveBeenCalled();
});

it("counts every saved question across authors including private exam questions",async()=>{
  const a=await account("8401"),b=await account("8402");
  const stats=async user=>(await user("stats")).json();
  const before=await stats(a);
  const {id}=await (await a("create",question)).json();
  expect(await stats(a)).toMatchObject({created:1,all_questions:before.all_questions+1});
  await b("create",question);
  await a("create",{...question,tags:["АДС"]});
  expect(await stats(a)).toMatchObject({created:2,all_questions:before.all_questions+3});
  expect(await stats(b)).toMatchObject({created:1,all_questions:before.all_questions+3});
  await a("delete_question",{id});
  expect(await stats(a)).toMatchObject({created:1,all_questions:before.all_questions+2});
});

it("records screen departures only during active attempts, updates host and CSV without changing scores",async()=>{
  const host=await account("6501"),student=await account("6502"),other=await account("6503");
  const {id}=await (await host("create",question)).json();
  const code="FOCUS6",url="exams/"+code;
  const {version}=await (await host("exams",{title:"Контроль",code,questionIds:[id],roster:[{name:"Фамилия 6502",work:"Цех"}]})).json();
  expect((await (await student(url+"/join",{})).json()).joined).toBe(true);
  const event={event:"a".repeat(32),position:0,revision:0};
  expect((await student(url+"/away",event)).status).toBe(409);
  expect((await host(url+"/start",{version})).status).toBe(200);
  const {current}=await (await student(url)).json();
  const before=await (await host(url)).json();
  expect((await other(url+"/away",event)).status).toBe(403);
  expect((await student(url+"/away",{...event,position:1})).status).toBe(409);
  for(let i=0;i<2;i++)expect((await student(url+"/away",event)).status).toBe(200);
  const change=await (await host(url+"?watch="+before.watch)).json();
  const p=change.stats.groups[0].people[0];
  expect(p.departures).toEqual([{time:expect.any(Number),position:1,number:1}]);
  expect(p.score).toBe(0);
  expect((await (await host(url+"?watch="+change.watch)).json()).unchanged).toBe(true);
  const again=await (await student(url)).json();
  expect(again.current).toEqual(current);
  expect(again.stats).toBeUndefined();
  expect((await student(url+"/away",{...event,event:"b".repeat(32)})).status).toBe(200);
  const answer=await (await student(url+"/answer",{position:current.position,revision:current.revision,choice:current.options.indexOf(question.correct)})).json();
  expect(answer.result.score).toBe(1);
  expect((await student(url+"/away",event)).status).toBe(409);
  await host(url+"/close",{});
  expect((await (await host(url)).json()).stats.groups[0].people[0].departures).toHaveLength(2);
  const csv=await (await host(url+"/csv")).text();
  expect(csv).toContain("Уходы с экрана");
  expect(csv).toContain(';"2";"');
});

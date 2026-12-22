import {test} from "node:test";
import assert from "node:assert/strict";
import {Script} from "node:vm";
import worker from "../src/index.js";

async function page(path) {
  const res=await worker.fetch(new Request("https://worker.test"+path),{});
  assert.equal(res.status,200);
  const html=await res.text();
  const ids=Array.from(html.matchAll(/\sid="([^"]+)"/g),m=>m[1]);
  assert.equal(new Set(ids).size,ids.length,path+" has duplicated element IDs");
  for(const [,script] of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)) {
    new Script(script,{filename:path});
  }
  return html;
}

test("dashboard links once to each section",async()=>{
  const hub=await page("/testing");
  const home=hub.match(/<section id="home"[^>]*>(.*?)<\/section>/s)[1];
  assert.deepEqual([...home.matchAll(/href="([^"]+)"/g)].map(m=>m[1]),["/quiz","/exam","/history"]);
  assert.doesNotMatch(home,/Создать экзамен|Мои вопросы/);
});

test("practice has no exam entry form and the exam list remains in statistics",async()=>{
  const practice=await page("/quiz");
  assert.doesNotMatch(practice,/quick-join|quick-code|Код теста|#join=|id="join"/);
  assert.match(practice,/id="check"/);
  assert.match(practice,/data-tab="settings"><svg[^>]*><path d="M[^"]+"/);
  assert.ok(practice.includes('["Всего вопросов",s.all_questions]'));
  const exam=await page("/exam");
  assert.match(exam,/id="join".*Открыть экзамен/s);
  assert.doesNotMatch(exam,/Открыть тест|Мои тесты|mine-runs|id="refresh"/);
  assert.match(exam,/id="stat-list"/);
  assert.match(exam,/id="saved-runs"/);
  assert.equal(exam,await page("/editor"));
});

test("both constructors use single choice, preview and save-next",async()=>{
  for(const path of ["/quiz?tab=create","/exam?tab=create"]){
    const html=await page(path);
    assert.equal(html.match(/type="radio" name="correct"/g)?.length,3);
    for(const id of ["editor","save-next","draft-preview","ctags"])assert.ok(html.includes('id="'+id+'"'));
  }
  assert.match(await page("/prepare"),/quiz\.transfer/);
  await page("/history");
});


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


test("exam counts overlapping Telegram and browser visibility events once, retries offline",async()=>{
  const html=await page("/exam");
  const source=html.slice(html.indexOf("let monitored="),html.indexOf("function drawDepartures"));
  const events={},requests=[],swipes=[],masks=[];
  const listen=(key,fn)=>{events[key]=fn;};
  let offline=false;
  const context={
    document:{hidden:false,addEventListener:listen},window:{addEventListener:listen},
    tg:{onEvent:listen,isVersionAtLeast:()=>true,disableVerticalSwipes:()=>swipes.push(false),
      enableVerticalSwipes:()=>swipes.push(true)},
    $:()=>({classList:{toggle:(_,v)=>masks.push(v)}}),crypto:globalThis.crypto,
    me:{tg:"1"},room:{code:"A",current:{position:0,revision:0}},
    sessionStorage:{getItem:()=>null,setItem(){},removeItem(){}},
    syncRoom(){},roomPath:op=>"exams/A/"+op,
    api:async(path,event,blob,keepalive)=>{
      requests.push({path,event,keepalive});
      if(offline)throw Error("offline");
    }
  };
  new Script(source).runInNewContext(context);
  const tick=()=>new Promise(resolve=>setImmediate(resolve));
  events.deactivated();events.activated();
  assert.equal(requests.length,0);
  context.monitorMode(true);context.privacy();
  events.deactivated();context.document.hidden=true;events.visibilitychange();events.pagehide();
  await tick();
  assert.equal(masks.at(-1),true);
  assert.equal(requests.length,1);
  assert.equal(requests[0].keepalive,true);
  events.activated();events.pageshow();
  assert.equal(masks.at(-1),true);
  context.document.hidden=false;events.visibilitychange();
  assert.equal(masks.at(-1),false);
  offline=true;events.deactivated();await tick();
  offline=false;events.activated();await tick();
  assert.equal(requests.length,3);
  assert.notEqual(requests[0].event.event,requests[1].event.event);
  assert.equal(requests[1].event.event,requests[2].event.event);
  context.monitorMode(false);events.pagehide();
  assert.equal(requests.length,3);
  assert.deepEqual(swipes,[false,true]);
});

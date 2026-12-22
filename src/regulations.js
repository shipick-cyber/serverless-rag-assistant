// Нумерованные пункты после извлечения DOCX через Mammoth. Внутренние
// абзацы пунктов (включая исключения после перечня) остаются вместе.
import { sanitize } from "./guard.js";

const compact=s=>s.replace(/\s+/g," ").trim();
const permit=/наряд[а-яё]*[\s‐‑–—-]+допуск/iu;
const hazardous=/газоопасн/iu;
const clauseId=/^(\d+(?:\.\d+){0,5})[.)]?\s+(?=[А-ЯЁ])/u;
const chapter=/^глава\s+(\d+)\s*(.*)$/iu;

export function readClauses(text) {
  const chapters=[];
  let group,clause;
  for(const raw of text.split(/\r?\n/)){
    const line=compact(raw);
    if(!line)continue;
    const heading=line.match(chapter);
    if(heading){
      group={heading:compact("Глава "+heading[1]+" "+heading[2]),clauses:[]};
      chapters.push(group);
      clause=null;
      continue;
    }
    if(/^приложение\s+\d/iu.test(line)){group=null;clause=null;continue;}
    const match=line.match(clauseId);
    if(match){
      if(!group){group={heading:"",clauses:[]};chapters.push(group);}
      clause={id:match[1],lines:[line.slice(match[0].length)]};
      group.clauses.push(clause);
    }else if(clause)clause.lines.push(line);
    else if(group && !group.clauses.length && line.length<160)group.heading+=" "+line;
  }
  for(const g of chapters)for(const c of g.clauses)c.text=c.lines.join("\n");
  return chapters;
}

// Вопрос об обязательности отличается от вопросов о хранении, форме,
// числе экземпляров или конкретной операции с оборудованием.
export function isPermitOverview(query){
  const q=compact(query);
  return permit.test(q) && hazardous.test(q) &&
    /надо|нуж|следу|обязат|требу|когда|случа|выпис|оформ|выда|можно|без |необходим|исключен/iu.test(q) &&
    !/сколько|экземпляр|хран|выда[её]т\s+кто|кто |кто$|подпис|срок|продл|за сколько|образец|бланк|заполн|номер|какую форму|какой форм|пункт[аеу]?\s*\d|[а-яё]трубопровод|сварк|колодц|резервуар|допуск[а-яё]*\s+№/iu.test(q);
}

const bulletList=lines=>lines.map(l=>"• "+l).join("\n");
function extractPermit(group,source,version,detailed){
  const clauses=group.clauses;
  const policy=clauses.find(c=>hazardous.test(c.text) && /перечень/iu.test(c.text) &&
    /с оформлением/iu.test(c.text) && /без оформления/iu.test(c.text) && permit.test(c.text));
  const exceptions=clauses.find(c=>/периодически повторяющ/iu.test(c.text) &&
    /без оформления/iu.test(c.text) && /после устранения угрозы/iu.test(c.text) && permit.test(c.text));
  if(!policy || !exceptions)return;
  const lines=exceptions.lines;
  const start=lines.findIndex(l=>/относятся\s*:/iu.test(l));
  const end=lines.findIndex(l=>/до устранения угрозы/iu.test(l));
  if(start<1 || end<=start+1 || !lines.slice(end).some(l=>/специализированным подразделением/iu.test(l)))return;
  const types=clauses.find(c=>/к газоопасным работам относятся/iu.test(c.lines[0]));
  const plan=clauses.find(c=>/специальный план/iu.test(c.text) && /отдельный наряд/iu.test(c.text));
  const deadline=clauses.find(c=>/до выполнения работ/iu.test(c.text) && permit.test(c.text) && /на срок/iu.test(c.text));
  const journal=clauses.find(c=>/должны регистрироваться/iu.test(c.text) && permit.test(c.text));
  const form=clauses.find(c=>/оформляется по форме/iu.test(c.lines[0]) && permit.test(c.lines[0]));
  const used=new Set();
  const cite=c=>{used.add(c);return "п. "+c.id;};
  const intro=`Наряд-допуск нужен не для всех газоопасных работ. Для конкретной работы сверьтесь с утверждённым в организации перечнем работ с оформлением наряда-допуска и без него (${cite(policy)}).`;
  const out=[intro,source+" · "+group.heading];
  if(types && types.lines.length>1){
    const examples=types.lines.slice(1,4).map(l=>l.replace(/[.;]$/,"")).join("; ");
    out.push(`К газоопасным работам относятся, например (${cite(types)}), ${examples}. Само включение в этот список ещё не определяет, нужен ли наряд.`);
  }
  out.push("Периодически повторяющиеся работы ("+cite(exceptions)+")\n"+lines.slice(0,start).join("\n"));
  out.push("При аварии, инциденте или утечке ("+cite(exceptions)+")\n"+bulletList(lines.slice(end)));
  if(plan)out.push("Специальный план ("+cite(plan)+")\n"+[plan.lines[0],plan.lines.at(-1)].join("\n"));
  if(deadline)out.push("Срок выдачи ("+cite(deadline)+")\n"+deadline.lines.filter(l=>/до выполнения работ|выдается на срок/iu.test(l)).join("\n"));
  out.push("Перечень повторяющихся работ ("+cite(exceptions)+")\n"+lines[start]+"\n"+bulletList(lines.slice(start+1,end)));
  if(detailed){
    if(form)out.push("Форма ("+cite(form)+")\n"+form.lines[0]);
    if(journal)out.push("Регистрация ("+cite(journal)+")\n"+journal.lines.slice(0,2).join("\n"));
    if(types && types.lines.length>4)out.push("Полный перечень газоопасных работ ("+cite(types)+")\n"+bulletList(types.lines.slice(1)));
  }
  const clean=sanitize(out.join("\n\n"));
  if(Object.values(clean.removed).some(Boolean) || clean.text.length>15000)return;
  return {answer:clean.text,ordered:[...used].map(c=>({metadata:{source,version,point:c.id,text:c.text}}))};
}

// Узкие вопросы требуют всех абзацев соответствующего пункта.
// Находим их по содержанию в той же главе, без привязки к нумерации редакции.
export function permitQuestion(q){
  return permit.test(q) && hazardous.test(q);
}
function permitDetails(group,source,version,query,detailed){
  if(!hazardous.test(group.heading) && !group.clauses.some(c=>hazardous.test(c.text)&&permit.test(c.text)))return;
  const topics=[];
  const request=(heading,re,also)=>topics.push({heading,re,also});
  const issuing=/выдач|выда[её]т|выдать|выдав|выпис|оформ/iu.test(query);
  const validity=/срок|продл|продолжител|сутк|за сколько|заранее/iu.test(query);
  const storage=/хран|архив/iu.test(query);
  const copies=/экземпляр|копи[яийю]|сторонн/iu.test(query);
  if(copies)request("Количество экземпляров",/в двух экземплярах/iu);
  if(/кто|име[ею]т право|уполномочен|порядок выдач/iu.test(query) && issuing)
    request("Право выдачи",/имеющ[а-яё]* право выдачи/iu,/к выдаче наряд/iu);
  if((validity && (!storage || /продл|выда|действи|сутк/iu.test(query))) || /порядок выдач/iu.test(query))
    request("Срок и продление",/выдается на срок, необходимый/iu,/командированным работникам/iu);
  if(storage || /форм[аыуеой]{1,2} наряд|какой форм|заполн|исправлен|карандаш/iu.test(query))
    request("Оформление и хранение",/оформляется по форме/iu);
  if(/регистр|журнал/iu.test(query))request("Регистрация",/должны регистрироваться/iu);
  if(/прекращ|изыма|изъят/iu.test(query))request("Прекращение работ",/прекращаются, наряд/iu);
  if(!topics.length)return;
  const parts=[],ordered=[];
  for(const {heading,re,also} of topics){
    const c=group.clauses.find(c=>permit.test(c.text)&&re.test(c.text));
    if(!c)return;
    const related=also && (detailed || /командиров/iu.test(query)) && group.clauses.find(c=>permit.test(c.text)&&also.test(c.text));
    for(const entry of [c,related].filter(Boolean)){
      if(entry.text.length>4000)return;
      parts.push(heading+" (п. "+entry.id+")\n"+entry.text);
      ordered.push({metadata:{source,version,point:entry.id,text:entry.text}});
    }
  }
  const clean=sanitize([source+" · "+group.heading,...parts].join("\n\n"));
  if(!Object.values(clean.removed).some(Boolean) && clean.text.length<=11000)return {answer:clean.text,ordered};
}

export async function permitOverview(question,detailed,names,load){
  if(!permitQuestion(question))return;
  for(const source of names){
    const index=await load(source);
    if(!index)continue;
    for(const group of index.chapters){
      const answer=permitDetails(group,source,index.version,question,detailed)
        || (isPermitOverview(question) && extractPermit(group,source,index.version,detailed));
      if(answer)return answer;
    }
  }
}


// Search whole clauses in the original chapter, including paragraphs which
// lost against a short fragment in the embedding reranker.
export function chapterMatches(indexes,query,stems){
  const wanted=query.match(/(?:пункт[аеу]?|п\.)\s*(\d+(?:\.\d+)*)/iu)?.[1];
  const words=[...new Set(stems.filter(w=>!/^(?:надо|выпис|оформ|требу|необход|нуж|когда|можн|долж|перед|посл|выда)/iu.test(w)))].slice(0,20);
  if(!wanted && words.length<2)return [];
  const found=[];
  for(const index of indexes.filter(Boolean)){
    for(const group of index.chapters){
      const matches=[];
      for(const c of group.clauses){
        if(wanted && wanted!==c.id)continue;
        const text=c.text.toLowerCase().replace(/ё/g,"е");
        const n=words.filter(w=>text.includes(w)).length;
        if(!wanted && (n<2 || n/words.length<.6))continue;
        const target=/срок|хран|выда|экземпляр|оформ|инструкт|запрещ|регистр|числен|расстоян|давлен|температур/giu;
        const actions=[...new Set(query.toLowerCase().match(target)||[])];
        const score=n*3+actions.filter(w=>text.includes(w)).length*2+
          Number(/не требуется|за исключением|без оформления|не допускается/iu.test(text));
        matches.push({c,score});
      }
      if(!matches.length)continue;
      for(const {c,score} of matches){
        const body=[group.heading,`${c.id}. ${c.text}`].filter(Boolean).join("\n");
        found.push({score,metadata:{source:index.source,point:c.id,version:index.version,text:body}});
      }
    }
  }
  return found.sort((a,b)=>b.score-a.score).slice(0,5).map(({metadata})=>({metadata}));
}


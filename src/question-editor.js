// Общий редактор для личного банка и локальных правок в экзамене.
export const EDITOR_HTML = `
<dialog id="editor" aria-labelledby="edit-title">
  <div class="between drawer-head">
    <div><div class="kicker">Одиночный выбор</div><h2 id="edit-title">Новый вопрос</h2></div>
    <button class="alt" id="cancel-edit" aria-label="Закрыть редактор">×</button>
  </div>
  <div class="drawer-body">
    <div class="sub" id="edit-scope"></div>
    <label for="cq">Текст вопроса</label>
    <textarea id="cq" maxlength="1500" rows="3" placeholder="Введите вопрос" autofocus></textarea>
    <fieldset><legend>Варианты ответа</legend>
      <div class="sub">Отметьте один правильный ответ.</div>
      ${[1,2,3].map(n=>`<div class="answer-row">
        <input type="radio" name="correct" id="right-${n}" aria-label="Правильный ответ — вариант ${n}">
        <textarea id="variant-${n}" rows="1" maxlength="600" aria-label="Вариант ${n}" placeholder="Вариант ${n}"></textarea>
      </div>`).join("")}
    </fieldset>
    <div id="themes"><h3>Темы</h3><div class="chips" id="ctags"></div>
      <p class="sub" id="visibility"></p>
    </div>
    <details id="draft-preview"><summary>Предпросмотр</summary><div id="example"></div></details>
    <button id="delete" class="bad" hidden>Удалить из банка</button>
  </div>
  <div class="drawer-end">
    <p id="edit-error" role="alert" hidden></p>
    <div class="actions"><button id="save">Сохранить вопрос</button>
    <button class="soft" id="save-next">Сохранить и добавить ещё</button></div>
  </div>
</dialog>`;

export const EDITOR_SCRIPT = String.raw`
function chips(id,selected=[]) {
  $(id).replaceChildren();
  for (const tag of me.tags) {
    if(id==="stags"&&tag==="экзамен")continue;
    const label=node("label"), box=node("input");
    box.type="checkbox"; box.value=tag;box.checked=selected.includes(tag);
    label.append(box,tag);$(id).append(label);
  }
}
function tags(id){return Array.from($(id).querySelectorAll(":checked"),i=>i.value);}
const editor=$("editor"),variants=[1,2,3];
let draft=null,dirty=false,draftBusy=false;
function refreshPreview(){
  const personal=tags("ctags").includes("экзамен");
  set("visibility",personal?"Вопрос виден только вам при создании экзаменов.":"Вопрос попадёт в общие тренировки. Выберите тег «экзамен», чтобы оставить его личным.");
  if(!$("draft-preview").open)return;
  $("example").replaceChildren(node("strong",val("cq")||"Текст вопроса"));
  for(const n of variants){
    const option=node("button",val("variant-"+n)||"Вариант "+n,"opt");
    option.onclick=()=>{
      for(const b of $("example").querySelectorAll("button"))b.className="opt";
      option.classList.add($("right-"+n).checked?"pass":"fail");
    };
    $("example").append(option);
  }
}
$("draft-preview").ontoggle=refreshPreview;
editor.oninput=()=>{dirty=true;show("edit-error",false);refreshPreview();};
function openDraft(q={},mode="bank",again=false){
  draft={id:q.id,mode};
  const local=mode==="patch",privateNew=mode==="private";
  set("edit-title",again?"Следующий вопрос":q.id?"Изменить вопрос":"Новый вопрос");
  set("edit-scope",local?"Правки действуют только в этом экзамене.":privateNew?"Вопрос сохранится в личном банке и добавится в черновик экзамена.":"");
  set("save",local?"Применить":q.id?"Сохранить изменения":privateNew?"Сохранить и добавить в экзамен":"Сохранить вопрос");
  show("delete",mode==="bank"&&!!q.id);show("save-next",!q.id);
  show("themes",!local);show("edit-error",false);
  $("draft-preview").open=false;
  $("cq").value=q.question||"";
  const values=[q.correct,q.wrong1,q.wrong2];
  for(const n of variants){
    $("variant-"+n).value=values[n-1]||"";
    $("right-"+n).checked=n===1&&!!q.correct;
  }
  chips("ctags",privateNew?[...(q.tags||[]),"экзамен"]:q.tags);
  if(privateNew)$("ctags").querySelector('input[value="экзамен"]').disabled=true;
  dirty=!!q.question&&!q.id;
  refreshPreview();
  if(!editor.open)editor.showModal();
  editor.scrollTop=0;$("cq").focus({preventScroll:true});
}
function finishDraft(){
  editor.close();draft=null;dirty=false;
}
async function cancelDraft(){
  if(!draftBusy&&(!dirty||await confirmExam("Закрыть без сохранения изменений?")))finishDraft();
}
editor.oncancel=e=>{e.preventDefault();cancelDraft().catch(report);};
click("cancel-edit",cancelDraft);
function readDraft(){
  const question=val("cq"),values=variants.map(n=>val("variant-"+n));
  if(question.length<5)throw Error("Введите вопрос длиной от 5 символов.");
  if(values.includes(""))throw Error("Заполните все три варианта ответа.");
  if(new Set(values.map(t=>t.toLowerCase().replace(/\s+/g," ").replace(/[.!]+$/,""))).size<3)
    throw Error("Варианты ответа должны отличаться.");
  const key=variants.findIndex(n=>$("right-"+n).checked);
  if(key<0)throw Error("Отметьте правильный ответ.");
  const [correct]=values.splice(key,1),topics=tags("ctags");
  if(draft.mode!=="patch"&&!topics.length)throw Error("Выберите хотя бы одну тему.");
  return {id:draft.id,question,correct,wrong1:values[0],wrong2:values[1],tags:topics};
}
async function commitDraft(next,remove=false){
  if(!draft||draftBusy)return;
  draftBusy=true;show("edit-error",false);
  try{
    if(remove&&(!draft.id||draft.mode!=="bank"||!await confirmExam("Удалить вопрос из банка?")))return;
    const q=remove?{id:draft.id}:readDraft();
    editor.inert=true;
    const mode=draft.mode;
    const more=await saveDraft(q,mode,remove);
    editor.inert=false;
    if(next&&more&&!q.id)openDraft({tags:q.tags},mode,true);
    else finishDraft();
  }catch(e){
    if(e.status===401){finishDraft();report(e);}
    else{set("edit-error",e.message);show("edit-error");}
  }finally{draftBusy=false;editor.inert=false;}
}
click("save",()=>commitDraft(false));
click("save-next",()=>commitDraft(true));
click("delete",()=>commitDraft(false,true));
function questionCard(q,index,controls){
  const card=node("article",undefined,"ticket"),top=node("div",undefined,"between");
  top.append(node("span","Вопрос "+(index+1),"kicker"),controls);
  const detail=node("details"),title=node("summary",q.question);
  detail.append(title,node("div","✓ "+q.correct,"truth"),node("div",q.wrong1,"other-answer"),node("div",q.wrong2,"other-answer"));
  card.append(top,detail,node("div",q.tags.join(" · "),"sub"));
  return card;
}
`;


const paths={
  logo:"M4 5h16v14H4z M8 12l3 3 6-7",
  test:"M9 5H5v15h14V5h-4 M9 3h6v4H9z M8 13l3 3 5-6",
  exam:"M2 9l10-5 10 5-10 5z M6 11v6q6 5 12 0v-6 M22 9v8",
  create:"M4 4h16v16H4z M12 8v8 M8 12h8",
  settings:"M21.5 6.5 17 11l-4-4 4.5-4.5a6 6 0 0 0-7.8 7.8l-7 7a2.83 2.83 0 0 0 4 4l7-7a6 6 0 0 0 7.8-7.8Z",
  stats:"M4 20V4 M4 20h17 M9 16v-5 M14 16V5 M19 16V9",
  personal:"M4 4h16v13H9l-5 4z M8 9h8 M8 12h5",
  all:"M3 4h14v11H8l-5 4z M21 8v13l-4-3h-5"
};
export function studyIcon(key){
  return `<svg aria-hidden="true" width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[key]}"/></svg>`;
}
export const STUDY_STYLE=String.raw`
:root{--rail:#203451;--safe-top:calc(var(--tg-safe-area-inset-top,0px) + var(--tg-content-safe-area-inset-top,0px));--safe-end:max(env(safe-area-inset-bottom),var(--tg-content-safe-area-inset-bottom,0px))}
body{font-family:"Segoe UI",system-ui,sans-serif}
header{margin:0 0 16px;padding:8px 0 14px;border-bottom:1px solid var(--line);gap:14px}
h1,#tabs button,.hub-grid a{display:flex;align-items:center;gap:10px}
h1 svg,.hub-grid svg{color:var(--accent);flex-shrink:0}
#profile{margin-left:auto}
.card,.hub-grid a{border-radius:10px;box-shadow:0 2px 3px #18325b05}
button,input,textarea,select{border-radius:7px}
button:not(:disabled):hover{filter:brightness(.96)}
button:disabled{opacity:.55}
#begin{background:#087753}
#tabs{padding:4px;background:var(--rail);border-radius:9px;margin-bottom:16px}
#tabs button{color:#e1ebfa;box-shadow:none;background:none;justify-content:center;line-height:1.3}
#tabs .on{background:#2165ca;color:white}
#tabs button:hover:not(.on){background:#ffffff12}
#tabs svg{flex-shrink:0}
#exam,#settings,#test,#stats,#records{max-width:820px;margin:auto}
#exam{max-width:520px;margin:6vh auto}
#exam h2{margin-bottom:20px}
#profile,#hub-back{font-size:14px}
#hub-back{font-weight:600;white-space:nowrap}
.hub{max-width:960px;margin:5vh auto}
.hub-grid{margin-top:24px}
.hub-grid a{flex-direction:column;align-items:flex-start;background:var(--card);gap:6px;position:relative}
.hub-grid a:after{content:"→";position:absolute;right:22px;top:24px;color:var(--accent);font-size:22px}
.hub-grid svg{width:42px;height:42px;padding:9px;border-radius:10px;background:var(--tint);margin-bottom:10px}
.hub-grid a:nth-child(2) svg{color:var(--green);background:var(--pass)}
.hub-grid b{color:var(--ink);margin:0}
.list-head{flex-wrap:wrap;margin-bottom:14px}
#joined-count{float:right}
#exam-actions{position:sticky;bottom:0;padding:10px 0 calc(10px + var(--safe-end));background:var(--bg);z-index:2;border-top:1px solid var(--line)}
#setup-note{margin-top:6px}
#questions-panel .actions{margin:0}
#sequence:empty{display:none}
.ticket{padding:14px 0}
.ticket+.ticket{border-top:1px solid var(--line)}
.ticket .between{margin-bottom:7px;flex-wrap:wrap}
.ticket .kicker{margin:0}
.ticket .actions button{min-height:36px;padding:6px 11px;font-size:14px}
.ticket summary{font-weight:600;color:var(--ink);white-space:pre-wrap}
.ticket summary:hover{color:var(--accent)}
.ticket .sub:not(:empty){margin-top:9px}
.truth{color:var(--green);font-weight:600}
.other-answer,.truth{padding:5px 0;white-space:pre-wrap}
.drag-handle{cursor:grab;font-size:22px;vertical-align:middle;padding:4px 10px 4px 2px;color:var(--mut)}
.drop-here{box-shadow:0 -3px var(--accent)}
@media(pointer:coarse){.drag-handle{display:none}}
body:has(#editor[open]){overflow:hidden}
#editor{--pad:clamp(15px,3vw,26px);padding:0;border:0;margin:0 0 0 auto;max-height:none;max-width:none;height:100%;height:100dvh;width:min(100%,640px);background:var(--card);color:var(--ink);font-size:16px;overscroll-behavior:contain}
#editor::backdrop{background:#0b1c3380}
.drawer-head,.drawer-end{position:sticky;z-index:1;background:var(--card);padding:14px var(--pad)}
.drawer-head{top:0;padding-top:calc(14px + var(--safe-top));border-bottom:1px solid var(--line)}
.drawer-end{bottom:0;padding-bottom:calc(14px + var(--safe-end));border-top:1px solid var(--line)}
.drawer-body{padding:12px var(--pad) 24px}
#editor h2{font-size:21px}
#editor label,#editor legend,#themes h3{font-size:15px;font-weight:650}
#editor .chips label{font-size:14px;font-weight:500}
#editor .sub{font-size:14px}
#editor fieldset{margin:20px 0;border:none;padding:0;min-width:0}
#editor legend{padding:0}
#editor .answer-row{display:flex;align-items:center;gap:12px;margin:9px 0 0}
#editor input[type=radio]{width:21px;height:21px;accent-color:var(--green);flex:none;margin:0;padding:0;cursor:pointer}
#editor textarea{margin:0;min-height:48px;field-sizing:content;max-height:28vh;font-size:16px}
#editor #cq{min-height:90px}
#editor .answer-row:has(:checked) textarea{border-color:var(--green);background:var(--pass)}
#editor button{font-size:15px;padding:11px 15px}
#editor #cancel-edit{font-size:23px;min-width:43px;padding:4px}
#draft-preview{margin:20px 0 0;padding:14px 0;border-top:1px solid var(--line)}
#edit-error{margin-bottom:10px;color:var(--red);font-size:14px}
@media(min-width:720px){
  body{font-size:clamp(16px,1.12vw,19px)}
  h1{font-size:21px}h3{font-size:1.13em}h2,#question{font-size:1.4em}
  main{width:min(94vw,1100px)}
  .card{padding:clamp(18px,2vw,26px)}
  button,nav button,#files summary,input:not([type=checkbox]),textarea,select,.entry,.opt,label{font-size:clamp(15px,1.04vw,18px)}
  button{padding:11px 16px}
  #config{display:grid;grid-template-columns:1.45fr 1fr;gap:0 18px}
  #config .between{grid-column:1/-1}
  #code-note{grid-column:2}
  #config .row{margin:0}
  #config .row button{padding-inline:7px;font-size:14px}
  #exam-actions .actions{justify-content:center}
  #exam-actions .actions>*{flex:0 1 auto}
}
@media screen and (min-width:960px){
  main:has(#tabs:not([hidden]):not(:empty)){padding-left:232px;width:min(96vw,1280px)}
  #tabs:not(:empty){position:fixed;inset:0 auto 0 0;padding:calc(28px + var(--safe-top)) 12px 20px;align-items:stretch;flex-direction:column;gap:6px;width:216px;border-radius:0;margin:0;overflow:auto}
  #tabs:not(:empty)::before{content:"Тестирование";font-size:19px;color:white;font-weight:650;margin:0 12px 22px}
  #tabs button{flex:none;padding:14px;justify-content:flex-start;gap:12px}
  #alert{top:var(--safe-top)}
}
@media(max-width:719px){
  #tabs button{gap:4px;flex-direction:column;padding:7px 3px;white-space:normal;font-size:clamp(11px,3.2vw,14px)}
  #tabs svg{width:18px;height:18px}
  header{gap:7px;margin-bottom:9px}
  #profile,#hub-back{font-size:12px}#profile{max-width:29%}
  h1{font-size:16px;gap:5px}h1 svg{display:none}
  #alert{top:calc(74px + var(--safe-top))}
  #editor{width:100%}#editor button{font-size:14px;padding-inline:9px}
  .hub{margin-top:20px}.hub-grid{grid-template-columns:1fr}
  .hub-grid a{display:grid;grid-template-columns:auto 1fr;gap:3px 14px;padding:17px 30px 17px 15px}
  .hub-grid a:after{right:12px;top:17px}
  .hub-grid svg{grid-row:span 2;margin-bottom:0}
  .hub-grid b{font-size:17px}.hub-grid span{font-size:14px}
  #questions-panel .actions button,#exam-actions button{font-size:13px;padding:10px 8px}
}
@media(max-width:370px){
  #tabs{gap:1px;padding:2px}#tabs button{padding-inline:1px}
  #editor .drawer-end button{font-size:13px}
}
`;


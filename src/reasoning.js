// Enhanced mode on Workers AI. Keep system instructions, conversation and
// source excerpts in separate roles. Only the final answer is public.
export const REASONING_MODEL = "@cf/openai/gpt-oss-20b";
export const REASONING_MAX_TOKENS = 4096;
const ON = new Set([true, 1, "true", "1"]);

export function wantsReasoning(body, url) {
  return ON.has(body?.reasoning) || ON.has(url?.searchParams?.get("reasoning"));
}

// Bindings may return a text response, Chat Completions or Responses API data.
export function finalText(result){
  const res=result?.result??result;
  const choice=res?.choices?.[0];
  if(res?.status==="incomplete" || choice?.finish_reason==="length" ||
     res?.finish_reason==="length")return "";
  const parts=res?.output?.filter?.(p=>p.type==="message" && (!p.role || p.role==="assistant"))
    .flatMap(p=>p.content||[]).filter(p=>p.type==="output_text").map(p=>p.text).join("\n");
  const raw=choice?.message?.content??parts??res?.output_text??res?.response??res;
  if(typeof raw!=="string")return "";
  const tail=raw.split(/<\/think>/i).at(-1).trim();
  if(/<think>|<\|(?:channel|start|end)\|>/i.test(tail))return "";
  return tail;
}

export async function reasoningAnswer(env,messages){
  const prompt=messages.map(m=>m.role==="system"?{...m,content:m.content+
    "\nСначала ответь на поставленный вопрос. Раздели общее правило, условия, исключения и сроки. "+
    "Проверь, что ответ учитывает оговорки после перечня и не расширяет исключения. "+
    "Ссылайся на пункты только при наличии их номеров в источнике. Не показывай внутренние рассуждения."}:m);
  try{
    const res=await env.AI.run(REASONING_MODEL,{messages:prompt,max_tokens:REASONING_MAX_TOKENS,temperature:0.1});
    if(res?.usage?.completion_tokens>=REASONING_MAX_TOKENS)return null;
    const answer=finalText(res);
    return answer?{answer}:null;
  }catch(e){
    console.warn("Enhanced answer unavailable",e?.message?.slice(0,200));
    return null;
  }
}

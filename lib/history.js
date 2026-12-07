import { chatAudioAttachment } from "./media.js";

const keys = { chat: "messages", anthropic: "messages", responses: "input", gemini: "contents" };
const isObject = value => value !== null && typeof value === "object" && !Array.isArray(value);
const pinned = item => item.role === "system" || item.role === "developer";

function responseOutput(item) {
  return item.role === "assistant" || item.type === "reasoning" ||
    item.type === "function_call" || item.type === "custom_tool_call" ||
    (typeof item.type === "string" && item.type.endsWith("_call"));
}

function roundStarts(items, protocol) {
  const starts = [];
  let output = false;
  for (let index = 0; index < items.length; index++) {
    const item = items[index];
    if (!isObject(item)) return null;
    if (protocol === "responses") {
      const now = responseOutput(item);
      if (now && !output) starts.push(index);
      output = now;
    } else if (item.role === (protocol === "gemini" ? "model" : "assistant")) {
      starts.push(index);
    }
  }
  return starts;
}

// Native mode only counts. It can leave sealed checkpoints intact because it
// neither interprets nor archives their contents.
export function countReplies(body, protocol) {
  const key = keys[protocol];
  if (!key || !isObject(body) || !Array.isArray(body[key])) return null;
  if (protocol === "responses") {
    // Some relays count each replayed assistant message/tool call, including
    // parallel calls from one response. Use that conservative bound for the
    // native signal; archival cuts still use contiguous response boundaries.
    let count = 0, outputs = 0, reasoning = false;
    const flush = () => { count += Math.max(outputs, reasoning ? 1 : 0); outputs = 0; reasoning = false; };
    for (const item of body[key]) {
      if (!isObject(item)) return null;
      if (!responseOutput(item)) flush();
      else if (item.type === "reasoning") reasoning = true;
      else outputs++;
    }
    flush();
    return count;
  }
  const starts = roundStarts(body[key], protocol);
  return starts ? starts.length : null;
}

// Produce call/result edges before choosing a cut, including calls still pending.
function toolEdges(items, protocol) {
  const active = [];
  const edges = [];
  let valid = true;
  const call = (id, name, index) => {
    if (!id && !name) { valid = false; return; }
    active.push({ id, name, index });
  };
  const result = (id, name, index) => {
    if (!id && !name) { valid = false; return; }
    const position = active.findIndex(entry => id ? entry.id === id : entry.name === name);
    if (position < 0) { valid = false; return; }
    edges.push({ call: active[position].index, result: index });
    active.splice(position, 1);
  };
  for (let index = 0; index < items.length; index++) {
    const item = items[index];
    if (protocol === "chat") {
      if (item.tool_calls !== undefined && !Array.isArray(item.tool_calls)) return null;
      for (const tool of item.tool_calls ?? []) call(tool?.id, "", index);
      if (item.function_call) call("", item.function_call.name, index);
      if (item.role === "tool") result(item.tool_call_id, "", index);
      if (item.role === "function") result("", item.name, index);
    } else if (protocol === "anthropic") {
      for (const part of Array.isArray(item.content) ? item.content : []) {
        if (part?.type === "tool_use") call(part.id, "", index);
        if (part?.type === "tool_result") result(part.tool_use_id, "", index);
      }
    } else if (protocol === "responses") {
      if (item.type === "function_call" || item.type === "custom_tool_call") call(item.call_id, "", index);
      if (item.type === "function_call_output" || item.type === "custom_tool_call_output") result(item.call_id, "", index);
    } else {
      if (item.parts !== undefined && !Array.isArray(item.parts)) return null;
      for (const part of item.parts ?? []) {
        if (part?.functionCall) call(part.functionCall.id, part.functionCall.name, index);
        if (part?.functionResponse) result(part.functionResponse.id, part.functionResponse.name, index);
      }
    }
  }
  return valid ? { edges, active } : null;
}

function opaque(items, protocol) {
  if (protocol !== "responses") return false;
  const pending = [items];
  let visited = 0;
  while (pending.length) {
    // Unknown, excessively nested or cyclic content must fail closed instead
    // of exhausting the middleware's small execution budget.
    if (++visited > 100000 || pending.length > 100000) return true;
    const value = pending.pop();
    if (["item_reference", "compaction", "context_compaction", "compaction_trigger", "encrypted_content", "computer_call_output"].includes(value.type) ||
        (value.encrypted_content !== undefined && value.encrypted_content !== null && value.encrypted_content !== "")) return true;
    for (const child of Object.values(value)) if (child !== null && typeof child === "object") pending.push(child);
  }
  return false;
}

export function planHistory(body, protocol, rule) {
  const key = keys[protocol];
  if (!key || !isObject(body) || !Array.isArray(body[key]) || !rule ||
      !Number.isInteger(rule.threshold) || !Number.isInteger(rule.keepRecent) ||
      rule.threshold < 2 || rule.keepRecent < 1 || rule.keepRecent >= rule.threshold) return null;
  const items = body[key];
  const starts = roundStarts(items, protocol);
  if (!starts || starts.length < rule.threshold || opaque(items, protocol)) return null;
  const tools = toolEdges(items, protocol);
  if (!tools) return null;

  const stride = rule.threshold - rule.keepRecent;
  const generation = Math.floor((starts.length - rule.keepRecent) / stride);
  let cut = Math.min(starts[generation * stride], items.length - 1);
  // Keep the input introducing the first retained reply when it sits beside it.
  if (cut > 0 && items[cut - 1].role === "user") cut--;
  let previous = -1;
  while (previous !== cut) {
    previous = cut;
    for (const edge of tools.edges) {
      if (edge.call < cut && edge.result >= cut) cut = edge.call;
    }
    for (const pending of tools.active) if (pending.index < cut) cut = pending.index;
    if (cut > 0 && items[cut - 1].role === "user") cut--;
  }
  const removedRounds = starts.filter(index => index < cut).length;
  if (!removedRounds || starts.length - removedRounds >= rule.threshold) return null;
  const prefix = items.slice(0, cut);
  const archived = prefix.filter(item => !pinned(item));
  if (protocol === "chat" && archived.some(item => item.audio && !chatAudioAttachment(item.audio, body.audio?.format))) return null;
  return {
    protocol, key, generation, cut, totalRounds: starts.length, removedRounds,
    archived, audioFormat: body.audio?.format,
    pinned: prefix.filter(pinned),
    recent: items.slice(cut),
  };
}


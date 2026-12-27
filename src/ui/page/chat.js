"use strict";
// The chat page of `pyroclast ui`. Uses what ui.js defines and comes after it.

// a chat: {id, title, messages}; a message: {role, content, files, reasoning_content, ...}; a file: {name, kind, data, size}, where data is
// a data: address of a picture, or a text
const hex = () => Array.from(crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2, "0")).join("");
const fresh = () => ({ id: hex(), title: "", messages: [] });
let chat = fresh(), talk = chat.messages;
let writing = null, growing = null; // what stops the answer that is on its way; the answer that is still being drawn
let chats = [], files = [];         // the list at the side; what goes with the next message
let amended = null;                 // the earlier message that the next one replaces
const canChat = () => state && state.engine === "ready";

// ---------------------------------------------------------------- signs on buttons
const SIGNS = { send: "M12 19V5M5 12l7-7 7 7", halt: "M8 8h8v8H8z", clip: "M20 11.5l-8.2 8.2a5.3 5.3 0 0 1-7.5-7.5l8.6-8.6a3.5 3.5 0 0 1 5 5l-8.6 8.6a1.8 1.8 0 0 1-2.5-2.5l7.9-7.9",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1", did: "M5 12.5l4.5 4.5L19 7", again: "M20 11a8 8 0 1 0-2.3 6.3M20 4v7h-7", amend: "M4 20h4L19 9l-4-4L4 16zM13 7l4 4", down: "M12 5v14M5 12l7 7 7-7", plus: "M12 5v14M5 12h14" };
function sign(name) {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"), p = document.createElementNS(s.namespaceURI, "path");
  s.setAttribute("viewBox", "0 0 24 24"); s.setAttribute("class", "sign"); s.setAttribute("aria-hidden", "true"); p.setAttribute("d", SIGNS[name]); s.append(p);
  return s;
}
/// A button that is only a sign; its name is for the mouse that rests on it and for screen readers.
function signed(name, label, go) { const b = button("", "bare " + name, go); b.append(sign(name)); b.title = label; b.setAttribute("aria-label", label); return b; }
for (const b of document.querySelectorAll("[data-sign]")) b.prepend(sign(b.dataset.sign));
async function copyFrom(b, text) {
  try { await navigator.clipboard.writeText(text); } catch (e) { return complain("The browser does not let this page copy. Mark the text and press Ctrl+C."); }
  b.replaceChildren(sign("did")); b.classList.add("done");
  setTimeout(() => { b.replaceChildren(sign("copy")); b.classList.remove("done"); }, 1500);
}

// ---------------------------------------------------------------- what the page shows around the messages
function drawChatState() {
  const ready = canChat();
  $("send").disabled = !ready || !$("text").value.trim() && !files.length;
  show($("send"), !writing); show($("halt"), !!writing);
  $("attach").disabled = !ready;
  $("room").classList.toggle("closed", !ready || !!writing); // nothing can be asked: no retrying and changing either
  put($("keys"), writing && growing && growing.home !== chat ? "Still writing in another chat" : "Enter sends, Shift+Enter makes a new line");
  drawChats(); drawNeed(); drawWelcome();
}
const stageNow = () => `${state.stage || "Starting"}, ${time(state.since || 0)}`;
/// The models to offer: the one that ran last, then those that ran at some time, then the others.
function offered() {
  const rank = m => state && m.id === state.id ? 0 : m.wrote ? 1 : 2;
  return models.filter(m => m.ok).sort((a, b) => rank(a) - rank(b));
}
const startIt = (m, cls) => button("Start", cls, e => act(e.target, () => post("/api/start", { id: m.id })));
/// A chat is open, but there is no model to go on with it.
function drawNeed() {
  const at = $("need"), on = state && talk.length > 0 && !canChat(), m = on && offered()[0], key = on ? `${state.engine} ${m && m.id}` : "";
  if (at.dataset.key !== key) {
    at.dataset.key = key; show(at, !!on);
    if (on) at.replaceChildren(el("span"), ...(state.engine === "loading" ? [] : [m ? startIt(m, "small") : null].filter(x => x)));
  }
  if (on) put(at.firstChild, state.engine === "loading" ? `The model is loading: ${stageNow()}` : m ? `No model is running. Go on with ${title(m)}?` : "No model is running.");
}
/// An empty chat: a few beginnings if a model is there, else the models to choose from.
function drawWelcome() {
  const at = $("talk");
  if (talk.length || !state) return;
  const how = state.engine, list = how === "none" || how === "crashed" ? offered() : [];
  const key = JSON.stringify([how, how === "ready" && [nameNow(), state.pictures], list.map(m => [m.id, m.wrote]), scanning]);
  if (at.dataset.key !== key || !at.querySelector(".welcome")) {
    at.dataset.key = key;
    const begin = (head, text, go) => { const b = button("", "begin", go); b.append(el("strong", "", head), el("span", "dim", text)); return b; };
    const write = t => () => { $("text").value = t; grown(); $("text").focus(); $("text").setSelectionRange(t.length, t.length); };
    const box = el("div", "welcome");
    if (how === "ready") box.append(el("h2", "", "What would you like to know?"), el("p", "dim", `${nameNow()} runs on this PC. Nothing you write here leaves it.`), el("div", "begins",
      begin("Write a program", "Describe what it should do", write("Write a small program that ")), begin("Explain something", "In simple words", write("Explain in simple words how ")),
      begin("Ask about a file", "Code, notes or a table", () => $("pick").click()), state.pictures ? begin("Describe a picture", "Or ask what is on it", () => $("pick").click()) : begin("Improve a text", "And say what was changed", write("Improve this text and say what you changed:\n\n"))));
    else if (how === "loading") box.append(el("h2", "", "The model is loading"), el("p", "dim stage"), el("div", "bar busy", el("i")));
    else box.append(...[el("h2", "", how === "crashed" ? "The model has stopped with an error" : "Start a model to chat"), how === "crashed" ? el("p", "bad", state.why) : null,
      ...list.slice(0, 3).map(m => el("div", "pickone", el("div", "", el("strong", "", title(m)), el("span", "dim", [size(m.bytes), m.pictures ? "sees pictures" : null, m.wrote ? `last wrote ${speed(m.wrote)} tokens/s` : null].filter(x => x).join("  ·  "))), startIt(m, "main"))),
      (() => { const a = el("a", "", list.length ? "All models" : scanning ? "Looking for models ..." : "Get a model"); a.href = list.length || scanning ? "#models" : "#get"; return el("p", "", a); })()].filter(x => x));
    at.replaceChildren(box);
  }
  if (how === "loading") put(at.querySelector(".stage"), stageNow());
}

// ---------------------------------------------------------------- earlier chats
async function loadChats() { try { chats = await get("/api/chats"); } catch (e) { return; } drawChats(); }
function drawChats() {
  const day = new Date(); day.setHours(0, 0, 0, 0);
  const ago = t => { const d = (day / 1000 - t) / 86400; return d <= 0 ? "Today" : d <= 1 ? "Yesterday" : d <= 7 ? "Last 7 days" : "Older"; };
  const rows = [], words = $("seek").value.toLowerCase().split(/\s+/).filter(w => w), list = chats.filter(c => words.every(w => c.title.toLowerCase().includes(w)));
  let group = "";
  for (const c of list) { const g = ago(c.time); if (g !== group) rows.push(["group " + (group = g), null]); rows.push([c.id, c]); }
  keep($("chats"), rows, x => {
    if (!x[1]) return el("h3", "", x[0].slice(6));
    const id = x[0], open = button("", "open", () => openChat(id)), away = button("×", "delete", () => {
      if (away.classList.contains("sure")) return dropChat(id);
      away.classList.add("sure"); put(away, "Delete?");
      setTimeout(() => { away.classList.remove("sure"); put(away, "×"); }, 3000);
    });
    away.setAttribute("aria-label", "Delete this chat");
    return el("div", "past", el("span", "busy"), open, away);
  }, (e, [id, c]) => {
    if (!c) return;
    e.classList.toggle("here", id === chat.id);
    show(e.children[0], !!growing && growing.home.id === id);
    put(e.children[1], c.title); e.children[1].title = c.title;
  });
  show($("earlier"), chats.length > 0); show($("seek"), chats.length > 7 || words.length > 0); show($("none-found"), words.length > 0 && !list.length);
}
$("seek").oninput = drawChats;
const KEPT = ["role", "content", "files", "reasoning_content", "thought", "numbers", "error"];
async function saveChat(c) {
  if (c.gone || !c.messages.length) return;
  const now = Date.now() / 1000, first = c.messages[0];
  c.title = c.title || first.content.split("\n").find(l => l.trim()) || (first.files && first.files[0] && first.files[0].name) || "A chat";
  chats = [{ id: c.id, title: c.title.trim().slice(0, 80), time: now }, ...chats.filter(x => x.id !== c.id)];
  drawChats();
  try { await post("/api/chats/save", { id: c.id, title: c.title, messages: c.messages.map(m => Object.fromEntries(KEPT.filter(k => m[k]).map(k => [k, m[k]]))) }); } catch (e) { complain(e instanceof TypeError ? GONE : e.message); }
}
function showChat(c) {
  if (amended) amend(null);
  chat = c; talk = c.messages; follow = true;
  try { localStorage.setItem("chat", c.id); } catch (e) { /* then the next visit begins with a new chat */ }
  $("talk").replaceChildren();
  for (const m of talk) { m.box = null; m.born = []; m.cold = 0; if (m === growing) m.shown = m.content.length; drawSaid(m, performance.now()); }
  $("history").classList.remove("unfolded"); $("earlier").setAttribute("aria-expanded", "false");
  drawChatState();
  toEnd();
}
async function openChat(id) {
  if (id === chat.id) return;
  if (growing && growing.home.id === id) return showChat(growing.home);
  complain("");
  try {
    const list = await post("/api/chats/open", { id }), known = chats.find(c => c.id === id);
    const text = x => typeof x === "string" ? x : "";
    showChat({ id, title: known ? known.title : "", messages: list.filter(m => m && (m.role === "user" || m.role === "assistant")).map(m => ({ role: m.role, content: text(m.content), files: Array.isArray(m.files) ? m.files.filter(f => f && typeof f.data === "string" && typeof f.name === "string") : [], reasoning_content: text(m.reasoning_content), thought: +m.thought || 0, numbers: text(m.numbers), error: text(m.error), done: true })) });
  } catch (e) { complain(e instanceof TypeError ? GONE : e.message); loadChats(); }
}
async function dropChat(id) {
  if (growing && growing.home.id === id) { growing.home.gone = true; if (writing) writing.abort(); writing = growing = null; }
  if (id === chat.id) { chat.gone = true; showChat(fresh()); }
  chats = chats.filter(c => c.id !== id); drawChats();
  try { await post("/api/chats/delete", { id }); } catch (e) { complain(e instanceof TypeError ? GONE : e.message); loadChats(); }
}
$("earlier").onclick = () => $("earlier").setAttribute("aria-expanded", `${$("history").classList.toggle("unfolded")}`);
$("new").onclick = async () => {
  if (talk.length && !still.matches) await $("talk").animate([{ opacity: 1 }, { opacity: 0, transform: "translateY(-10px)" }], { duration: 200, easing: "ease-in" }).finished;
  if (talk.length) showChat(fresh());
  $("text").focus();
};

// ---------------------------------------------------------------- files
const PICTURE = /\.(png|jpe?g|webp|gif|bmp)$/i, MOST = 32 << 20, MOST_TEXT = 4 << 20;
const isPicture = f => f.kind === "picture" && /^data:image\//.test(f.data);
/// A text in UTF-8, UTF-16 or the old Western encoding; null if it is none.
function asText(b) {
  const a = new Uint8Array(b);
  if (a[0] === 0xFF && a[1] === 0xFE) return new TextDecoder("utf-16le").decode(a);
  if (a.subarray(0, 65536).includes(0)) return null;
  try { return new TextDecoder("utf-8", { fatal: true }).decode(a); } catch (e) { /* not UTF-8 */ }
  // text has hardly any control characters, other files are full of them
  const odd = a.subarray(0, 65536).filter(x => x < 32 && x !== 9 && x !== 10 && x !== 13).length;
  return odd ? null : new TextDecoder("windows-1252").decode(a);
}
async function addFiles(list) {
  const no = [];
  for (const f of list) {
    try {
      if (f.size > MOST) no.push(`${f.name} is larger than 32 MiB.`);
      else if (PICTURE.test(f.name) || /^image\/(png|jpeg|webp|gif|bmp)$/.test(f.type)) {
        if (!state || !state.pictures) { no.push(`${f.name}: this model cannot see pictures.`); continue; }
        const data = await new Promise((ok, bad) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => bad(r.error); r.readAsDataURL(f); });
        // a picture whose type the browser did not know goes by its name
        const kind = (f.name.match(PICTURE) || [, "png"])[1].toLowerCase().replace("jpg", "jpeg");
        files.push({ name: f.name || "picture", kind: "picture", data: /^data:image\//.test(data) ? data : data.replace(/^data:[^;,]*/, "data:image/" + kind), size: f.size });
      } else {
        const text = f.size > MOST_TEXT ? null : asText(await f.arrayBuffer());
        if (f.size > MOST_TEXT) no.push(`${f.name}: text files can have 4 MiB at most.`);
        else if (text == null) no.push(`${f.name} cannot be read here: only pictures and text files work, such as code, notes and tables in CSV.`);
        else if (!text.trim()) no.push(`${f.name} is empty.`);
        else files.push({ name: f.name || "text", kind: "text", data: text, size: f.size });
      }
    } catch (e) { no.push(`${f.name} could not be read.`); }
  }
  put($("attach-note"), no.join(" ")); show($("attach-note"), no.length > 0);
  drawFiles();
}
const kib = n => n < 1024 ? `${n} bytes` : n < 1 << 20 ? `${Math.round(n / 1024)} KiB` : `${(n / (1 << 20)).toFixed(1)} MiB`;
function chip(f) {
  const picture = isPicture(f) ? el("img") : null;
  if (picture) { picture.src = f.data; picture.alt = ""; }
  return [picture, el("span", "", f.name), el("span", "dim", kib(+f.size || 0))];
}
function drawFiles() {
  $("files").replaceChildren(...files.map(f => {
    const away = button("×", "", () => { files = files.filter(x => x !== f); drawFiles(); $("text").focus(); });
    away.setAttribute("aria-label", `Leave out ${f.name}`);
    return el("li", "file", ...chip(f), away);
  }));
  show($("files"), files.length > 0);
  drawChatState();
}
$("attach").onclick = () => $("pick").click();
$("pick").onchange = async () => { await addFiles([...$("pick").files]); $("pick").value = ""; $("text").focus(); };
$("text").onpaste = e => { if (e.clipboardData.files.length) { e.preventDefault(); addFiles([...e.clipboardData.files]); } };
let over = 0; // how deep the mouse is inside while it carries files
const carries = e => page === "chat" && [...e.dataTransfer.types].includes("Files");
addEventListener("dragenter", e => { if (carries(e)) { over++; $("chat").classList.toggle("over", !!canChat()); } });
addEventListener("dragleave", e => { if (carries(e) && --over <= 0) { over = 0; $("chat").classList.remove("over"); } });
// also outside the chat: otherwise the browser would open the file in place of this page
addEventListener("dragover", e => { if ([...e.dataTransfer.types].includes("Files")) e.preventDefault(); });
addEventListener("drop", e => { if (!e.dataTransfer.files.length) return; e.preventDefault(); over = 0; $("chat").classList.remove("over"); if (page === "chat" && canChat()) addFiles([...e.dataTransfer.files]); });

/// A message as the engine wants it: texts as part of the message, pictures beside it if the model can see them.
function forModel(m) {
  if (m.role !== "user") return { role: "assistant", content: m.content, reasoning_content: m.reasoning_content };
  const all = m.files || [], sees = state && state.pictures, pictures = all.filter(f => isPicture(f) && sees);
  const texts = all.filter(f => !pictures.includes(f)).map(f => {
    if (f.kind === "picture") return `(A picture, ${f.name}, was here. You cannot see pictures.)`;
    let fence = "```";
    while (f.data.includes(fence)) fence += "`";
    return `File ${f.name}:\n${fence}\n${f.data.replace(/\s+$/, "")}\n${fence}`;
  });
  const text = [...texts, m.content].filter(x => x).join("\n\n");
  if (!pictures.length) return { role: "user", content: text };
  return { role: "user", content: [...pictures.map(f => ({ type: "image_url", image_url: { url: f.data } })), ...(text ? [{ type: "text", text }] : [])] };
}

// ---------------------------------------------------------------- Markdown as elements, never as HTML
/// **bold**, *italics*, ~~struck out~~, `code` and links in a line.
const MARKS = /\\([\\`*_~[\]#|])|(`+)(.+?)\2(?!`)|\*\*(.+?)\*\*(?!\*)|(?<!\w)__(.+?)__(?!\w)|~~(.+?)~~|\*(?![\s*])(.+?)(?<![\s*])\*(?!\*)|(?<!\w)_(?![\s_])(.+?)(?<![\s_])_(?!\w)|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>"'`)\]]*[^\s<>"'`)\].,;:!?])/g;
function inline(text) {
  const out = [];
  let at = 0;
  const link = (what, to) => { const a = el("a", "", what); a.href = to; a.target = "_blank"; a.rel = "noopener noreferrer"; return a; };
  for (const m of text.matchAll(MARKS)) {
    if (m.index > at) out.push(text.slice(at, m.index));
    if (m[1]) out.push(m[1]);
    else if (m[2]) out.push(el("code", "", m[3].replace(/^ (.+) $/, "$1")));
    else if (m[4] || m[5]) out.push(el("strong", "", ...inline(m[4] || m[5])));
    else if (m[6]) out.push(el("s", "", ...inline(m[6])));
    else if (m[7] || m[8]) out.push(el("em", "", ...inline(m[7] || m[8])));
    else out.push(m[9] ? link(m[9], m[10]) : link(m[11], m[11]));
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}
const FENCE = /^\s*(```+|~~~+)\s*([\w+#.-]*)/, ITEM = /^\s*([-*+]|\d{1,9}[.)])(\s+|$)(.*)/, RULE = /^\s*([-*_])(\s*\1){2,}\s*$/, HEAD = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/, QUOTE = /^\s{0,3}>\s?(.*)/, UNDER = /^\s*\|?\s*:?-{2,}[-|:\s]*$/;
const endOf = f => new RegExp(`^\\s*${f[0]}{${f.length},}\\s*$`);
const indent = l => { let n = 0; for (const c of l) { if (c === " ") n++; else if (c === "\t") n += 4; else break; } return n; };
const dedent = (l, by) => { let i = 0; while (by > 0 && (l[i] === " " || l[i] === "\t")) by -= l[i++] === "\t" ? 4 : 1; return l.slice(i); };
/// The blocks of a text, each with its source and what makes its element: while an answer grows only the last one is made anew.
function blocks(text) {
  const out = [], lines = text.split("\n");
  let i = 0;
  const table = n => lines[n].includes("|") && UNDER.test(lines[n + 1] || "");
  while (i < lines.length) {
    const from = i, l = lines[i];
    let make, m;
    if (!l.trim()) { i++; continue; }
    if (m = l.match(FENCE)) {
      const code = [], end = endOf(m[1]), by = indent(l), kind = m[2];
      for (i++; i < lines.length && !end.test(lines[i]); i++) code.push(dedent(lines[i], by));
      if (i++ >= lines.length) { i = lines.length; if (/^\s*[`~]{1,2}$/.test(code[code.length - 1] || "")) code.pop(); } // half of its end is there
      make = () => codeBox(code.join("\n"), kind);
    } else if (m = l.match(HEAD)) { i++; const [, deep, what] = m; make = () => el(`h${Math.min(6, deep.length + 2)}`, "", ...inline(what)); }
    else if (RULE.test(l)) { i++; make = () => el("hr"); }
    else if (QUOTE.test(l)) {
      const inner = [];
      for (; i < lines.length && (m = lines[i].match(QUOTE)); i++) inner.push(m[1]);
      make = () => el("blockquote", "", ...blocks(inner.join("\n")).map(b => b.make()));
    } else if (m = l.match(ITEM)) {
      const top = indent(l), counted = /\d/.test(m[1]), first = parseInt(m[1], 10), items = [];
      const sameKind = (x, n) => { const t = x.match(ITEM); return t && n <= top + 1 && /\d/.test(t[1]) === counted && !RULE.test(x) ? t : null; };
      let wide = 2, end = null;
      for (; i < lines.length; i++) {
        const x = lines[i], n = indent(x);
        if (end) { items[items.length - 1].push(dedent(x, wide)); if (end.test(x)) end = null; continue; }
        if (!x.trim()) {
          let next = i;
          while (next < lines.length && !lines[next].trim()) next++;
          if (next === lines.length || !(indent(lines[next]) >= top + 2 || sameKind(lines[next], indent(lines[next])))) break;
          items[items.length - 1].push(""); continue;
        }
        const t = sameKind(x, n);
        if (t) { wide = n + t[1].length + Math.min(t[2].length || 1, 4); items.push([t[3]]); }
        else if (n < top + 2 && (ITEM.test(x) || FENCE.test(x) || HEAD.test(x) || QUOTE.test(x) || RULE.test(x))) break;
        else items[items.length - 1].push(dedent(x, wide));
        const f = (t ? t[3] : x).match(FENCE);
        if (f) end = endOf(f[1]);
      }
      make = () => {
        const list = el(counted ? "ol" : "ul", "", ...items.map(t => {
          const inner = blocks(t.join("\n").replace(/^\[([ xX])\]\s+/, (_, c) => c === " " ? "☐ " : "☑ ")).map(b => b.make());
          return el("li", "", ...(inner[0] && inner[0].tagName === "P" ? [...inner[0].childNodes, ...inner.slice(1)] : inner));
        }));
        if (counted) list.start = first;
        return list;
      };
    } else if (table(i)) {
      const cells = x => x.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map(c => c.trim()), right = cells(lines[i + 1]).map(c => /^-+:$/.test(c));
      const row = (x, kind) => el("tr", "", ...cells(x).map((c, n) => el(kind, right[n] ? "right" : "", ...inline(c)))), body = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) body.push(lines[i]);
      make = () => el("div", "wider", el("table", "", el("thead", "", row(l, "th")), el("tbody", "", ...body.map(x => row(x, "td")))));
    } else {
      const text = [];
      do text.push(lines[i++].trim()); while (i < lines.length && lines[i].trim() && ![FENCE, HEAD, QUOTE, RULE, ITEM].some(r => r.test(lines[i])) && !table(i));
      make = () => el("p", "", ...text.flatMap((x, n) => n ? [el("br"), ...inline(x)] : inline(x)));
    }
    out.push({ src: lines.slice(from, i).join("\n"), make });
  }
  return out;
}
const WORDS_OF_CODE = new Set("abstract and as async await begin bool boolean break case catch char class const constexpr continue crate def default del delete do double elif else end enum except export extends extern false final finally float fn for foreach from func function global if impl implements import in include inline instanceof int interface is lambda let local long loop match mod module move mut namespace new nil none not null nullptr or override package pass private protected pub public raise ref return self short signed sizeof static str string struct super switch template then this throw throws trait true try type typedef typename typeof undefined union unless unsafe unsigned until use using var virtual void volatile when where while with yield".split(" "));
const WORDS_OF_SQL = new Set("add all alter and as asc between by case create cross default delete desc distinct drop else end exists foreign from full group having in index inner insert into is join key left like limit not null offset on or order outer primary references right select set table then union unique update values view when where with".split(" "));
const HASHES = /^(py|python|sh|bash|zsh|shell|console|fish|ps1|powershell|rb|ruby|pl|perl|r|yaml|yml|toml|ini|conf|make|makefile|cmake|dockerfile|docker|nix|elixir|julia|gitignore)$/, PLAIN = /^(|text|txt|plain|plaintext|output|log|csv|md|markdown|diff|tree)$/;
/// Code in four colours: remarks, texts, numbers and the words of its language. It need not be right in every corner, only help the eye.
function coloured(code, kind) {
  if (PLAIN.test(kind) || code.length > 60000) return [code];
  const sql = /sql$/.test(kind), remark = HASHES.test(kind) ? /(?<![\w$&])#.*/ : /^(lua|haskell|hs|ada)$/.test(kind) || sql ? /--.*/ : /\/\/.*|\/\*[\s\S]*?(?:\*\/|$)|<!--[\s\S]*?(?:-->|$)/;
  const text = /"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?/.source + (/^(rs|rust)$/.test(kind) ? /|'(?:\\.|[^'\\\n])'/.source : /|'(?:\\.|[^'\\\n])*'/.source) + (/^(js|jsx|ts|tsx|javascript|typescript|go)$/.test(kind) ? /|`(?:\\[\s\S]|[^`\\])*`?/.source : "");
  const out = [], words = sql ? WORDS_OF_SQL : WORDS_OF_CODE;
  let at = 0;
  for (const m of code.matchAll(new RegExp(`(${remark.source})|(${text})|(\\b\\d[\\w.]*)|([A-Za-z_]\\w*)`, "g"))) {
    const cls = m[1] ? "remark" : m[2] ? "text" : m[3] ? "number" : words.has(sql ? m[4].toLowerCase() : m[4]) || /^(True|False|None)$/.test(m[4]) ? "word" : "";
    if (!cls) continue;
    if (m.index > at) out.push(code.slice(at, m.index));
    out.push(el("span", "in-" + cls, m[0])); at = m.index + m[0].length;
  }
  if (at < code.length) out.push(code.slice(at));
  return out;
}
function codeBox(code, kind) {
  const top = el("div", "top", signed("copy", "Copy this code"));
  top.dataset.kind = kind || "text"; // shown by the style sheet, so that it is no part of the text
  return el("div", "code", top, el("pre", "", el("code", "", ...coloured(code, kind.toLowerCase()))));
}
$("talk").addEventListener("click", e => { const b = e.target.closest(".code .copy"); if (b) copyFrom(b, b.closest(".code").querySelector("code").textContent); });

// ---------------------------------------------------------------- drawing messages
/// Boxes for one message; `m.box` holds them while an answer grows.
function drawSaid(m, now) {
  if (!m.box) {
    const copy = signed("copy", m.role === "user" ? "Copy this message" : "Copy this answer", () => copyFrom(copy, m.content));
    if (m.role === "user") {
      const given = (m.files || []).map(f => { if (!isPicture(f)) return el("span", "file", ...chip(f)); const i = el("img"); i.src = f.data; i.alt = f.name; return i; });
      m.box = el("div", "said user", given.length ? el("div", "given", ...given) : null, m.content ? el("div", "bubble", m.content) : null, el("div", "foot", signed("again", "Answer this", () => retry(m)), signed("amend", "Change this message and ask again", () => amend(m)), m.content ? copy : null));
      $("talk").append(m.box); return;
    }
    m.box = el("div", "said", el("details", "", el("summary"), el("div", "thoughts")), el("div", "text"), el("p", "embers", el("i"), el("i"), el("i"), el("span")), el("div", "foot", el("span", "numbers"), copy, signed("again", "Try again", () => retry(m))));
    $("talk").append(m.box);
  }
  const [thoughts, text, embers, foot] = m.box.children, numbers = foot.firstChild, begun = m.done ? m.content : m.shown > 0;
  show(thoughts, !!m.reasoning_content);
  thoughts.classList.toggle("now", !m.done && !m.content);
  put(thoughts.firstChild, m.thought ? `Thought for ${time(m.thought / 1000)}` : m.done ? "Thoughts" : "Thinking");
  if (thoughts.open || m.done) put(thoughts.lastChild, m.reasoning_content.trim());
  drawText(m, text, now);
  if (m.error && !m.box.querySelector(".text + .bad")) text.after(el("p", "bad", m.error));
  show(embers, !m.done && !begun && !m.reasoning_content);
  put(embers.lastChild, state && state.doing === "reading" ? "Reading" : "");
  m.box.classList.toggle("growing", !m.done);
  put(numbers, m.done ? m.numbers : begun && state && state.slots < 2 && state.speed > 0 ? `${speed(state.speed)} tokens/s` : "");
  show(foot, m.done || !!numbers.textContent);
}
/// The text of an answer. What has not changed stays, so that it can be marked while more is written, and is not made again.
const COOL = 650; // ms
function drawText(m, at, now) {
  const list = blocks(m.done ? m.content : m.content.slice(0, m.shown)), born = m.born;
  let all = 0;
  const made = list.map((b, i) => {
    const old = at.children[i];
    if (old && old.cool && old.src === b.src) { all += old.long; return null; }
    const e = b.make();
    e.src = b.src; e.long = e.textContent.length; e.from = all; all += e.long;
    return e;
  });
  if (!m.done && list.length) {
    while (born.length && born[born.length - 1][0] > all) born.pop(); // a ** that has found its end shortens the text
    if (!born.length || born[born.length - 1][0] < all) born.push([all, now]);
    while (born.length > 1 && now - born[0][1] > COOL) m.cold = born.shift()[0];
  }
  made.forEach((e, i) => {
    if (!e) return;
    e.cool = m.done || i < made.length - 1 && e.from + e.long <= m.cold;
    if (!m.done && !still.matches) warm(e, m, now);
    if (!m.done && i === made.length - 1) spark(e);
    const old = at.children[i];
    if (!old) at.append(e); else if (!old.isEqualNode(e)) old.replaceWith(e); else Object.assign(old, { src: e.src, long: e.long, cool: e.cool });
  });
  while (at.children.length > list.length) at.lastChild.remove();
}
/// New words come in glowing and cool down to the colour of the text.
function warm(block, m, now) {
  const nodes = [], w = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  while (w.nextNode()) nodes.push(w.currentNode);
  let end = block.from + block.long;
  for (let i = nodes.length - 1; i >= 0 && end > m.cold; i--) {
    const node = nodes[i], from = end - node.length, parts = [];
    let cut = from;
    for (const [to, at] of [[m.cold, -1e9], ...m.born]) {
      if (to <= cut) continue;
      const piece = node.data.slice(cut - from, to - from), hot = Math.max(0, 1 - (now - at) / COOL);
      if (piece) {
        if (hot > 0) { const s = el("span", "", piece); s.style.color = `color-mix(in srgb, #ffb066 ${Math.round(100 * hot)}%, currentColor)`; s.style.opacity = Math.min(1, 1.6 * (1 - hot)).toFixed(2); parts.push(s); } else parts.push(piece);
      }
      cut = Math.max(cut, to);
      if (cut >= end) break;
    }
    if (parts.length) node.replaceWith(...parts);
    end = from;
  }
}
/// An ember behind the last word, inside its paragraph, list entry or code.
function spark(last) {
  for (let e; (e = last.lastElementChild) && last.lastChild === e && (/^(UL|OL|LI|PRE|TABLE|TBODY|TR|TD|DIV|P|BLOCKQUOTE)$/.test(e.tagName) || e.tagName === "CODE" && last.tagName === "PRE");) last = e;
  last.append(el("i", "ember"));
}
/// While an answer is written the page follows it, until somebody scrolls up; at the end it follows again.
let follow = true, scrolled = 0;
const depth = () => $("talk").scrollHeight - $("talk").clientHeight;
function toEnd() { follow = true; $("talk").scrollTop = depth(); scrolled = $("talk").scrollTop; show($("latest"), false); }
$("talk").addEventListener("scroll", () => {
  const y = $("talk").scrollTop;
  if (y < scrolled - 4) follow = false; else if (y > depth() - 40) follow = true;
  scrolled = y;
  show($("latest"), !follow && talk.length > 0 && depth() - y > 120);
}, { passive: true });
$("latest").onclick = () => { follow = true; show($("latest"), false); };
function glide(dt) {
  const at = $("talk"), left = depth() - at.scrollTop;
  if (!follow || !talk.length || left < 1) return;
  at.scrollTop = still.matches ? depth() : at.scrollTop + Math.max(1, left * (1 - Math.exp(-dt / .12)));
  scrolled = at.scrollTop;
}
/// One step of the answer that is being written: the text comes in lumps from the engine and is shown at an even pace.
function flow(now) {
  const m = growing;
  if (m && m.home !== chat) { // it goes on while another chat is looked at
    if (m.ended) { m.done = true; growing = null; saveChat(m.home); drawChatState(); }
    return;
  }
  if (!m || now - (m.at || 0) < (m.wait || 0)) return;
  const left = m.content.length - m.shown, step = Math.min(.2, (now - (m.at || now - 16)) / 1000);
  // not later than a third of a second behind the engine
  m.shown += still.matches ? left : Math.min(left, Math.ceil(left * (1 - Math.exp(-step / .15))));
  m.at = now;
  if (m.ended && m.shown >= m.content.length && (still.matches || !m.born.length || now - m.born[m.born.length - 1][1] > COOL)) { m.done = true; growing = null; saveChat(chat); drawChatState(); }
  if (!m.done && now - m.kept > 5000) { m.kept = now; saveChat(chat); } // in case the page is closed meanwhile
  drawSaid(m, now);
  m.wait = 4 * (performance.now() - now); // very long answers: draw less often rather than keep the browser busy
}

// ---------------------------------------------------------------- asking
/// Takes this message and all that follow it out of the chat.
function cutFrom(at) { for (const m of talk.splice(at)) if (m.box) m.box.remove(); }
const idle = () => canChat() && !writing;
/// The same question once more: the answer goes, a new one comes.
function retry(m) {
  const at = talk.indexOf(m);
  if (at < 0 || !idle()) return;
  if (amended) amend(null);
  if (growing) { growing.done = true; drawSaid(growing, performance.now()); growing = null; }
  cutFrom(m.role === "user" ? at + 1 : at);
  answer();
}
/// Puts an earlier message back into the box; when it is sent it takes its old place, and what followed is asked anew. null: leaves it.
function amend(m) {
  if (m && !idle()) return;
  if (amended && amended.box) amended.box.classList.remove("amended");
  $("text").value = m ? m.content : ""; files = m ? [...m.files || []] : [];
  amended = m;
  if (m) m.box.classList.add("amended");
  show($("amending"), !!m); drawFiles(); grown(); $("text").focus();
}
$("leave").onclick = () => amend(null);
function send(text, given) {
  if (!talk.length) { $("talk").replaceChildren(); $("talk").dataset.key = ""; }
  const at = amended ? talk.indexOf(amended) : -1;
  if (at >= 0) cutFrom(at);
  amended = null; show($("amending"), false);
  const m = { role: "user", content: text, files: given };
  talk.push(m); drawSaid(m);
  return answer();
}
async function answer() {
  const a = { role: "assistant", content: "", reasoning_content: "", numbers: "", shown: 0, born: [], cold: 0, home: chat, kept: performance.now() }, stop = writing = new AbortController();
  const body = { stream: true, messages: talk.filter(m => m.content || m.files && m.files.length).map(forModel) };
  if ($("effort").value) body.reasoning_effort = $("effort").value;
  talk.push(a);
  if (growing) { growing.done = true; drawSaid(growing, performance.now()); }
  growing = a; follow = true;
  drawSaid(a, performance.now()); drawChatState(); saveChat(chat);
  let began = 0;
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: stop.signal });
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error && (j.error.message || j.error) || `The model did not answer (${r.status}).`); }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "", ended = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const l of lines) {
        if (!l.startsWith("data:")) continue;
        const d = l.slice(5).trim();
        if (d === "[DONE]") { ended = true; continue; }
        const j = JSON.parse(d);
        if (j.error) throw new Error(j.error.message || j.error);
        const c = j.choices && j.choices[0];
        if (c && c.delta) {
          if (c.delta.reasoning_content) { began = began || performance.now(); a.reasoning_content += c.delta.reasoning_content; }
          if (c.delta.content) { if (began && !a.thought) a.thought = performance.now() - began; a.content += c.delta.content; }
        }
        const t = j.timings, long = t ? (t.cache_n || 0) + t.prompt_n + t.predicted_n : 0;
        if (t && t.predicted_n) a.numbers = `read ${num(t.prompt_n)} tokens${t.prompt_n >= 20 ? ` at ${speed(t.prompt_per_second)}/s` : ""}  ·  wrote ${num(t.predicted_n)} at ${speed(t.predicted_per_second)}/s${state && state.ctx ? `  ·  chat ${count(long)} of ${count(state.ctx)}` : ""}`;
      }
    }
    if (!ended) throw new Error("The answer ended early. The Status page says whether the model is still running.");
  } catch (e) {
    if (e.name === "AbortError") { a.numbers = a.numbers || "stopped"; a.shown = a.content.length; }
    else a.error = e instanceof TypeError ? "The answer ended early. The Status page says whether the model is still running." : e.message;
  }
  a.ended = true; // `flow` shows the rest and finishes it
  if (writing === stop) writing = null;
  drawChatState();
}
/// The box grows with its text, up to a third of the window.
function grown() { const t = $("text"); t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, innerHeight / 3)}px`; $("send").disabled = !canChat() || !t.value.trim() && !files.length; }
$("text").oninput = grown;
$("ask").onsubmit = e => {
  e.preventDefault();
  const text = $("text").value.trim(), given = files;
  if (!text && !given.length || !idle()) return;
  $("text").value = ""; files = []; drawFiles(); grown(); show($("attach-note"), false);
  send(text, given);
};
$("text").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("ask").requestSubmit(); }
  if (e.key === "Escape" && amended) amend(null);
};
$("halt").onclick = () => { if (writing) writing.abort(); };
// a click anywhere in the box is meant for the text
$("box").onclick = e => { if (e.target === $("box") || e.target.className === "row") $("text").focus(); };
try { $("effort").value = localStorage.getItem("effort") || ""; } catch (e) { /* no memory: automatic */ }
$("effort").onchange = () => { try { localStorage.setItem("effort", $("effort").value); } catch (e) { /* only for now, then */ } };

loadChats().then(() => {
  let last = null;
  try { last = localStorage.getItem("chat"); } catch (e) { /* no memory: a new chat */ }
  if (!talk.length && chats.some(x => x.id === last)) openChat(last);
});

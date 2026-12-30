"use strict";
// "Get models": the search, the downloads, and the steps of a first start. Uses the helpers of ui.js.
let shop = null, jobs = [], asking = 0, found = null, openPlan = null; // openPlan: the model whose files are shown, { at, plan }
const LEVEL = { good: ["✓", "fits"], slow: ["!", "tight"], no: ["✕", "off"] };
const fitLine = (level, say) => say ? el("p", "fit " + (LEVEL[level] || ["", ""])[1], `${(LEVEL[level] || [""])[0]} ${say}`.trim()) : null;
const hugging = project => { const a = el("a", "", project); a.href = `https://huggingface.co/${project}`; a.target = "_blank"; a.rel = "noopener noreferrer"; return a; };
const working = () => jobs.some(j => ["waiting", "loading", "checking", "pausing"].includes(j.now));

async function loadShop() {
  try { shop = await get("/api/get"); } catch (e) { return; }
  jobs = shop.jobs;
  drawShop(); drawJobs(); drawSteps();
}
/// The downloads move on by themselves while their page is open.
async function watchJobs() {
  clearTimeout(asking);
  const wanted = page === "models" || page === "setup";
  if (wanted && working()) {
    const before = jobs.filter(j => j.now === "done").length;
    try { jobs = await get("/api/get/jobs"); } catch (e) { /* the next one may work */ }
    drawJobs(); drawSteps();
    if (jobs.filter(j => j.now === "done").length !== before) { await loadModels(); await loadShop(); }
  }
  if (wanted) asking = setTimeout(watchJobs, 700);
}
const change = (j, what) => e => act(e.target, async () => { await post("/api/get/change", { job: j.job, do: what }); jobs = await get("/api/get/jobs"); drawJobs(); drawSteps(); });

// ---------------------------------------------------------------- downloads
const left = j => j.speed > 0 ? (j.bytes - j.got) / j.speed : 0;
function jobText(j) {
  const much = `${gib(j.got).toFixed(1)} of ${gib(j.bytes).toFixed(1)} GiB`;
  return { waiting: `${much}, waits for the one before it`, loading: `${much}${j.speed ? `, ${(j.speed / 1e6).toFixed(0)} MB/s, ${left(j) >= 60 ? `${span(Math.ceil(left(j) / 60) * 60).replace(" 0 s", "")} left` : "less than a minute left"}` : ", connecting"}`,
    checking: `${much}, comparing it with its checksum`, pausing: `${much}, pausing`, paused: `${much}, paused`, failed: much, done: `${gib(j.bytes).toFixed(1)} GiB, complete and checked` }[j.now];
}
function drawJobs() {
  for (const at of document.querySelectorAll(".jobs")) keep(at, jobs.map(j => [`${j.job}`, j]), ([, j]) => el("div", "job", el("div", "job-head", el("h4"), el("p", "facts"), el("p", "buttons")), bar(), el("p", "off"), byHand(j.project)), (e, [, j]) => {
    const [head, much, why, hand] = e.children;
    const [name, text, row] = head.children;
    show(hand, j.now === "failed");
    put(name, j.title); fillBar(much, j.got / Math.max(1, j.bytes), j.now === "failed" ? "bad" : ""); show(much, j.now !== "done");
    put(text, jobText(j)); put(why, j.why); show(why, !!j.why);
    const model = models.find(m => m.id === j.model && m.ok), key = `${j.now} ${!!model} ${running()}`;
    if (row.dataset.key === key) return;
    row.dataset.key = key;
    row.replaceChildren(...[
      j.now === "done" && model && !foreign() && !isIt(model) ? button(running() ? "Switch to it" : "Start", "main", e => act(e.target, async () => { await post("/api/start", { id: model.id }); location.hash = "#status"; })) : null,
      ["loading", "checking", "waiting"].includes(j.now) ? button("Pause", "small", change(j, "pause")) : null,
      j.now === "paused" ? button("Continue", "main small", change(j, "go")) : null, j.now === "failed" ? button("Try again", "main small", change(j, "go")) : null,
      ["paused", "failed"].includes(j.now) ? sure("Delete", change(j, "drop")) : null,
      j.now === "done" ? button("Dismiss", "small", change(j, "drop")) : null].filter(x => x));
  });
  show($("jobs-panel"), jobs.length > 0);
}
/// A button that asks once more.
function sure(text, go) { const b = button(text, "", () => { b.textContent = "Really delete?"; b.onclick = go; setTimeout(() => { b.textContent = text; b.onclick = first; }, 4000); }), first = b.onclick; return b; }

// ---------------------------------------------------------------- what belongs to a model
/// For whoever wants to get the files without this page.
function byHand(project) {
  const p = el("p", "dim"), a = hugging(project);
  a.href += "/tree/main"; a.textContent = "See the files on Hugging Face";
  p.append(a, `. If you download some yourself, put them into a folder of their own in ${shop ? shop.folder : "the folder of your models"}, and look for models again.`);
  return p;
}
/// The files of a model before anything is downloaded.
function planBox(p) {
  const box = el("div", "plan");
  if (!p) { box.append(el("p", "dim", "Looking at the files on Hugging Face ...")); return box; }
  if (p.error) { box.append(...[el("p", "off", p.error), p.project ? byHand(p.project) : null, el("p", "buttons", button("Close", "", closePlan))].filter(x => x)); return box; }
  if (!p.ok) { box.append(...[el("p", "off", p.why), p.detail ? el("p", "where", p.detail) : null, el("p", "dim", "Nothing was downloaded."), byHand(p.project), el("p", "buttons", button("Close", "", closePlan))].filter(x => x)); return box; }
  const list = el("ul", "", ...p.files.map(f => el("li", "", el("span", "", f.name), el("span", "dim", f.what), el("span", "right", f.there ? "is here already" : size(f.bytes)))));
  const tight = p.room != null && p.room < p.missing + 2 * 2 ** 30;
  const from = el("p", "dim", "From "); from.append(hugging(p.project), `, to ${p.folder}. ${p.room == null ? "" : `${size(p.room)} are free there.`}`);
  const go = button(p.missing ? "Start download" : "All of it is here", "main", e => act(e.target, async () => { await post("/api/get/start", { plan: p.plan }); openPlan = null; toast("Download started"); await loadShop(); drawFound(); window.scrollTo(0, 0); }));
  go.disabled = tight || !p.missing;
  box.append(...[fitLine(p.fit, p.say), list, from, tight ? el("p", "off", `There is not enough room on this drive: ${size(p.missing)} are needed.`) : null, el("p", "buttons", go, button("Close", "", closePlan))].filter(x => x));
  return box;
}
function closePlan() { openPlan = null; drawShop(); drawFound(); drawSteps(); }
async function plan(at, ask) {
  const mine = openPlan = { at, plan: null };
  const draw = () => { drawShop(); drawFound(); drawSteps(); };
  draw();
  try { mine.plan = await post("/api/get/plan", ask); } catch (e) {
    const offer = shop && Array.isArray(shop.offers) ? shop.offers.find(o => o.id === (ask && ask.offer)) : null;
    mine.plan = { error: e instanceof TypeError ? GONE : e.message, project: (ask && ask.project) || (offer && offer.project) || "" };
  }
  if (openPlan === mine) draw();
}
const boxAt = at => openPlan && openPlan.at === at ? planBox(openPlan.plan) : null;
const here = o => models.find(m => m.ok && (m.known === o.id || m.name === o.file));
const coming = o => jobs.find(j => j.now !== "done" && j.title === `${o.title}, ${o.quant}`);

/// The model that a first start suggests.
function offer(o, at) {
  const have = here(o), load = coming(o);
  const facts = factLine([o.quant, `${o.bits}-bit`, size(o.bytes)]);
  const right = el("div", "do", have ? el("span", "dim", "On this PC") : load ? el("span", "dim", "Downloading") : button("Get it", "main", () => plan(at, { offer: o.id })));
  return el("div", o.fit === "no" && !have ? "item no" : "item", el("div", "", el("h4", "", o.title), el("p", "facts", facts), el("p", "dim", o.about), have ? null : fitLine(o.fit, o.say)), right, boxAt(at));
}
// Real Hugging Face org avatars served same-origin through /api/get/avatar/<owner> (keeps strict img-src 'self' data:; CSP).
const FAMILY_META = {
  qwen4: { label: "Qwen", org: "Qwen", letter: "Q" },
  muse: { label: "Meta", org: "meta-models", letter: "M" },
  gemma: { label: "Google", org: "google", letter: "G" },
  "gemma-26b": { label: "Google", org: "google", letter: "G" },
  "gemma-31b": { label: "Google", org: "google", letter: "G" },
  nemochonk: { label: "Mistral", org: "mistralai", letter: "M" },
  nvidia: { label: "NVIDIA", org: "nvidia", letter: "N" },
  "flash-next": { label: "Qwen", org: "Qwen", letter: "Q" },
  deepseek: { label: "DeepSeek", org: "deepseek-ai", letter: "D" },
  mistral: { label: "Mistral", org: "mistralai", letter: "M" },
  microsoft: { label: "Microsoft", org: "microsoft", letter: "M" },
  xai: { label: "xAI", org: "xai-org", letter: "X" },
  other: { label: "Model", org: "", letter: "M" },
};
function offerFamily(o) {
  const s = `${o.id || ""} ${o.title || ""} ${o.project || ""}`.toLowerCase();
  if (s.includes("flash-next") || s.includes("flash next")) return "flash-next";
  if (s.includes("qwen")) return "qwen4";
  if (s.includes("muse") || s.includes("llama") || s.includes("meta-")) return "muse";
  if (s.includes("gemma") && s.includes("26b")) return "gemma-26b";
  if (s.includes("gemma") && s.includes("31b")) return "gemma-31b";
  if (s.includes("gemma") || s.includes("google")) return "gemma";
  if (s.includes("nemochonk")) return "nemochonk";
  if (s.includes("nemotron") || s.includes("nvidia")) return "nvidia";
  if (s.includes("deepseek")) return "deepseek";
  if (s.includes("mistral")) return "mistral";
  if (s.includes("microsoft") || s.includes("phi-")) return "microsoft";
  if (s.includes("grok") || s.includes("xai")) return "xai";
  return "other";
}
function validOwner(s) {
  return !!s && s.length <= 64 && !/^[.-]/.test(s) && !s.includes("..") && /^[A-Za-z0-9._-]+$/.test(s);
}
function familyIcon(key, owner, fallbackLetter) {
  const m = FAMILY_META[key] || FAMILY_META.other;
  const target = validOwner(m.org) ? m.org : validOwner(owner) ? owner : "";
  const letter = (fallbackLetter || (owner && m.org === "" ? owner[0] : m.letter || "M")).slice(0, 1).toUpperCase();
  const wrap = el("span", "offer-icon");
  wrap.setAttribute("aria-hidden", "true");
  if (!target) {
    wrap.textContent = letter;
    return wrap;
  }
  const img = document.createElement("img");
  img.src = `/api/get/avatar/${encodeURIComponent(target)}`;
  img.alt = "";
  img.loading = "lazy";
  img.decoding = "async";
  img.onerror = () => { wrap.textContent = letter; };
  wrap.append(img);
  return wrap;
}
let hubSelected = "", hubVariant = {};

function drawHubHw() {
  const hw = $("hub-hw");
  if (!hw) return;
  const pills = [];
  const totalBytes = models.reduce((acc, m) => acc + (m.bytes || 0), 0);
  const localCount = models.filter(m => m.ok).length;
  pills.push(el("span", "hw-pill", `${localCount} Ready`));
  if (totalBytes > 0) pills.push(el("span", "hw-pill", size(totalBytes)));
  if (state && state.vram && state.vram.all > 0) {
    const used = Math.max(0, state.vram.all - state.vram.free);
    pills.push(el("span", "hw-pill", `${used.toFixed(1)} / ${Math.round(state.vram.all)} GiB VRAM`));
  } else if (shop && shop.card > 0) {
    pills.push(el("span", "hw-pill", `${Math.round(shop.card)} GiB VRAM`));
  }
  if (state && state.ram && state.ram[1] > 0) {
    pills.push(el("span", "hw-pill", `${Math.round(gib(state.ram[1] - state.ram[0]))} / ${Math.round(gib(state.ram[1]))} GiB RAM`));
  }
  hw.replaceChildren(...pills);
  if ($("local-count")) put($("local-count"), models.length ? `${models.length}` : "");
}

function buildHubGroups() {
  const all = shop && Array.isArray(shop.offers) ? shop.offers : [];
  const map = new Map();
  for (const o of all) {
    const k = "offer:" + (o.project || o.title || o.id);
    if (!map.has(k)) map.set(k, { kind: "offer", key: k, title: o.title, project: o.project || "", family: offerFamily(o), owner: (o.project || "pyroclast").split("/")[0], about: o.about || "", variants: [], verified: true });
    map.get(k).variants.push(o);
  }
  const rank = { good: 0, slow: 1, no: 2 };
  const groups = [...map.values()].map(g => {
    g.variants.sort((a, b) => (rank[a.fit] ?? 3) - (rank[b.fit] ?? 3) || a.bytes - b.bytes);
    g.fit = g.variants[0].fit;
    g.bestBytes = g.variants[0].bytes;
    g.bestBits = g.variants[0].bits;
    g.pictures = g.variants.some(v => /vision|picture/i.test(v.about || ""));
    return g;
  });
  return groups;
}

function drawHubDetail(entry) {
  const at = $("hub-detail");
  if (!at) return;
  if (!entry) {
    at.replaceChildren(el("div", "hub-detail-empty dim", "Select a model on the left to inspect variants and download."));
    return;
  }

  if (entry.kind === "local") {
    const m = entry.model;
    const fam = offerFamily({ id: m.known || m.name, title: m.title, project: m.where });
    const icon = familyIcon(fam, "", m.title); icon.className = "offer-icon lg";
    const head = el("div", "detail-head", icon, el("div", "detail-title-wrap", el("h2", "", m.title), el("span", "dim", `${m.quant || "GGUF"}, Local model`)));
    const tags = el("div", "detail-tags",
      el("span", "detail-tag good", isIt(m) ? (state && state.engine === "ready" ? "Running" : "Loading") : "On this PC"),
      m.bits ? el("span", "detail-tag", `${m.bits}-bit`) : null,
      m.pictures ? el("span", "detail-tag", "Vision") : null,
      el("span", "detail-tag", size(m.bytes))
    );
    const acts = el("div", "detail-action-bar");
    if (m.ok && isIt(m)) {
      if (state.own) acts.append(button("Stop", "", e => act(e.target, () => post("/api/stop"))));
    } else if (m.ok && !foreign()) {
      acts.append(button(running() ? "Switch to it" : "Start", "main", e => act(e.target, async () => { await post("/api/start", { id: m.id }); location.hash = "#status"; })));
    }
    if (m.ok && m.who !== "-") acts.append(button("Settings", "", () => { which = m.id; location.hash = "#settings"; }));
    acts.append(button("Manage folders", "ghost", () => { location.hash = "#models"; }));
    const meta = el("dl", "detail-meta",
      el("div", "", el("dt", "", "Size"), el("dd", "", size(m.bytes))),
      m.wrote ? el("div", "", el("dt", "", "Last speed"), el("dd", "", `${speed(m.wrote)} tok/s`)) : null,
      el("div", "detail-meta-wide", el("dt", "", "Path"), el("dd", "mono-path", m.where))
    );
    const note = !m.ok ? el("p", "off", m.why) : m.say ? el("p", "dim detail-copy", m.say) : null;
    at.replaceChildren(head, tags, acts, note || "", meta);
    return;
  }

  if (entry.kind === "offer") {
    const pickedId = hubVariant[entry.key] && entry.variants.some(v => v.id === hubVariant[entry.key]) ? hubVariant[entry.key] : entry.variants[0].id;
    const o = entry.variants.find(v => v.id === pickedId) || entry.variants[0];
    const planKey = "offer " + o.id, have = here(o), load = coming(o);
    const icon = familyIcon(entry.family, entry.owner); icon.className = "offer-icon lg";
    const sub = el("div", "detail-sub", el("span", "dim", `${entry.owner}, Tested with Pyroclast`), entry.project ? (() => { const a = hugging(entry.project); a.textContent = "HF"; a.className = "detail-ext"; return a; })() : null);
    const head = el("div", "detail-head", icon, el("div", "detail-title-wrap", el("h2", "", entry.title), sub));
    const tags = el("div", "detail-tags",
      el("span", "detail-tag " + (o.fit || ""), o.fit === "good" ? "Recommended" : o.fit === "slow" ? "May be slow" : "Too large"),
      el("span", "detail-tag", "GGUF"),
      o.bits ? el("span", "detail-tag", `${o.bits}-bit`) : null,
      entry.pictures ? el("span", "detail-tag", "Vision") : null
    );
    let quantEl;
    if (entry.variants.length <= 1) {
      quantEl = el("span", "detail-quant-static", `${o.quant} (${size(o.bytes)})`);
    } else {
      const wrap = el("div", "detail-quant-wrap");
      const trig = el("button", "detail-quant-btn");
      trig.type = "button";
      trig.setAttribute("aria-haspopup", "listbox");
      trig.setAttribute("aria-expanded", "false");
      trig.setAttribute("aria-label", "Select quantization");
      trig.append(el("span", "detail-quant-label", `${o.quant} (${size(o.bytes)})`), el("span", "detail-quant-caret"));
      const menu = el("div", "quant-menu");
      menu.setAttribute("role", "listbox");
      menu.setAttribute("aria-label", "Quantizations");
      menu.hidden = true;
      const closeMenu = () => { menu.hidden = true; trig.setAttribute("aria-expanded", "false"); document.removeEventListener("pointerdown", onOut); document.removeEventListener("keydown", onKey); };
      const onOut = e => { if (!wrap.contains(e.target)) closeMenu(); };
      const onKey = e => { if (e.key === "Escape") { closeMenu(); trig.focus(); } };
      for (const v of entry.variants) {
        const picked = v.id === o.id;
        const opt = el("button", "quant-opt" + (picked ? " active" : ""));
        opt.type = "button";
        opt.setAttribute("role", "option");
        opt.setAttribute("aria-selected", `${picked}`);
        opt.append(el("span", "quant-opt-name", v.quant), el("span", "quant-opt-size", size(v.bytes)));
        opt.onclick = () => { closeMenu(); hubVariant[entry.key] = v.id; openPlan = null; drawHubDetail(entry); };
        menu.append(opt);
      }
      trig.onclick = () => {
        if (!menu.hidden) { closeMenu(); return; }
        menu.hidden = false;
        trig.setAttribute("aria-expanded", "true");
        document.addEventListener("pointerdown", onOut);
        document.addEventListener("keydown", onKey);
      };
      wrap.append(trig, menu);
      quantEl = wrap;
    }
    const dlBtn = have
      ? button("Open in On Device", "", () => { if (typeof setModelsTab === "function") setModelsTab("local"); history.replaceState(null, "", "#models"); })
      : load
        ? el("span", "detail-state", "Downloading…")
        : button(`Download ${size(o.bytes)}`, o.fit === "good" ? "main" : "", () => plan(planKey, { offer: o.id }));
    const barRow = el("div", "detail-download-bar", quantEl, dlBtn);
    const about = el("p", "detail-copy", o.about || "");
    const fitNote = !have && o.say ? el("p", o.fit === "no" ? "off detail-fit" : "dim detail-fit", o.say) : null;
    const planEl = boxAt(planKey);
    const base = entry.project ? el("p", "dim detail-base", `Source: ${entry.project}`) : null;
    at.replaceChildren(...[head, tags, barRow, fitNote, about, base, planEl].filter(Boolean));
    return;
  }

  if (entry.kind === "hf") {
    const p = entry.project;
    const fam = p.family || offerFamily({ id: p.id, title: p.id, project: p.id });
    const owner = p.id.includes("/") ? p.id.split("/")[0] : "Hugging Face";
    const icon = familyIcon(fam, owner, p.id.includes("/") ? p.id.split("/")[1] : p.id); icon.className = "offer-icon lg";
    const sub = el("div", "detail-sub", el("span", "dim", `${owner}, Community repo (unverified)`), (() => { const a = hugging(p.id); a.textContent = "Open HF"; a.className = "detail-ext"; return a; })());
    const head = el("div", "detail-head", icon, el("div", "detail-title-wrap", el("h2", "", p.id.includes("/") ? p.id.split("/")[1] : p.id), sub));
    const tags = el("div", "detail-tags",
      el("span", "detail-tag", "Unverified"),
      familyName(p.family) ? el("span", "detail-tag", familyName(p.family)) : null,
      p.downloads != null ? el("span", "detail-tag", `${count(p.downloads)} downloads`) : null,
      p.likes ? el("span", "detail-tag", `${count(p.likes)} likes`) : null
    );
    const content = found && found.opened === p.id ? el("div", "detail-hf-files", ...projectFiles(p)) : el("div", "detail-action-bar", button("Load GGUF variants", "main", () => project(p.id)));
    at.replaceChildren(head, tags, content);
  }
}

function drawShop() {
  if (!shop) return;
  show($("no-curl"), !shop.curl);
  drawHubHw();
  const listEl = $("hub-list"), titleEl = $("hub-list-title"), countEl = $("hub-list-count");
  if (!listEl) return;

  if ($("words") && !$("words").dataset.hubBound) {
    $("words").dataset.hubBound = "1";
    $("words").addEventListener("input", () => drawShop());
  }

  const q = ($("words") ? $("words").value : "").trim().toLowerCase();
  const famSel = $("family") ? $("family").value : "";
  const ordSel = $("order") ? $("order").value : "downloads";

  let groups = buildHubGroups().filter(g => {
    if (famSel && g.family !== famSel) return false;
    if (!q) return true;
    return `${g.title} ${g.project} ${g.about} ${g.variants.map(v => v.quant).join(" ")}`.toLowerCase().includes(q);
  });
  const rank = { good: 0, slow: 1, no: 2 };
  if (ordSel === "lastModified" || ordSel === "createdAt") groups.sort((a, b) => a.bestBytes - b.bestBytes);
  else groups.sort((a, b) => (rank[a.fit] ?? 3) - (rank[b.fit] ?? 3) || a.bestBytes - b.bestBytes);
  let entries = groups;
  if (found && Array.isArray(found.projects)) {
    const hfList = found.projects.filter(inSieve).map(p => ({ kind: "hf", key: "hf:" + p.id, project: p, title: p.id.includes("/") ? p.id.split("/")[1] : p.id }));
    entries = [...entries, ...hfList];
  }
  if (titleEl) put(titleEl, found && found.projects ? "Tested + Hugging Face" : "Tested with Pyroclast");
  if (countEl) put(countEl, `${entries.length}`);

  if (!entries.some(e => e.key === hubSelected)) hubSelected = entries[0] ? entries[0].key : "";

  listEl.replaceChildren(...(entries.length ? entries.map(entry => {
    const active = entry.key === hubSelected;
    if (entry.kind === "offer") {
      const icon = familyIcon(entry.family, entry.owner);
      const anyHave = entry.variants.some(here);
      const rightTop = anyHave ? "Installed" : entry.fit === "good" ? "Fits" : entry.fit === "slow" ? "Slow" : "Large";
      const row = button("", "hub-row" + (active ? " active" : "") + (entry.fit === "no" && !anyHave ? " dim-row" : ""), () => { hubSelected = entry.key; openPlan = null; drawShop(); });
      row.setAttribute("role", "option"); row.setAttribute("aria-selected", `${active}`);
      row.replaceChildren(icon, el("span", "hub-row-main", el("strong", "", entry.title), el("span", "dim", `${entry.owner}, ${entry.variants.length} ${entry.variants.length === 1 ? "variant" : "variants"}`)), el("span", "hub-row-meta", el("span", entry.fit === "good" && !anyHave ? "fit-hi" : "", rightTop), el("span", "dim", size(entry.bestBytes))));
      return row;
    }
    const p = entry.project;
    const owner = p.id.includes("/") ? p.id.split("/")[0] : "HF";
    const icon = familyIcon(p.family || offerFamily({ id: p.id, title: p.id, project: p.id }), owner);
    const row = button("", "hub-row" + (active ? " active" : ""), () => { hubSelected = entry.key; project(p.id); drawShop(); });
    row.setAttribute("role", "option"); row.setAttribute("aria-selected", `${active}`);
    row.replaceChildren(icon, el("span", "hub-row-main", el("strong", "", entry.title), el("span", "dim", `${owner}, unverified`)), el("span", "hub-row-meta", el("span", "dim", p.downloads != null ? count(p.downloads) : "HF"), el("span", "dim", daysAgo(p.changed || p.made))));
    return row;
  }) : [el("p", "dim hub-empty-list", "No tested match. Click Search HF to browse Hugging Face.")]));

  drawHubDetail(entries.find(e => e.key === hubSelected) || null);
}

// ---------------------------------------------------------------- the search and its filters
/// Which bits are wanted (none: all), and whether what is too large for this PC is left out.
const sieve = { bits: new Set(), fits: false };
const passes = (bits, fit) => (!sieve.bits.size || sieve.bits.has(bits)) && !(sieve.fits && fit === "no");
const anySieve = () => sieve.bits.size > 0 || sieve.fits;
/// A project passes if one of its models does; of one that was named by its address nothing is known yet.
const inSieve = p => !anySieve() || !p.bits || (p.bits.length ? p.bits.some(b => passes(...b)) : !sieve.bits.size);
const familyName = f => { const o = f && [...$("family").options].find(o => o.value === f); return o ? o.textContent : null; };
const daysAgo = t => { const d = Math.floor((Date.now() - Date.parse(t)) / 864e5); return !(d >= 0) ? "" : d < 1 ? "today" : d < 2 ? "yesterday" : d < 60 ? `${d} days ago` : d < 730 ? `${Math.round(d / 30.4)} months ago` : `${Math.floor(d / 365)} years ago`; };
const inFolder = p => models.some(m => m.where.split(/[\\/]/).includes(p.id.split("/")[1]));
function drawSieve() {
  const list = found && found.projects || [], there = new Set(sieve.bits);
  for (const p of list) for (const [b] of p.bits || []) there.add(b);
  show($("sieve"), there.size > 0);
  keep($("sieve-bits"), [...there].sort((a, b) => a - b).map(b => [`${b}`, b]), ([, b]) => button(`${b}-bit`, "pill", () => { if (!sieve.bits.delete(b)) sieve.bits.add(b); drawFound(); }), (e, [, b]) => e.setAttribute("aria-pressed", `${sieve.bits.has(b)}`));
  $("sieve-fit").setAttribute("aria-pressed", `${sieve.fits}`);
  show($("sieve-off"), anySieve());
  const n = list.filter(inSieve).length;
  put($("sieve-text"), n === list.length ? `${n} project${n === 1 ? "" : "s"}` : `${n} of ${list.length} projects`);
}
$("sieve-fit").onclick = () => { sieve.fits = !sieve.fits; drawFound(); };
$("sieve-off").onclick = () => { sieve.bits.clear(); sieve.fits = false; drawFound(); };
/// One model of a project: its format, whether it fits, its size, and what can be done.
function choice(p, m) {
  const [mark, cls] = LEVEL[m.fit] || ["", ""], fit = el("span", "fit " + cls, { good: `${mark} fits`, slow: `${mark} slower`, no: `${mark} too large` }[m.fit] || "");
  fit.title = m.say || "";
  return el("div", "choice", el("span", "", m.quant || m.name || m.key), el("span", "dim", m.bits ? `${m.bits}-bit` : ""), fit, el("span", "right", size(m.bytes)),
    models.some(x => x.name === m.name) ? el("span", "dim right", "on this PC") : button("Check", "small", () => plan(`${p.id} ${m.key}`, { project: p.id, key: m.key })));
}
function projectFiles(p) {
  if (found.why) return [el("p", "off", found.why)];
  if (!found.models) return [el("p", "dim", "Reading the list of files ...")];
  if (!found.models.length) return [el("p", "dim", "There are no GGUF models in it.")];
  const some = found.models.filter(m => passes(m.bits, m.fit)), off = found.models.length - some.length;
  return [...some.flatMap(m => [choice(p, m), boxAt(`${p.id} ${m.key}`)].filter(x => x)), off ? el("p", "dim", `${off} more ${off === 1 ? "does" : "do"} not match what you chose above.`) : null].filter(x => x);
}
function drawFound() {
  drawSieve();
  if ($("found")) show($("found"), !!(found && found.error));
  if (found && found.error && $("found")) $("found").replaceChildren(el("p", "off", found.error));
  drawShop();
}
async function project(id) {
  Object.assign(found, { opened: id, models: null, why: "" });
  drawFound();
  if (!id) return;
  const p = found.projects.find(p => p.id === id);
  try { const r = await post("/api/get/project", { project: id, family: p && p.family }); if (found.opened === id) found.models = r.models; } catch (e) { found.why = e.message; }
  drawFound();
}
$("search").onsubmit = async e => {
  e.preventDefault();
  const mine = found = { order: $("order").value };
  drawFound();
  try { mine.projects = (await post("/api/get/search", { family: $("family").value, text: $("words").value, order: mine.order })).projects; if (mine.projects.length === 1) project(mine.projects[0].id); } catch (x) { mine.error = x instanceof TypeError ? GONE : x.message; }
  if (found === mine) drawFound();
};
// nothing is asked on the internet before the first search; after it, another family or order is a search of its own
for (const s of ["family", "order"]) $(s).onchange = () => { if (found) $("search").requestSubmit(); };

// ---------------------------------------------------------------- the first start
/// The model to begin with: the first that fits well, by the size of the card, or else the first that runs at all.
function advice() {
  const small = shop.card > 0 && shop.card < 19;
  const order = small ? ["qwen4-3bit", "muse-3bit", "qwen4-4bit"] : ["qwen4-4bit", "muse-int4", "qwen4-3bit", "muse-3bit"];
  const by = level => order.map(id => (shop.offers || []).find(o => o.id === id)).find(o => o && o.fit === level);
  return by("good") || by("slow");
}
let checked = null; // what the setup check found
function drawSteps() {
  if (page !== "setup" || !shop) return;
  const can = models.filter(m => m.ok), step = (n, done, title, ...rest) => el("li", done ? "done" : "", el("span", "step-num", `${n}`), el("div", "", el("strong", "", title), ...rest.filter(x => x)));
  const bad = checked && checked.filter(c => c.state === "problem"), o = advice();
  const one = step(1, bad && !bad.length, "Your PC", el("p", "dim", !checked ? "Checking ..." : bad.length ? `${bad.map(c => c.name).join(", ")}: see below what to do.` : "Everything that Pyroclast needs is there."));
  const two = step(2, can.length > 0, "A model", can.length ? el("p", "dim", can.length === 1 ? "One model is on this PC." : `${can.length} models are on this PC.`)
    : jobs.length ? el("div", "jobs") : o ? el("div", "", el("p", "dim", "This one suits your PC:"), offer(o, "step " + o.id)) : el("p", "off", "None of the models that Pyroclast knows fits this PC."),
    can.length || jobs.length ? null : (() => { const a = el("a", "", "Look for another one"); a.href = "#get"; return el("p", "", a); })());
  const ready = state && state.engine === "ready", m = can.find(m => jobs.some(j => j.model === m.id)) || can[0];
  const three = step(3, ready, "Start it",
    ready ? el("p", "dim", `${nameNow()} is running.`)
    : running() ? el("p", "dim", "It is loading.")
    : m ? el("div", "step-start", el("p", "dim step-model", plain(m)), el("p", "buttons", button("Start model", "main small", e => act(e.target, async () => { await post("/api/start", { id: m.id }); location.hash = "#status"; })), can.length > 1 ? button("Choose another", "small ghost", () => { location.hash = "#models"; }) : null))
    : el("p", "dim", "As soon as a model is there."));
  $("steps").replaceChildren(one, two, three);
  drawJobs();
}
// Without a model there is nothing to see on the first page: begin with the steps.
(async () => {
  if (location.hash) return;
  do { await loadModels(); clearTimeout(waiting); if (scanning || !state) await new Promise(r => setTimeout(r, 200)); } while (scanning || !state);
  if (!models.some(m => m.ok) && !location.hash && state.engine === "none") location.hash = "#setup";
})();

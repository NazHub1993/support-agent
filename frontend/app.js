const log = document.getElementById("log");
const welcome = document.getElementById("welcome");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");

let sessionId = newSession();
let busy = false;

function newSession() {
  return (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));
}

/* ---------- theme ---------- */
const root = document.documentElement;
const saved = (() => { try { return localStorage.getItem("theme"); } catch { return null; } })();
root.dataset.theme = saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
document.getElementById("theme").addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
});

/* ---------- helpers ---------- */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function scrollDown() { log.scrollTop = log.scrollHeight; }

function addUser(text) {
  welcome.hidden = true;
  const msg = el("div", "msg user");
  msg.append(el("div", "bubble", text));
  log.append(msg);
  scrollDown();
}

function addBot({ text, sources = [], meta = "", cls = "" }) {
  const msg = el("div", `msg bot ${cls}`);
  msg.append(el("div", "bubble", text));
  if (sources.length) {
    const row = el("div", "sources");
    row.append(el("span", "label", "Sources"));
    sources.forEach((s) => row.append(el("span", "src", s)));
    msg.append(row);
  }
  if (meta) msg.append(el("div", "meta", meta));
  log.append(msg);
  scrollDown();
}

function setBusy(state) {
  busy = state;
  sendBtn.disabled = state;
  input.disabled = state;
  if (!state) input.focus();
}

/* ---------- progress steps ---------- */
function createSteps() {
  const box = el("div", "steps");
  log.append(box);
  let active = null;
  return {
    add(label) {
      if (active) active.className = "step done";
      active = el("div", "step active", label);
      box.append(active);
      scrollDown();
    },
    remove() { box.remove(); },
  };
}

/* ---------- SSE over fetch (POST) ---------- */
async function stream(url, payload, handlers) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = "Request failed.";
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      let event = "message", data = "";
      raw.split("\n").forEach((line) => {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      });
      if (data && handlers[event]) handlers[event](JSON.parse(data));
    }
  }
}

function runTurn(url, payload) {
  const steps = createSteps();
  setBusy(true);
  return stream(url, payload, {
    step: (d) => steps.add(d.label),
    answer: (d) => {
      steps.remove();
      const isTicket = /ticket\s*#?\s*\w+/i.test(d.answer) && d.sources.length === 0 && /team|reach|contact/i.test(d.answer);
      const meta = d.retries ? `Needed ${d.retries} retr${d.retries === 1 ? "y" : "ies"} to find an answer` : "";
      addBot({ text: d.answer, sources: d.sources, meta, cls: isTicket ? "ticket" : "" });
    },
    needs_phone: (d) => { steps.remove(); showPhoneCard(d.prompt); },
    error: (d) => { steps.remove(); addBot({ text: d.message, cls: "error" }); },
  })
    .catch((err) => { steps.remove(); addBot({ text: err.message, cls: "error" }); })
    .finally(() => { if (!document.querySelector(".card")) setBusy(false); });
}

/* ---------- phone capture (graph interrupt) ---------- */
function showPhoneCard(prompt) {
  const card = el("div", "card");
  card.append(el("p", "", prompt.replace(/\s*\(or type 'skip'\):?$/, "")));
  const row = el("div", "row");
  const phone = el("input");
  phone.type = "tel";
  phone.placeholder = "+1 555 123 4567";
  phone.setAttribute("aria-label", "Phone number");
  const submit = el("button", "btn", "Send number");
  submit.type = "button";
  const skip = el("button", "btn secondary", "Skip");
  skip.type = "button";
  row.append(phone, submit, skip);
  card.append(row, el("p", "hint", "Optional. Used only to create your support ticket."));
  log.append(card);
  scrollDown();
  phone.focus();

  const finish = (value) => {
    card.remove();
    addUser(value === "skip" ? "Skip" : value);
    setBusy(true);
    runTurn("/api/chat/resume", { session_id: sessionId, phone: value });
  };
  submit.addEventListener("click", () => finish(phone.value.trim() || "skip"));
  skip.addEventListener("click", () => finish("skip"));
  phone.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit.click(); } });
}

/* ---------- send ---------- */
function send(text) {
  text = text.trim();
  if (!text || busy) return;
  addUser(text);
  input.value = "";
  autosize();
  runTurn("/api/chat", { session_id: sessionId, message: text });
}

form.addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input.value); }
});
function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 140) + "px"; }
input.addEventListener("input", autosize);

document.getElementById("chips").addEventListener("click", (e) => {
  if (e.target.tagName === "BUTTON") send(e.target.textContent);
});

document.getElementById("new-chat").addEventListener("click", () => {
  if (busy) return;
  sessionId = newSession();
  log.querySelectorAll(".msg, .card, .steps").forEach((n) => n.remove());
  welcome.hidden = false;
  input.focus();
});

input.focus();

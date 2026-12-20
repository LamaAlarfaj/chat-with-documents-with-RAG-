// All state lives in memory, so refreshing the page clears the files and chat.
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

const files = new Map();
let sessionPromise = null;
let sessionId = null;
let uploading = 0;
let controller = null;

/* ---------- Session ---------- */
function ensureSession() {
  sessionPromise ??= fetch("/api/session", { method: "POST" })
    .then(async (r) => {
      if (!r.ok) throw new Error(await detail(r));
      return (sessionId = (await r.json()).id);
    })
    .catch((e) => { sessionPromise = null; throw e; });
  return sessionPromise;
}

async function detail(r) {
  try {
    const d = (await r.json()).detail;
    if (typeof d === "string") return d;
  } catch {}
  return "Something went wrong. Try again.";
}

async function api(path, options = {}) {
  const id = await ensureSession();
  let r;
  try {
    r = await fetch(path, { ...options, headers: { ...options.headers, "X-Session-Id": id } });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("Can't reach the server. Check your connection and try again.");
  }
  if (r.ok) return r;
  if (r.status === 410 && id === sessionId) {
    sessionPromise = sessionId = null;
    files.clear();
    renderFiles();
  }
  throw new Error(await detail(r));
}

// Delete the files from the server as soon as the page is refreshed or closed
addEventListener("pagehide", () => {
  if (sessionId) fetch("/api/session", { method: "DELETE", headers: { "X-Session-Id": sessionId }, keepalive: true });
});
addEventListener("pageshow", (e) => { if (e.persisted) location.reload(); });

/* ---------- Navigation and theme ---------- */
function route() {
  const onFiles = location.hash === "#files";
  $("files").hidden = !onFiles;
  $("chat").hidden = onFiles;
  $("nav-files").toggleAttribute("aria-current", false);
  for (const [btn, active] of [[$("nav-files"), onFiles], [$("nav-chat"), !onFiles]]) {
    active ? btn.setAttribute("aria-current", "page") : btn.removeAttribute("aria-current");
  }
}
$("nav-chat").onclick = () => { location.hash = ""; };
$("nav-files").onclick = () => { location.hash = "files"; };
addEventListener("hashchange", route);

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
  $("theme").setAttribute("aria-label", label);
  $("theme").title = label;
}
let saved = null;
try { saved = localStorage.getItem("theme"); } catch {}
setTheme(saved === "light" ? "light" : "dark");
$("theme").onclick = () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(next);
  try { localStorage.setItem("theme", next); } catch {}
};

/* ---------- File list ---------- */
function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function renderFiles() {
  $("file-list").replaceChildren(...[...files.values()].map((f) => {
    const li = el("li");
    const name = el("bdi", "", f.name);
    name.title = f.name;
    const pages = f.pages == null ? "Text file" : f.pages === 1 ? "1 page" : `${f.pages} pages`;
    const del = el("button", "icon-btn");
    del.type = "button";
    del.title = "Delete";
    del.setAttribute("aria-label", `Delete ${f.name}`);
    del.innerHTML = '<svg viewBox="0 0 24 24"><path d="M4.5 6.5h15M9.5 6.5V4.8c0-.7.6-1.3 1.3-1.3h2.4c.7 0 1.3.6 1.3 1.3v1.7M6.5 6.5l.8 12.2a1.9 1.9 0 0 0 1.9 1.8h5.6a1.9 1.9 0 0 0 1.9-1.8l.8-12.2M10.2 10.5v6M13.8 10.5v6"/></svg>';
    del.onclick = async () => {
      del.disabled = true;
      try {
        await api(`/api/files/${f.id}`, { method: "DELETE" });
        files.delete(f.id);
        renderFiles();
      } catch (e) {
        del.disabled = false;
        li.querySelector(".error")?.remove();
        li.append(el("p", "error", e.message));
      }
    };
    li.append(name, el("span", "", pages), el("span", "", formatSize(f.size)), del);
    return li;
  }));
  $("files-empty").hidden = files.size > 0;
}

/* ---------- Upload ---------- */
const dialog = $("upload");
function openUpload() {
  if (!uploading) $("queue").replaceChildren();
  updateDone();
  if (!dialog.open) dialog.showModal();
}
function updateDone() {
  $("upload-done").hidden = uploading > 0 || !$("queue").querySelector(".ready");
}
$("attach").onclick = openUpload;
$("files-upload").onclick = openUpload;
$("upload-close").onclick = () => dialog.close();
$("upload-done").onclick = () => { dialog.close(); location.hash = ""; route(); $("question").focus(); };
dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); };

async function uploadOne(file, language) {
  const li = el("li");
  const name = el("bdi", "", file.name);
  const state = el("span", "", "Processing…");
  li.append(name, state);
  $("queue").append(li);
  const fail = (message) => { state.textContent = message; state.className = "error"; };

  if (!/\.(pdf|txt)$/i.test(file.name)) return fail("Only PDF and TXT files are supported.");
  if (file.size > 20 * 1024 ** 2) return fail("This file is larger than 20 MB.");

  uploading++;
  updateDone();
  try {
    const body = new FormData();
    body.append("file", file);
    body.append("language", language);
    const info = await (await api("/api/files", { method: "POST", body })).json();
    for (const f of files.values()) {
      if (f.name === info.name && f.language === info.language) files.delete(f.id); // Replaced by the new upload
    }
    files.set(info.id, info);
    renderFiles();
    state.textContent = "Ready";
    li.classList.add("ready");
  } catch (e) {
    fail(e.message);
  } finally {
    uploading--;
    updateDone();
  }
}

async function uploadAll(list, language) {
  for (const f of [...list]) await uploadOne(f, language); // One at a time to keep server load low
}

for (const drop of document.querySelectorAll(".drop")) {
  const input = drop.querySelector("input");
  input.onchange = () => { uploadAll(input.files, drop.dataset.language); input.value = ""; };
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    uploadAll(e.dataTransfer.files, drop.dataset.language);
  };
}
// Stop the browser from opening files dropped outside the two boxes
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => e.preventDefault());

/* ---------- Chat ---------- */
const input = $("question");
const thread = $("thread");

function refreshComposer() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
  const busy = controller !== null;
  $("composer").classList.toggle("busy", busy);
  $("send").hidden = !busy && !input.value.trim();
  $("send").setAttribute("aria-label", busy ? "Stop" : "Send");
}
input.oninput = refreshComposer;
input.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) ask();
  }
};
$("composer").onsubmit = (e) => {
  e.preventDefault();
  controller ? controller.abort() : ask();
};

function renderMarkdown(node, text) {
  node.innerHTML = DOMPurify.sanitize(marked.parse(text, { breaks: true }), {
    FORBID_TAGS: ["img", "style", "form", "input", "button", "svg", "math"],
    FORBID_ATTR: ["style", "class", "id"],
  });
  for (const block of node.querySelectorAll("p, h1, h2, h3, h4, td, th")) block.dir = "auto";
  for (const list of node.querySelectorAll("ul, ol")) {
    const first = list.textContent.match(/[A-Za-z\u0600-\u06FF]/);
    if (first) list.dir = first[0] > "z" ? "rtl" : "ltr";
  }
}

const nearBottom = () => thread.scrollHeight - thread.scrollTop - thread.clientHeight < 90;

async function ask() {
  const question = input.value.trim();
  if (!question) return;
  if (!files.size) return openUpload(); // Keeps the typed question

  $("hero").hidden = true;
  thread.hidden = false;
  $("chat").classList.add("chatting");
  input.value = "";
  controller = new AbortController();
  refreshComposer();

  const q = el("div", "q", question);
  q.dir = "auto";
  const row = el("div", "a working");
  const badge = el("img", "badge");
  badge.src = "/static/folder.png";
  badge.alt = "";
  const body = el("div");
  const status = el("p", "status", "Searching your documents");
  const answer = el("div", "answer");
  answer.dir = /[\u0600-\u06FF]/.test(question) ? "rtl" : "ltr";
  body.append(status, answer);
  row.append(badge, body);
  thread.append(q, row);
  thread.scrollTop = thread.scrollHeight;

  let text = "";
  let finished = false;
  const handle = (ev) => {
    const stick = nearBottom();
    if (ev.type === "status") status.textContent = ev.text;
    if (ev.type === "token") {
      status.remove();
      text += ev.text;
      renderMarkdown(answer, text);
    }
    if (ev.type === "error") throw new Error(ev.text);
    if (ev.type === "done") {
      finished = true;
      if (ev.sources.length) {
        const list = el("ul", "sources");
        list.dir = answer.dir;
        list.setAttribute("aria-label", "Sources");
        for (const s of ev.sources) {
          const li = el("li");
          const name = el("bdi", "", s.name);
          name.title = s.name;
          li.append(name);
          if (s.page) li.append(el("span", "", answer.dir === "rtl" ? `صفحة ${s.page}` : `Page ${s.page}`));
          list.append(li);
        }
        body.append(list);
      }
    }
    if (stick) thread.scrollTop = thread.scrollHeight;
  };

  try {
    const r = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) if (line) handle(JSON.parse(line));
    }
    if (!finished) throw new Error("The answer was cut off. Try again.");
  } catch (e) {
    status.remove();
    const stopped = e.name === "AbortError";
    body.append(el("p", stopped ? "status" : "error", stopped ? "Stopped" : e.message));
    if (!stopped && !text && !input.value) input.value = question;
    thread.scrollTop = thread.scrollHeight;
  } finally {
    row.classList.remove("working");
    controller = null;
    refreshComposer();
  }
}

route();
renderFiles();
refreshComposer();

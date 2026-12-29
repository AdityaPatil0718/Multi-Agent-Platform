import * as api from "./api.js";
import { el, renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const MAX_STEPS = 5;

const state = {
  sessionId: null,
  sessions: [],
  documents: [],    // files attached in this chat: {id, name}
  busy: false,      // a request is running: block sending and switching sessions
  approval: null,   // tool call waiting for a human
  steps: [],        // activity bar labels for the current turn
};

// ---------- rendering ----------

function scrollToEnd() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

function addMessage(role, content) {
  $("messages").querySelector(".empty")?.remove();
  const node = el("div", { className: `message ${role}` });
  setContent(node, role, content);
  $("messages").append(node);
  scrollToEnd();
  return node;
}

function setContent(node, role, content) {
  if (role === "user") node.textContent = content;
  else node.replaceChildren(renderMarkdown(content));
}

function showError(message) {
  $("messages").append(el("div", { className: "notice error", role: "alert" }, message));
  scrollToEnd();
}

function showEmpty() {
  $("messages").replaceChildren(el("p", { className: "empty" },
    "Ask a question, or attach a PDF, TXT or MD file and ask about it."));
}

function updateControls() {
  const blocked = state.busy || state.approval !== null;
  $("send").disabled = blocked || !$("input").value.trim();
  $("input").disabled = blocked;
  $("input").placeholder = state.approval
    ? "Approve or reject the pending action first…"
    : "Type a message…";
  $("agent").disabled = blocked;
  $("attach").disabled = state.busy;
  $("new-chat").disabled = state.busy;
  for (const button of $("session-list").querySelectorAll("button")) button.disabled = state.busy;
  for (const button of $("messages").querySelectorAll(".approval button")) button.disabled = state.busy;
}

function setBusy(busy) {
  state.busy = busy;
  updateControls();
}

function renderSessions() {
  const items = state.sessions.map((session) => {
    const button = el("button", {
      type: "button",
      textContent: session.task || "Untitled",
      title: session.task,
      className: session.session_id === state.sessionId ? "active" : "",
      disabled: state.busy,
    });
    button.addEventListener("click", () => openSession(session.session_id));
    return el("li", {}, button);
  });
  if (!items.length) items.push(el("li", { className: "muted" }, "No sessions yet."));
  $("session-list").replaceChildren(...items);
}

function addStep(label) {
  if (!state.steps.includes(label)) state.steps.push(label);
  // Plain chat only ever reports "Done", which is not worth showing.
  const hidden = state.steps.length === 1 && state.steps[0] === "Done";
  $("activity").hidden = hidden || !state.steps.length;
  const shown = state.steps.slice(-MAX_STEPS);
  $("activity").textContent = (state.steps.length > shown.length ? "… › " : "") + shown.join(" › ");
}

function resetSteps() {
  state.steps = [];
  $("activity").hidden = true;
}

function stepLabel(event) {
  const agent = String(event.agent || "agent");
  switch (event.event) {
    case "agent_started":
      return agent === "coordinator" ? "Planning" : `${agent[0].toUpperCase()}${agent.slice(1)} agent`;
    case "approval_required": return `Approval needed: ${event.tool}`;
    case "approval_resolved": return event.approved ? "Approved" : "Rejected";
    case "tool_called": return `Running ${event.tool}`;
    case "tool_result": return `${event.tool} finished`;
    case "error": return "Error";
    case "done": return "Done";
    default: return null;
  }
}

// ---------- approvals ----------

function clearApproval() {
  state.approval = null;
  $("messages").querySelector(".approval")?.remove();
  updateControls();
}

function showApproval(approval) {
  clearApproval();
  state.approval = approval;
  const original = JSON.stringify(approval.arguments ?? {}, null, 2);
  const args = el("textarea", {
    value: original,
    rows: Math.min(original.split("\n").length + 1, 14),
    spellcheck: false,
    ariaLabel: "Tool arguments",
  });
  const invalid = el("p", { className: "error-text" });
  const approve = el("button", { type: "button", className: "primary" }, "Approve");
  const reject = el("button", { type: "button" }, "Reject");

  approve.addEventListener("click", () => {
    let edited;
    if (args.value !== original) {
      try {
        edited = JSON.parse(args.value);
      } catch {
        edited = null;
      }
      if (!edited || typeof edited !== "object" || Array.isArray(edited)) {
        invalid.textContent = "Arguments must be a valid JSON object.";
        return;
      }
    }
    invalid.textContent = "";
    runTurn(api.decide(approval.approval_id, true, edited));
  });
  reject.addEventListener("click", () => runTurn(api.decide(approval.approval_id, false)));

  $("messages").append(el("div", { className: "approval" },
    el("h3", {}, `Approval required: ${approval.tool} (${approval.agent})`),
    el("p", {}, "Nothing runs until you approve. You can edit the arguments first."),
    args, invalid,
    el("div", { className: "row" }, approve, reject)));
  updateControls();
  scrollToEnd();
}

// ---------- streaming ----------

// Show one streamed turn: a chat reply or the result of an approval decision.
async function runTurn(events) {
  setBusy(true);
  let text = "";
  let pending = false;
  const bubble = addMessage("assistant", "");
  bubble.textContent = "Working…";
  bubble.classList.add("typing");

  const paint = () => {
    pending = false;
    if (!text) return;
    bubble.classList.remove("typing");
    setContent(bubble, "assistant", text);
    scrollToEnd();
  };

  try {
    for await (const event of events) {
      if (event.event === "token") {
        text += event.content || "";
        // Re-render at most once per frame, however fast tokens arrive.
        if (!pending) { pending = true; requestAnimationFrame(paint); }
        continue;
      }
      const label = stepLabel(event);
      if (label) addStep(label);
      if (event.event === "done" && !text) text = event.answer || "";
      else if (event.event === "error") showError(event.message || "Something went wrong.");
      else if (event.event === "approval_required") showApproval(event);
      else if (event.event === "approval_resolved") clearApproval();
    }
  } catch (error) {
    showError(error.message);
    // 409: already decided elsewhere, so the card is stale.
    if (error.status === 409) clearApproval();
  } finally {
    paint();
    if (!text) bubble.remove();
    setBusy(false);
    $("input").focus();
    refreshSessions();
  }
}

async function send() {
  const task = $("input").value.trim();
  if (!task || state.busy || state.approval) return;
  setBusy(true);
  resetSteps();
  try {
    if (!state.sessionId) {
      state.sessionId = (await api.createSession(task)).session_id;
      history.replaceState(null, "", `#${state.sessionId}`);
    }
  } catch (error) {
    showError(error.message);
    setBusy(false);
    return;
  }
  $("input").value = "";
  resizeInput();
  addMessage("user", task);
  const documentIds = state.documents.map((doc) => doc.id);
  await runTurn(api.chat(task, state.sessionId, $("agent").value, documentIds));
}

// ---------- sessions and documents ----------

async function refreshSessions() {
  if (!api.auth.token) return;
  try {
    state.sessions = await api.listSessions();
    renderSessions();
  } catch (error) {
    $("session-list").replaceChildren(el("li", { className: "error-text" }, error.message));
  }
}

async function openSession(sessionId) {
  if (state.busy) return;
  state.sessionId = sessionId;
  history.replaceState(null, "", sessionId ? `#${sessionId}` : location.pathname);
  state.approval = null;
  state.documents = [];
  renderAttached();
  resetSteps();
  renderSessions();
  if (!sessionId) {
    showEmpty();
    updateControls();
    $("input").focus();
    return;
  }
  $("messages").replaceChildren(el("p", { className: "empty" }, "Loading conversation…"));
  setBusy(true);
  try {
    const [messages, approvals] = await Promise.all([
      api.getMessages(sessionId),
      api.getApprovals(sessionId),
    ]);
    $("messages").replaceChildren();
    for (const message of messages) addMessage(message.role, message.content);
    // A reload must not lose a tool call that is still waiting for a human.
    if (approvals.length) showApproval(approvals.at(-1));
  } catch (error) {
    $("messages").replaceChildren();
    showError(error.message);
    state.sessionId = null;
    history.replaceState(null, "", location.pathname);
  } finally {
    setBusy(false);
  }
}

async function refreshDocuments() {
  try {
    const documents = await api.listDocuments();
    const items = documents.map((doc) => el("li", {}, doc.doc_id));
    if (!items.length) items.push(el("li", { className: "muted" }, "None uploaded."));
    $("document-list").replaceChildren(...items);
  } catch (error) {
    $("document-list").replaceChildren(el("li", { className: "error-text" }, error.message));
  }
}

function renderAttached() {
  const names = state.documents.map((doc) => doc.name).join(", ");
  $("attached").textContent = names ? `Attached: ${names}` : "";
  $("attached").hidden = !names;
}

async function upload(files) {
  setBusy(true);
  $("attach").textContent = "Uploading…";
  try {
    for (const file of files) {
      const doc = await api.uploadDocument(file);
      state.documents = state.documents.filter((d) => d.id !== doc.doc_id);
      state.documents.push({ id: doc.doc_id, name: doc.filename });
      renderAttached();
      const size = doc.pages != null ? `${doc.pages} page(s)` : `${doc.words.toLocaleString()} words`;
      addMessage("assistant",
        `**${doc.filename}** was added to the knowledge base (${size}). Ask about it, for example "summarize it".`);
    }
  } catch (error) {
    showError(error.message);
  } finally {
    $("attach").textContent = "Attach";
    $("file-input").value = "";
    setBusy(false);
    refreshDocuments();
  }
}

// ---------- sign in / out ----------

function showLogin() {
  state.sessionId = null;
  state.approval = null;
  state.busy = false;
  state.documents = [];
  renderAttached();
  $("app").hidden = true;
  $("login").hidden = false;
  $("username").value = api.auth.username;
  $("username").focus();
}

async function showApp() {
  $("login").hidden = true;
  $("app").hidden = false;
  $("who").textContent = api.auth.username;
  const linked = location.hash.slice(1);
  showEmpty();
  updateControls();
  api.health()
    .then(() => $("health").classList.add("ok"))
    .catch(() => $("health").classList.remove("ok"));
  try {
    const agents = await api.listAgents();
    $("agent").replaceChildren(
      el("option", { value: "" }, "Auto"),
      ...agents.map((a) => el("option", { value: a.name, title: a.description }, a.name)));
  } catch (error) {
    if (!api.auth.token) return;
    showError(error.message);
  }
  refreshDocuments();
  await refreshSessions();
  if (linked) await openSession(linked);
}

function resizeInput() {
  const input = $("input");
  input.style.height = "auto";
  // scrollHeight excludes the border; without it a scrollbar always shows.
  const border = input.offsetHeight - input.clientHeight;
  input.style.height = `${input.scrollHeight + border}px`;
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const username = $("username").value.trim();
  if (!username) return;
  $("login-error").textContent = "";
  $("login-button").disabled = true;
  try {
    await api.login(username);
    await showApp();
  } catch (error) {
    $("login-error").textContent = error.message;
  } finally {
    $("login-button").disabled = false;
  }
});

$("logout").addEventListener("click", () => {
  api.auth.clear();
  history.replaceState(null, "", location.pathname);
  showLogin();
});
$("new-chat").addEventListener("click", () => openSession(null));
$("composer").addEventListener("submit", (event) => { event.preventDefault(); send(); });
$("input").addEventListener("input", () => { resizeInput(); updateControls(); });
$("input").addEventListener("keydown", (event) => {
  // Enter sends, Shift+Enter adds a line. isComposing: don't break IME input.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send();
  }
});
$("attach").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (event) => upload([...event.target.files]));

api.setUnauthorizedHandler(showLogin);
if (api.auth.token) showApp();
else showLogin();

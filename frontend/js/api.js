// Every call to the backend goes through this file.
const API_BASE = "/api";
const TOKEN_KEY = "token";
const USER_KEY = "username";

export const auth = {
  get token() { return localStorage.getItem(TOKEN_KEY); },
  get username() { return localStorage.getItem(USER_KEY) || ""; },
  clear() { localStorage.removeItem(TOKEN_KEY); },
};

let onUnauthorized = () => {};
export function setUnauthorizedHandler(handler) { onUnauthorized = handler; }

async function request(path, { method = "GET", body, fallback = "Request failed" } = {}) {
  const headers = {};
  if (auth.token) headers.Authorization = `Bearer ${auth.token}`;
  // FormData must set its own Content-Type (multipart boundary).
  if (body && !(body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(path, { method, headers, body });
  } catch {
    throw new Error("Cannot reach the API server. Is it running?");
  }
  if (response.ok) return response;

  if (response.status === 401) {
    auth.clear();
    onUnauthorized();
    throw new Error("Session expired. Please sign in again.");
  }
  let detail;
  try { ({ detail } = await response.json()); } catch { /* not JSON */ }
  const error = new Error(typeof detail === "string" ? detail : `${fallback} (${response.status})`);
  error.status = response.status;
  throw error;
}

const json = async (path, options) => (await request(API_BASE + path, options)).json();
const id = encodeURIComponent;

export async function login(username) {
  const data = await json("/auth/token", { method: "POST", body: { username }, fallback: "Sign in failed" });
  localStorage.setItem(TOKEN_KEY, data.access_token);
  localStorage.setItem(USER_KEY, username);
}

export const health = async () => (await request("/health")).json();
export const listAgents = async () => (await json("/agents")).agents;
export const listSessions = async () => (await json("/sessions")).sessions;
export const createSession = (task) => json("/sessions", { method: "POST", body: { task } });
export const getMessages = async (sid) => (await json(`/sessions/${id(sid)}/messages`)).messages;
export const getApprovals = async (sid) => (await json(`/sessions/${id(sid)}/approvals`)).approvals;
export const listDocuments = async () => (await json("/documents")).documents;

export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return json("/documents", { method: "POST", body: form, fallback: "Upload failed" });
}

// POST and yield the server-sent events of the response.
async function* stream(path, body) {
  const response = await request(API_BASE + path, { method: "POST", body });
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    buffer += done ? decoder.decode() + "\n" : decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop();
    for (const line of lines) {
      const payload = line.startsWith("data:") ? line.slice(5).trim() : "";
      if (payload) yield JSON.parse(payload);
    }
    if (done) return;
  }
}

export function chat(task, sessionId, agent, documentIds) {
  const body = { task, session_id: sessionId, document_ids: documentIds };
  if (agent) body.selected_agents = [agent];
  return stream("/chat", body);
}

export function decide(approvalId, approved, args) {
  const body = { approved };
  if (approved && args) body.arguments = args;
  return stream(`/approvals/${id(approvalId)}`, body);
}

let onUnauthorized = null;
export function setUnauthorizedHandler(fn) { onUnauthorized = fn; }
export async function request(path, options = {}) {
  const response = await fetch("/api" + path, {
    ...options, headers: {"X-Workspace-Request":"1", ...options.headers}
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && !path.startsWith("/auth/")) onUnauthorized?.();
    const err = new Error(typeof result.detail === "string" ? result.detail : "The workspace could not complete this request.");
    err.status = response.status;
    err.data = result;
    throw err;
  }
  return result;
}
export function post(path, body) {
  return request(path, {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
}
export function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
export const $ = id => document.getElementById(id);

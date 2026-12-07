import assert from "node:assert/strict";
import test from "node:test";
import { onProvider } from "../middleware.js";
import { chatHistory, smallRule, context } from "./fixtures.mjs";

test("matches the actual supplier, not the model name the client asked for", () => {
  const body = chatHistory(4);
  body.model = "limited/model";
  assert.equal(onProvider(body, context("unlimited")), undefined);
  body.model = "some-alias";
  const result = onProvider(body, context("limited"));
  assert.equal(result.messages.filter(item => item.role === "assistant").length, 1);
});

test("no rules, a disabled plugin, and a disabled supplier all leave requests alone", () => {
  const body = chatHistory(4);
  assert.equal(onProvider(body, context("limited", [])), undefined);
  const disabled = context();
  disabled.options.enabled = false;
  assert.equal(onProvider(body, disabled), undefined);
  assert.equal(onProvider(body, context("limited", [{ ...smallRule, enabled: false }])), undefined);
  assert.equal(onProvider(body, { protocol: "chat", options: context().options, state: {} }), undefined);
});

test("invalid rules and requests below the threshold pass through", () => {
  assert.equal(onProvider(chatHistory(3), context()), undefined);
  assert.equal(onProvider(chatHistory(4), context("limited", [{ ...smallRule, threshold: 0 }])), undefined);
});

test("archive leaves computer-use screenshot history unchanged", () => {
  const body = { model: "model", input: [
    { role: "user", content: "Inspect the screen." },
    { type: "computer_call", id: "call-item", call_id: "computer-1", status: "completed",
      action: { type: "screenshot" }, pending_safety_checks: [] },
    { type: "computer_call_output", call_id: "computer-1", output: {
      type: "computer_screenshot", image_url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aRZcAAAAASUVORK5CYII="
    } },
    { role: "assistant", content: "Screen inspected." },
    { role: "user", content: "Continue." },
    { role: "assistant", content: "Done." },
    { role: "user", content: "Next step." }
  ] };
  const original = structuredClone(body);
  const ctx = context("limited", [{ ...smallRule, threshold: 3 }], "responses");
  assert.equal(onProvider(body, ctx), undefined);
  assert.deepEqual(body, original);
});

test("fallback to another supplier does not inherit a previous supplier's changes", () => {
  const body = chatHistory(4);
  const original = structuredClone(body);
  const ctx = context();
  const compacted = onProvider(body, ctx);
  assert.equal(compacted.messages.filter(item => item.role === "assistant").length, 1);
  ctx.provider.id = "unlimited";
  assert.equal(onProvider(body, ctx), undefined);
  assert.deepEqual(body, original);
  ctx.provider.id = "limited";
  assert.deepEqual(onProvider(body, ctx), compacted);
});

test("detaches full-history Responses from server continuation references", () => {
  const body = { model: "group", input: chatHistory(4).messages.slice(1),
    previous_response_id: "resp_old", conversation: { id: "conv_old" },
    session_id: "session-original", metadata: { session_id: "meta-original", billing_tag: "keep" } };
  const result = onProvider(body, context("limited", [smallRule], "responses"));
  assert.equal(result.previous_response_id, undefined);
  assert.equal(result.conversation, undefined);
  assert.notEqual(result.session_id, "session-original");
  assert.notEqual(result.metadata.session_id, "meta-original");
  assert.equal(result.metadata.billing_tag, "keep");
  assert.equal(body.previous_response_id, "resp_old");
});

test("session ids stay stable in a generation and change at the next cut", () => {
  const original = { session_id: "original", metadata: { session_id: "original-meta" } };
  const first = onProvider({ ...chatHistory(4), ...original }, context());
  const next = onProvider({ ...chatHistory(5), ...original }, context());
  const second = onProvider({ ...chatHistory(7), ...original }, context());
  assert.match(first.session_id, /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/);
  assert.equal(first.session_id, next.session_id);
  assert.notEqual(first.session_id, second.session_id);
  assert.notEqual(first.session_id, onProvider({ ...chatHistory(4), session_id: "another" }, context()).session_id);
});

test("Anthropic user metadata keeps device and account identity while replacing its session", () => {
  const body = { ...chatHistory(4), metadata: {
    user_id: JSON.stringify({ device_id: "device", account_uuid: "account", session_id: "session" }),
    user_tag: "not a session",
  } };
  const result = onProvider(body, context());
  const user = JSON.parse(result.metadata.user_id);
  assert.equal(user.device_id, "device");
  assert.equal(user.account_uuid, "account");
  assert.notEqual(user.session_id, "session");
  assert.equal(result.metadata.user_tag, "not a session");
});

test("session rotation can be disabled for a supplier", () => {
  const body = { ...chatHistory(4), session_id: "original", previous_response_id: "resp_original" };
  const result = onProvider(body, context("limited", [{ ...smallRule, resetSession: false }]));
  assert.equal(result.session_id, "original");
  assert.equal(result.previous_response_id, "resp_original");
});

test("retired summary mode never silently applies a different strategy", () => {
  const ctx = context("limited", [{ ...smallRule, mode: "summary" }]);
  ctx.options.summarizer = { endpoint: "https://summary.example/v1/chat/completions", model: "small" };
  assert.equal(onProvider(chatHistory(4), ctx), undefined);
});

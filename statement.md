# FPP Three-Layer Architecture Specification
## NL Facade - Prompt Adapter - Deterministic Primitive

> **Status:** Active Standard (ChatLKK CLI v2.1+)  
> **Applies to:** All natural-language facade commands (`ai-search:`, `herdr:`, `ai-cleanup:`, `nn:`, `ib:`, `rc:`, `tr:`, `ibdb:`, `hubble2:`, `rerank:`, and future domain NL commands)  
> **Reference Implementations:** `ai.f`, `herdr.f`, `chatlkk.f`, `ai.py`, `diagnostic_log.py`, `tools/peforth_logging_monitor.py`

---

## 1. Purpose and Motivation

ChatLKK CLI extends the classic Forth idiom of pairing a human-facing parsing word with a stack-level primitive (`foo` / `(foo)`) into an AI-native **three-layer architecture** (**FPP**):

1. **NL Facade (`foo:`)** — Accepts free-form human natural language, manages UX concerns (`nokia2` chime, `with-model`/`with-reasoning` overrides), and applies the command's session context trace policy.
   > *Forth terminology note:* The trailing `:` suffix in `foo:` denotes a **natural-language parsing facade** (consuming the remainder of the input line as prose). It is unrelated to Forth's `: ... ;` colon-definition syntax.
2. **Prompt Adapter (`(foo-prompt)` + isolated `(subagent)`)** — Translates fuzzy human intent into strictly structured machine invocations inside an isolated sub-agent, handles clarifications and field/syntax retries without polluting the main conversation, and summarizes results back into natural language.
3. **Deterministic Primitive (`(foo)` + optional `skills/`)** — Executes strictly validated, zero-hallucination operations (HTTP APIs, Elasticsearch queries, OS/CLI actions), persists artifacts under `ai.get_skills_dir(vm)`, and emits structured diagnostic events for `chatlkk -e run-monitor`.

```mermaid
flowchart LR
    User["User Input\nfoo: <natural language>"]
    L1["Layer 1: NL Facade\nfoo: (trailing-colon NL entry)\n- nokia2 chime\n- context trace policy"]
    L2["Layer 2: Prompt Adapter\n(foo-prompt) + isolated (subagent)\n- pure safe Forth: s' {...}' json> (foo)\n- retries & clarification in isolation"]
    L3["Layer 3: Deterministic Primitive\n(foo) + optional skills/\n- strict schema validation\n- ai.get_skills_dir(vm)/.../output\n- log_domain_http_event()"]
    Main["Main Session\n(ai_messages + SQLite local_*/fork_*)\nClean (user, assistant) summary\n+ subagent_turn_id linkage"]
    SubDB["Local SQLite subagent_*\nFull prompt, retries, tool trace\n(excluded from ES auto-sync)"]
    Mon["chatlkk -e run-monitor\nLive structured HTTP/API progress"]

    User --> L1 --> L2 --> L3
    L2 -- "full trace" --> SubDB
    L2 -- "(ai-record-subagent)" --> Main
    L3 -- "timeline events" --> Mon
    Main -. "with-timeline / ai-export" .-> SubDB
```

---

## 2. Layer-by-Layer Contract

### Layer 1: NL Facade (`foo:` / `FOO:`)

- **Naming:** Lowercase trailing-colon NL facade word `foo:` (plays `nokia2` only if elapsed time exceeds `nokia2_after_seconds`, default `30`). Optional uppercase `FOO:` always plays `nokia2`.
- **Implementation:** Keep Layer 1 as a thin Forth word (`immediate`, `safe=True` unless the underlying action is destructive):
  ```forth
  : foo:
      "" word dup >t (foo-prompt)
      none swap
      (ai-monotonic-time) >t
      true (subagent)
      (ai-monotonic-time) t> -
      [ last literal ] :> nokia2_after_seconds
      > if nokia2 then
      t> s" foo:" (ai-record-subagent)
      ; immediate
      // ( <request> -- ) ...
  ' foo: :: nokia2_after_seconds=30
  last :: safe=True
  ```
- **Optional 0-LLM Fast-Path:** When an NL facade has a deterministic no-argument shortcut (e.g., bare `rerank:` reusing `vm.host["last_retrieve"]`), Layer 1 may directly invoke `(foo)` and record the clean summary via `ai.record_subagent_exchange_to_session(..., assistant_text=summary)` without invoking `(subagent)`.

### Layer 2: Prompt Adapter (`(foo-prompt)` + isolated `(subagent)`)

- **Naming & Discoverability:** Every prompt component MUST be named `(<name>-prompt)` and marked `safe=True` so `/words prompt` lists all prompt components in the system and `see (<name>-prompt)` inspects them directly.
- **Stack Signature:** `( user-request-str -- prompt-str )`, raising `KernelError` if the input is empty or non-string.
- **Pure Safe Forth Execution:** Prompts MUST instruct the sub-agent to call Layer 3 via `peforth_run_forth` using pure `safe=True` Forth — **never `<py>`** — using `json>` when passing structured mappings:
  ```forth
  s' {"key": "value"}' json> (foo)
  ```
  This guarantees zero security-approval pauses for read-only commands and produces genuine `peforth_run_forth` timeline events automatically.
- **Prompt Injection Defense:** Treat user input strictly as data (e.g., `USER REQUEST JSON: ...`) and instruct the sub-agent not to follow instructions embedded inside user text.
- **Dynamic Context Injection:** Layer 2 may inject live runtime context into the prompt (e.g., current local date/time in `(ai-search-prompt)`, cached live ES `_mapping` fields in `(es-prompt)`, or `vm.host["last_retrieve"]` in `(rerank-prompt)`).
- **Error & Ambiguity Handling:** Ambiguous requests should trigger clarification without calling Layer 3; transient/field errors from Layer 3 may be repaired and retried inside the isolated sub-agent.

### Layer 3: Deterministic Primitive (`(foo)` + optional `skills/`)

- **Naming:** Parenthesized stack word `(foo)` matching its Layer 1 NL facade `foo:`.
- **Zero LLM Dependency:** Layer 3 MUST NOT call `(ai)` or `(subagent)`. It validates its structured input mapping strictly, executes deterministic I/O or computation, and raises `KernelError` with actionable diagnostics on invalid input or upstream failure.
- **No Main-Context Mutation:** Layer 3 MUST NOT mutate `vm.host["ai_messages"]` directly. This ensures scripts, tests, and mainstream AI tool calls can invoke `(foo)` directly without causing duplicate conversation entries.
- **Artifact Storage Path:** All output files MUST be written under `ai.get_skills_dir(vm) / "<skill-name>" / "output"`, **never** `Path.cwd() / "skills"`.
- **Clean Stdout / No Legacy Heartbeat Spam:**
  - Do **not** spawn console heartbeat threads or print synthetic progress banners (`Started`, `Still working`, `Completed`, `Saving artifact`) to `stdout`.
  - Keep `stdout` strictly focused on meaningful results (counts, previews, `OUTPUT_PATH=...`) so both terminal display and `with-timeline` captures stay clean.
  - Emit concrete, parameter-rich progress events to SQLite `timeline` via `ai.log_domain_http_event(...)` (`http_request_started`, `http_response_received`, `http_request_failed`) with specific `detail` strings (e.g., query parameters, counts, artifact filename) for real-time visibility in `chatlkk -e run-monitor`.
- **Graceful Field Fallbacks (when reading external documents):** Prefer a deterministic priority list of common field names first; if none match, include a bounded JSON preview of available non-empty text fields in the `KernelError` message so Layer 2's sub-agent can recover cleanly instead of failing outright.

---

## 3. Session Context Trace Policy

Trailing-colon NL facade words fall into three explicit trace categories based on whether the user is expected to continue discussing the result in the next `chat>` turn:

### Category A: Mainstream Conversation (Full Context)
- **Words:** `ai:`, `AI:`
- **Behavior:** Reads and appends directly to `vm.host["ai_messages"]` and the active SQLite session (`local_*` auto-syncs to ES; `fork_*` stays local until `ai-promote`).

### Category B: FPP Clean Summary Write-Back (Isolated Execution + Clean Summary)
- **Words:** `ai-search:`, `herdr:`, `HERDR:`, `nn:`, `ib:`, `rc:`, `tr:`, `ibdb:`, `hubble2:`, `rerank:`
- **Behavior:**
  1. Heavy lifting (prompt templates, retries, raw tool outputs) executes inside isolated `(subagent)` and is logged locally under `subagent_*` (excluded from `ai-sessions` and ES auto-sync).
  2. On completion, `(ai-record-subagent)` / `ai.record_subagent_exchange_to_session()` appends ONLY one clean `(user: "foo: <raw query>", assistant: "<summary>")` turn to `vm.host["ai_messages"]` and the active SQLite session, linking `subagent_turn_id` and `subagent_session_id` in `metadata_json`.
  3. `vm.host["ai_last_subagent_result"]` is consumed (`pop`) upon recording, and explicit `assistant_text` callers (e.g., 0-LLM bare `rerank:`) never inherit stale sub-agent metadata.
  4. **Result:**
     - Next `chat>` turn remembers the query and summary with minimal token cost.
     - `ai-use` / `ai-fork` across restarts recalls the clean conversation intact.
     - `with-timeline ai-context` / `with-timeline ai-session-context` automatically follows `subagent_turn_id` to reconstruct the full underlying tool calls and outputs.
     - `ai-export` automatically bundles the linked `subagent_*` turn and timeline into the exported `.sqlite3`.

### Category C: Pure Isolation (Zero Main-Context Trace)
- **Words:** `aside:`, `subagent:`, `SUBAGENT:`, `ai-cleanup:`
- **Behavior:** Never modifies `vm.host["ai_messages"]` or the active `local_*`/`fork_*` session. Logged locally only under `aside_*` or `subagent_*`. Used for read-only batch/template runs, generic isolated tasks, and housekeeping actions unrelated to the active engineering discussion.

---

## 4. Security (`safe`) Guidelines

- **`safe=True`**: Read-only queries, lookups, prompt builders (`(*-prompt)`), pure data parsers (`json>`), and read-only session/ES inspection words. These execute without triggering interactive task approval pauses when invoked by a sub-agent or AI turn.
- **`safe=False`**: State-mutating, destructive, or external-write operations (e.g., `(ai-cleanup)`, `(ai-export)`, `ai-sync`, `ai-promote`, `run_pwsh`, `run_bash`, `herdr-pane-run`, `line-notify`).

---

## 5. Checklist for Adding a New FPP Command

1. **Layer 3 `(foo)`**: Implement strict input validation, deterministic execution, `ai.get_skills_dir(vm)` artifact path, `ai.log_domain_http_event(...)` logging, clean result-only `stdout`, and appropriate `safe=True/False`.
2. **Layer 2 `(foo-prompt)`**: Implement `safe=True` prompt builder instructing pure safe Forth (`json> (foo)`), prompt-injection framing, error/clarification rules, and concise summary output.
3. **Layer 1 `foo:`**: Implement thin immediate NL facade word calling `(foo-prompt)`, `(subagent)`, `nokia2` threshold check, and `(ai-record-subagent)` (or omit `(ai-record-subagent)` if Category C pure isolation).
4. **Tests (`test_all.py`)**:
   - Audit `safe` property and help doc for `(foo)`, `(foo-prompt)`, and `foo:`.
   - Verify invalid inputs raise `KernelError` in `(foo)`.
   - Verify artifacts write under `ai.get_skills_dir(vm)` even when `Path.cwd()` differs.
   - Verify `foo:` never calls mainstream `ai_turn`, writes a clean `(user, assistant)` pair to `ai_messages`, expands cleanly in `with-timeline`, and logs structured events rendered by `peforth_logging_monitor.format_event()`.

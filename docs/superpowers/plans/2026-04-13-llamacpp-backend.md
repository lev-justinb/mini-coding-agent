# llama.cpp Backend Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `llama-server` (llama.cpp) as a selectable backend via `--backend llamacpp`, fully backwards compatible with all existing Ollama usage.

**Architecture:** A new `LlamaCppModelClient` class sits alongside `OllamaModelClient` — same constructor signature and `.complete()` interface, different HTTP endpoint and field names. A `--backend` CLI flag routes to the correct client in `build_agent()`. `MiniAgent` gains a `backend` parameter used only to vary one sentence in the system prompt.

**Tech Stack:** Python 3.10+, stdlib only (`urllib.request`, `json`, `argparse`). No new dependencies. All tests use `unittest.mock.patch`.

---

## File Map

| File | Change |
|---|---|
| `mini_coding_agent.py` | Add `LlamaCppModelClient`; add `--backend` arg; update `--host`/`--model` help; update `build_agent()`; update `main()`; add `backend` param to `MiniAgent.__init__`, `build_prefix()`, `tool_delegate()` |
| `tests/test_mini_coding_agent.py` | Add 6 new tests (no existing tests change) |
| `pyproject.toml` | Update `name` and `description` |

---

## Task 1: `LlamaCppModelClient` — client class

**Files:**
- Modify: `mini_coding_agent.py` (after line 222, the end of `OllamaModelClient`)
- Modify: `tests/test_mini_coding_agent.py` (append at end)

- [ ] **Step 1: Add the import needed for the test**

  Open `tests/test_mini_coding_agent.py`. The top import block already has `OllamaModelClient`. Add `LlamaCppModelClient` to the same import so it reads:

  ```python
  from mini_coding_agent import (
      FakeModelClient,
      LlamaCppModelClient,
      MiniAgent,
      OllamaModelClient,
      SessionStore,
      WorkspaceContext,
      build_welcome,
  )
  ```

- [ ] **Step 2: Write the three failing tests**

  Append to `tests/test_mini_coding_agent.py`:

  ```python
  # ---------------------------------------------------------------------------
  # LlamaCppModelClient
  # ---------------------------------------------------------------------------

  class _FakeResponse:
      """Reusable fake urllib response context manager."""
      def __init__(self, body: bytes):
          self._body = body
      def __enter__(self):
          return self
      def __exit__(self, *_):
          return False
      def read(self):
          return self._body


  def test_llamacpp_client_posts_expected_payload():
      captured = {}

      def fake_urlopen(request, timeout):
          captured["url"] = request.full_url
          captured["timeout"] = timeout
          captured["body"] = json.loads(request.data.decode("utf-8"))
          return _FakeResponse(json.dumps({"content": "<final>ok</final>"}).encode())

      client = LlamaCppModelClient(
          model="my-model.gguf",
          host="http://127.0.0.1:8080",
          temperature=0.3,
          top_p=0.85,
          timeout=60,
      )

      with patch("urllib.request.urlopen", fake_urlopen):
          result = client.complete("hello", 128)

      assert result == "<final>ok</final>"
      assert captured["url"] == "http://127.0.0.1:8080/completion"
      assert captured["timeout"] == 60
      assert captured["body"]["prompt"] == "hello"
      assert captured["body"]["n_predict"] == 128
      assert captured["body"]["temperature"] == 0.3
      assert captured["body"]["top_p"] == 0.85
      assert captured["body"]["stream"] is False
      # Must NOT contain Ollama-specific fields
      assert "model" not in captured["body"]
      assert "raw" not in captured["body"]
      assert "think" not in captured["body"]
      assert "options" not in captured["body"]
      assert "num_predict" not in captured["body"]


  def test_llamacpp_client_returns_content_field():
      def fake_urlopen(request, timeout):
          return _FakeResponse(json.dumps({"content": "the answer"}).encode())

      client = LlamaCppModelClient(
          model="test", host="http://127.0.0.1:8080",
          temperature=0.2, top_p=0.9, timeout=30,
      )

      with patch("urllib.request.urlopen", fake_urlopen):
          result = client.complete("q", 64)

      assert result == "the answer"


  def test_llamacpp_client_raises_on_connection_error():
      import urllib.error

      client = LlamaCppModelClient(
          model="test", host="http://127.0.0.1:8080",
          temperature=0.2, top_p=0.9, timeout=30,
      )

      with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")):
          with pytest.raises(RuntimeError, match="llama.cpp"):
              client.complete("hello", 64)
  ```

- [ ] **Step 3: Run to confirm all three fail**

  ```bash
  uv run pytest tests/test_mini_coding_agent.py::test_llamacpp_client_posts_expected_payload tests/test_mini_coding_agent.py::test_llamacpp_client_returns_content_field tests/test_mini_coding_agent.py::test_llamacpp_client_raises_on_connection_error -v
  ```

  Expected: 3 × `FAILED` with `ImportError: cannot import name 'LlamaCppModelClient'`.

- [ ] **Step 4: Implement `LlamaCppModelClient`**

  In `mini_coding_agent.py`, after the closing line of `OllamaModelClient` (after `return data.get("response", "")`), insert the new class. The exact insertion point is after line 222 (`return data.get("response", "")`). The new class goes between `OllamaModelClient` and `class MiniAgent`:

  ```python
  class LlamaCppModelClient:
      def __init__(self, model, host, temperature, top_p, timeout):
          self.model = model  # retained for display; not sent in request
          self.host = host.rstrip("/")
          self.temperature = temperature
          self.top_p = top_p
          self.timeout = timeout

      def complete(self, prompt, max_new_tokens):
          payload = {
              "prompt": prompt,
              "n_predict": max_new_tokens,
              "temperature": self.temperature,
              "top_p": self.top_p,
              "stream": False,
          }
          request = urllib.request.Request(
              self.host + "/completion",
              data=json.dumps(payload).encode("utf-8"),
              headers={"Content-Type": "application/json"},
              method="POST",
          )
          try:
              with urllib.request.urlopen(request, timeout=self.timeout) as response:
                  data = json.loads(response.read().decode("utf-8"))
          except urllib.error.HTTPError as exc:
              body = exc.read().decode("utf-8", errors="replace")
              raise RuntimeError(f"llama.cpp request failed with HTTP {exc.code}: {body}") from exc
          except urllib.error.URLError as exc:
              raise RuntimeError(
                  "Could not reach llama.cpp server.\n"
                  "Make sure `llama-server` is running and the model is loaded.\n"
                  f"Host: {self.host}"
              ) from exc

          if data.get("error"):
              raise RuntimeError(f"llama.cpp error: {data['error']}")
          return data.get("content", "")
  ```

- [ ] **Step 5: Run to confirm all three pass**

  ```bash
  uv run pytest tests/test_mini_coding_agent.py::test_llamacpp_client_posts_expected_payload tests/test_mini_coding_agent.py::test_llamacpp_client_returns_content_field tests/test_mini_coding_agent.py::test_llamacpp_client_raises_on_connection_error -v
  ```

  Expected: 3 × `PASSED`.

- [ ] **Step 6: Run full suite to confirm no regressions**

  ```bash
  uv run pytest tests/ -v
  ```

  Expected: all pre-existing tests still `PASSED`.

- [ ] **Step 7: Commit**

  ```bash
  git add mini_coding_agent.py tests/test_mini_coding_agent.py
  git commit -m "feat: add LlamaCppModelClient targeting llama-server /completion endpoint"
  ```

---

## Task 2: `--backend` CLI flag, host defaulting, `build_agent()` routing

**Files:**
- Modify: `mini_coding_agent.py` — `build_arg_parser()` (around line 945), `build_agent()` (around line 912), `main()` (around line 969)
- Modify: `tests/test_mini_coding_agent.py` (append)

- [ ] **Step 1: Write the two failing tests**

  Append to `tests/test_mini_coding_agent.py`:

  ```python
  # ---------------------------------------------------------------------------
  # --backend CLI flag and build_agent() routing
  # ---------------------------------------------------------------------------

  def test_build_agent_llamacpp_backend_selects_client_and_default_host(tmp_path):
      from mini_coding_agent import build_arg_parser, build_agent

      (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
      args = build_arg_parser().parse_args(["--backend", "llamacpp", "--cwd", str(tmp_path)])
      agent = build_agent(args)

      assert isinstance(agent.model_client, LlamaCppModelClient)
      assert agent.model_client.host == "http://127.0.0.1:8080"


  def test_build_agent_ollama_backend_selects_client_and_default_host(tmp_path):
      from mini_coding_agent import build_arg_parser, build_agent

      (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
      args = build_arg_parser().parse_args(["--cwd", str(tmp_path)])  # no --backend → ollama
      agent = build_agent(args)

      assert isinstance(agent.model_client, OllamaModelClient)
      assert agent.model_client.host == "http://127.0.0.1:11434"
  ```

- [ ] **Step 2: Run to confirm both fail**

  ```bash
  uv run pytest tests/test_mini_coding_agent.py::test_build_agent_llamacpp_backend_selects_client_and_default_host tests/test_mini_coding_agent.py::test_build_agent_ollama_backend_selects_client_and_default_host -v
  ```

  Expected: 2 × `FAILED` — `build_arg_parser` has no `--backend` argument.

- [ ] **Step 3: Update `build_arg_parser()`**

  In `mini_coding_agent.py`, the `build_arg_parser()` function (starting around line 945) currently has:

  ```python
      parser.add_argument("--model", default="qwen3.5:4b", help="Ollama model name.")
      parser.add_argument("--host", default="http://127.0.0.1:11434", help="Ollama server URL.")
      parser.add_argument("--ollama-timeout", type=int, default=300, help="Ollama request timeout in seconds.")
  ```

  Replace those three lines with:

  ```python
      parser.add_argument("--backend", choices=("ollama", "llamacpp"), default="ollama", help="Model backend to use.")
      parser.add_argument("--model", default="qwen3.5:4b", help="Model name. Sent to Ollama; used for display only with llama.cpp (model is loaded at server startup).")
      parser.add_argument("--host", default=None, help="Server URL. Defaults to http://127.0.0.1:11434 for ollama and http://127.0.0.1:8080 for llamacpp.")
      parser.add_argument("--ollama-timeout", type=int, default=300, help="HTTP request timeout in seconds.")
  ```

- [ ] **Step 4: Update `build_agent()`**

  In `mini_coding_agent.py`, the `build_agent()` function (starting around line 912) currently reads:

  ```python
  def build_agent(args):
      workspace = WorkspaceContext.build(args.cwd)
      store = SessionStore(Path(workspace.repo_root) / ".mini-coding-agent" / "sessions")
      model = OllamaModelClient(
          model=args.model,
          host=args.host,
          temperature=args.temperature,
          top_p=args.top_p,
          timeout=args.ollama_timeout,
      )
      session_id = args.resume
      if session_id == "latest":
          session_id = store.latest()
      if session_id:
          return MiniAgent.from_session(
              model_client=model,
              workspace=workspace,
              session_store=store,
              session_id=session_id,
              approval_policy=args.approval,
              max_steps=args.max_steps,
              max_new_tokens=args.max_new_tokens,
          )
      return MiniAgent(
          model_client=model,
          workspace=workspace,
          session_store=store,
          approval_policy=args.approval,
          max_steps=args.max_steps,
          max_new_tokens=args.max_new_tokens,
      )
  ```

  Replace with:

  ```python
  def build_agent(args):
      workspace = WorkspaceContext.build(args.cwd)
      store = SessionStore(Path(workspace.repo_root) / ".mini-coding-agent" / "sessions")
      host = args.host or ("http://127.0.0.1:8080" if args.backend == "llamacpp" else "http://127.0.0.1:11434")
      client_kwargs = dict(
          model=args.model,
          host=host,
          temperature=args.temperature,
          top_p=args.top_p,
          timeout=args.ollama_timeout,
      )
      if args.backend == "llamacpp":
          model_client = LlamaCppModelClient(**client_kwargs)
      else:
          model_client = OllamaModelClient(**client_kwargs)
      session_id = args.resume
      if session_id == "latest":
          session_id = store.latest()
      if session_id:
          return MiniAgent.from_session(
              model_client=model_client,
              workspace=workspace,
              session_store=store,
              session_id=session_id,
              approval_policy=args.approval,
              max_steps=args.max_steps,
              max_new_tokens=args.max_new_tokens,
          )
      return MiniAgent(
          model_client=model_client,
          workspace=workspace,
          session_store=store,
          approval_policy=args.approval,
          max_steps=args.max_steps,
          max_new_tokens=args.max_new_tokens,
      )
  ```

  Note: `backend=args.backend` is **not** passed to `MiniAgent` yet — that is added in Task 3 once `MiniAgent` accepts the parameter.

- [ ] **Step 5: Update `main()` to resolve host for welcome banner**

  In `mini_coding_agent.py`, `main()` currently has:

  ```python
      print(build_welcome(agent, model=args.model, host=args.host))
  ```

  Replace with:

  ```python
      host = args.host or ("http://127.0.0.1:8080" if args.backend == "llamacpp" else "http://127.0.0.1:11434")
      print(build_welcome(agent, model=args.model, host=host))
  ```

- [ ] **Step 6: Run to confirm both new tests pass**

  ```bash
  uv run pytest tests/test_mini_coding_agent.py::test_build_agent_llamacpp_backend_selects_client_and_default_host tests/test_mini_coding_agent.py::test_build_agent_ollama_backend_selects_client_and_default_host -v
  ```

  Expected: 2 × `PASSED`.

- [ ] **Step 7: Run full suite**

  ```bash
  uv run pytest tests/ -v
  ```

  Expected: all tests `PASSED`. Note: `test_welcome_screen_keeps_box_shape_for_long_paths` calls `build_welcome(agent, model=..., host=...)` directly with a literal host string — it does not call `build_agent()`, so it is unaffected.

- [ ] **Step 8: Commit**

  ```bash
  git add mini_coding_agent.py tests/test_mini_coding_agent.py
  git commit -m "feat: add --backend flag and route build_agent() to LlamaCppModelClient or OllamaModelClient"
  ```

---

## Task 3: `MiniAgent.backend` parameter and system prompt

**Files:**
- Modify: `mini_coding_agent.py` — `MiniAgent.__init__()` (around line 225), `build_prefix()` (around line 333), `tool_delegate()` (around line 847)
- Modify: `tests/test_mini_coding_agent.py` (append)

- [ ] **Step 1: Write the two failing tests**

  Append to `tests/test_mini_coding_agent.py`:

  ```python
  # ---------------------------------------------------------------------------
  # MiniAgent backend parameter and system prompt label
  # ---------------------------------------------------------------------------

  def test_agent_system_prompt_shows_ollama_by_default(tmp_path):
      workspace = build_workspace(tmp_path)
      store = SessionStore(tmp_path / ".mini-coding-agent" / "sessions")
      agent = MiniAgent(
          model_client=FakeModelClient([]),
          workspace=workspace,
          session_store=store,
      )
      assert "running through Ollama" in agent.prefix


  def test_agent_system_prompt_shows_llamacpp_when_backend_set(tmp_path):
      workspace = build_workspace(tmp_path)
      store = SessionStore(tmp_path / ".mini-coding-agent" / "sessions")
      agent = MiniAgent(
          model_client=FakeModelClient([]),
          workspace=workspace,
          session_store=store,
          backend="llamacpp",
      )
      assert "running through llama.cpp" in agent.prefix
  ```

- [ ] **Step 2: Run to confirm both fail**

  ```bash
  uv run pytest tests/test_mini_coding_agent.py::test_agent_system_prompt_shows_ollama_by_default tests/test_mini_coding_agent.py::test_agent_system_prompt_shows_llamacpp_when_backend_set -v
  ```

  Expected: `test_agent_system_prompt_shows_ollama_by_default` passes (string already present), `test_agent_system_prompt_shows_llamacpp_when_backend_set` fails with `TypeError: unexpected keyword argument 'backend'`.

- [ ] **Step 3: Add `backend` parameter to `MiniAgent.__init__()`**

  In `mini_coding_agent.py`, `MiniAgent.__init__()` currently starts with:

  ```python
      def __init__(
          self,
          model_client,
          workspace,
          session_store,
          session=None,
          approval_policy="ask",
          max_steps=6,
          max_new_tokens=512,
          depth=0,
          max_depth=1,
          read_only=False,
      ):
  ```

  Replace with:

  ```python
      def __init__(
          self,
          model_client,
          workspace,
          session_store,
          session=None,
          approval_policy="ask",
          max_steps=6,
          max_new_tokens=512,
          depth=0,
          max_depth=1,
          read_only=False,
          backend="ollama",
      ):
  ```

  Then, in the body of `__init__()`, after `self.read_only = read_only`, add:

  ```python
          self.backend = backend
  ```

- [ ] **Step 4: Update `build_prefix()` to vary the system prompt**

  In `mini_coding_agent.py`, `build_prefix()` currently begins with:

  ```python
          return "\n\n".join([
              "You are Mini-Coding-Agent, a small local coding agent running through Ollama.",
  ```

  Replace that one string with:

  ```python
          backend_label = "llama.cpp" if self.backend == "llamacpp" else "Ollama"
          return "\n\n".join([
              f"You are Mini-Coding-Agent, a small local coding agent running through {backend_label}.",
  ```

- [ ] **Step 5: Pass `backend` from `build_agent()` to `MiniAgent`**

  Now that `MiniAgent.__init__()` accepts `backend`, update the two `MiniAgent` construction sites in `build_agent()`. Find the existing calls (added in Task 2) and add `backend=args.backend` to each:

  ```python
      if session_id:
          return MiniAgent.from_session(
              model_client=model_client,
              workspace=workspace,
              session_store=store,
              session_id=session_id,
              approval_policy=args.approval,
              max_steps=args.max_steps,
              max_new_tokens=args.max_new_tokens,
              backend=args.backend,
          )
      return MiniAgent(
          model_client=model_client,
          workspace=workspace,
          session_store=store,
          approval_policy=args.approval,
          max_steps=args.max_steps,
          max_new_tokens=args.max_new_tokens,
          backend=args.backend,
      )
  ```

- [ ] **Step 6: Propagate `backend` to child agents in `tool_delegate()`**

  In `mini_coding_agent.py`, `tool_delegate()` currently creates a child agent like this:

  ```python
          child = MiniAgent(
              model_client=self.model_client,
              workspace=self.workspace,
              session_store=self.session_store,
              approval_policy="never",
              max_steps=int(args.get("max_steps", 3)),
              max_new_tokens=self.max_new_tokens,
              depth=self.depth + 1,
              max_depth=self.max_depth,
              read_only=True,
          )
  ```

  Replace with:

  ```python
          child = MiniAgent(
              model_client=self.model_client,
              workspace=self.workspace,
              session_store=self.session_store,
              approval_policy="never",
              max_steps=int(args.get("max_steps", 3)),
              max_new_tokens=self.max_new_tokens,
              depth=self.depth + 1,
              max_depth=self.max_depth,
              read_only=True,
              backend=self.backend,
          )
  ```

- [ ] **Step 7: Run to confirm both new tests pass**

  ```bash
  uv run pytest tests/test_mini_coding_agent.py::test_agent_system_prompt_shows_ollama_by_default tests/test_mini_coding_agent.py::test_agent_system_prompt_shows_llamacpp_when_backend_set -v
  ```

  Expected: 2 × `PASSED`.

- [ ] **Step 8: Run full suite**

  ```bash
  uv run pytest tests/ -v
  ```

  Expected: all tests `PASSED`.

- [ ] **Step 9: Commit**

  ```bash
  git add mini_coding_agent.py tests/test_mini_coding_agent.py
  git commit -m "feat: thread backend param through MiniAgent so system prompt names the active backend"
  ```

---

## Task 4: `pyproject.toml` metadata

**Files:**
- Modify: `pyproject.toml`

No test needed — this is metadata only.

- [ ] **Step 1: Update `pyproject.toml`**

  In `pyproject.toml`, replace:

  ```toml
  name = "mini-coding-agent-ollama"
  version = "0.1.0"
  description = "Minimal standalone coding agent backed by Ollama"
  ```

  With:

  ```toml
  name = "mini-coding-agent"
  version = "0.1.0"
  description = "Minimal standalone coding agent for local models"
  ```

- [ ] **Step 2: Run full suite one final time**

  ```bash
  uv run pytest tests/ -v
  ```

  Expected: all tests `PASSED`.

- [ ] **Step 3: Commit**

  ```bash
  git add pyproject.toml
  git commit -m "chore: update package name and description to be backend-agnostic"
  ```

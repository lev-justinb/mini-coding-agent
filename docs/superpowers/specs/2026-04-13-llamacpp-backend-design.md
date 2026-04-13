# Design: llama.cpp Backend Support

**Date:** 2026-04-13  
**Status:** Approved  
**Scope:** Add `llama-server` (llama.cpp) as a selectable backend alongside Ollama, with full backwards compatibility.

---

## Background

The agent currently hardwires `OllamaModelClient` which POSTs to Ollama's `/api/generate` endpoint. Users running `llama-server` (llama.cpp) cannot use the agent without manually patching the source. The change should be suitable as a pull request on the upstream repo.

### Key differences between Ollama and llama.cpp servers

| Property | Ollama | llama.cpp |
|---|---|---|
| Default port | 11434 | 8080 |
| Endpoint | `POST /api/generate` | `POST /completion` |
| Token limit field | `options.num_predict` | `n_predict` (flat) |
| Response field | `response` | `content` |
| `model` in request | Required | Not used (loaded at startup) |
| Extra fields | `raw`, `think` | — |

Both servers support custom ports, so backend cannot be auto-detected from the host URL.

---

## Architecture

No structural changes to `MiniAgent`, `SessionStore`, `WorkspaceContext`, or any tool logic. The change is confined to:

1. A new `LlamaCppModelClient` class
2. A `--backend` CLI argument
3. A small update to `build_agent()` and `build_prefix()`
4. `pyproject.toml` metadata update
5. New tests

---

## Section 1: `LlamaCppModelClient`

Added directly after `OllamaModelClient` in `mini_coding_agent.py`. Same constructor signature and `complete(prompt, max_new_tokens) -> str` interface so `MiniAgent` is backend-agnostic.

```python
class LlamaCppModelClient:
    def __init__(self, model, host, temperature, top_p, timeout):
        self.model = model          # retained for display in welcome banner; not sent in request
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
        # POST to self.host + "/completion"
        # On success: return data["content"]
        # On HTTPError: raise RuntimeError(f"llama.cpp request failed with HTTP {code}: {body}")
        # On URLError: raise RuntimeError("Could not reach llama.cpp server.\n"
        #                                 "Make sure `llama-server` is running.\n"
        #                                 f"Host: {self.host}")
```

Error handling mirrors `OllamaModelClient` in structure.

---

## Section 2: CLI Changes

### New argument

```
--backend {ollama,llamacpp}
    Model backend to use. (default: ollama)
```

### Modified argument

`--host` default changes from `"http://127.0.0.1:11434"` to `None`. Effective default is resolved in `build_agent()`:

- `ollama` → `http://127.0.0.1:11434`
- `llamacpp` → `http://127.0.0.1:8080`

Help text: `"Server URL. Defaults to http://127.0.0.1:11434 for ollama and http://127.0.0.1:8080 for llamacpp."`

### Unchanged arguments

`--model`, `--ollama-timeout`, `--temperature`, `--top-p`, `--approval`, `--max-steps`, `--max-new-tokens`, `--resume`, `--cwd` — all unchanged. `--ollama-timeout` applies to both backends as a plain HTTP timeout.

### `build_agent()` changes

```python
host = args.host or ("http://127.0.0.1:8080" if args.backend == "llamacpp" else "http://127.0.0.1:11434")
if args.backend == "llamacpp":
    model_client = LlamaCppModelClient(
        model=args.model, host=host, temperature=args.temperature,
        top_p=args.top_p, timeout=args.ollama_timeout,
    )
else:
    model_client = OllamaModelClient(
        model=args.model, host=host, temperature=args.temperature,
        top_p=args.top_p, timeout=args.ollama_timeout,
    )
```

The resolved `host` is passed to `build_welcome()` so the banner always shows the effective URL.

---

## Section 3: System Prompt and Welcome Banner

### System prompt (`build_prefix()`)

`MiniAgent.__init__` gains a `backend` parameter (default `"ollama"`). Used only to vary the opening sentence of the system prompt:

- `"ollama"` → `"a small local coding agent running through Ollama."`
- `"llamacpp"` → `"a small local coding agent running through llama.cpp."`

No other behavior in `MiniAgent` changes.

### `build_welcome()`

Receives the resolved `host` string (already the effective URL after `build_agent()` computes it). No structural changes needed.

---

## Section 4: `pyproject.toml` Metadata

| Field | Before | After |
|---|---|---|
| `name` | `mini-coding-agent-ollama` | `mini-coding-agent` |
| `description` | `Minimal standalone coding agent backed by Ollama` | `Minimal standalone coding agent for local models` |

---

## Section 5: Tests

All existing tests use `FakeModelClient` and continue to pass unchanged.

New tests in `tests/test_mini_coding_agent.py` (stdlib `unittest.mock.patch` only, no new dependencies):

| Test | What it verifies |
|---|---|
| `test_llamacpp_client_payload` | Request body uses `n_predict`, flat structure, no `model`/`raw`/`think`, hits `/completion` |
| `test_llamacpp_client_response` | `complete()` returns `data["content"]` |
| `test_llamacpp_client_connection_error` | `URLError` → `RuntimeError` with "llama.cpp" in message |
| `test_build_agent_backend_defaults` | `--backend llamacpp` → effective host `http://127.0.0.1:8080`; `--backend ollama` → `http://127.0.0.1:11434` |

---

## Backwards Compatibility

- All existing Ollama CLI invocations work without any changes.
- `--backend` defaults to `ollama`.
- `--host` default behaviour is unchanged for Ollama users (resolves to the same URL).
- No new runtime dependencies.

---

## Example Usage

```bash
# Ollama (unchanged)
uv run mini-coding-agent --model qwen3.5:4b

# llama.cpp with default host
uv run mini-coding-agent --backend llamacpp --model my-model

# llama.cpp with custom host
uv run mini-coding-agent --backend llamacpp --host http://127.0.0.1:9090 --model my-model
```

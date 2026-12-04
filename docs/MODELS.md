# Plugging in your models

qConverse talks to **engines**: programs that serve a model over HTTP. It understands two kinds:

| Kind | Who speaks it | qConverse uses |
|---|---|---|
| **Ollama** | Ollama | `/api/tags`, `/api/show`, `/api/chat` |
| **OpenAI-compatible** | llama.cpp `llama-server`, vLLM, LM Studio, SGLang, TGI, and most others | `/v1/models`, `/v1/chat/completions` |

When you add an engine, qConverse works out which kind it is by itself. Give it just the address, without `/v1` or `/api`.

```bash
python3 qconverse.py --probe                 # looks at the usual ports on this computer: 11434, 8000, 8080, 1234 …
python3 qconverse.py --probe 192.168.1.50    # … or on another one
python3 qconverse.py --add-engine NAME URL [--key KEY]
python3 qconverse.py --engines               # every engine, whether it answers, every model with context and thinking levels
python3 qconverse.py --check-models          # one tiny question to each model; writes no record
python3 qconverse.py --hide MODEL --reason "can't chat"   # take it out of the list
```
The page's **Engines** panel does the same things.

## Ollama
```bash
ollama pull qwen3.8:27b        # or any model you like
python3 qconverse.py           # an Ollama on this computer is found automatically
```
- **Context.** qConverse asks Ollama for the model's real context length and requests up to `ctx_cap` (32k by default). Raise `ctx_cap` in `data/qconverse.json` if your GPU has room.
- **Thinking levels.** These come from Ollama's `/api/show`. A model without a thinking switch is sent none.
- **Tools.** Ollama reports which models support tool calling. Models that don't are labelled **no tools** and are never sent tools.
- **Ollama on another computer.** By default Ollama listens only on its own machine. Either set `OLLAMA_HOST=0.0.0.0` on that machine (it then answers anyone on your network, so do this only on a network you trust), or keep it private and use an SSH tunnel:
  ```bash
  ssh -N -L 11435:127.0.0.1:11434 user@gpu-box     # then add http://127.0.0.1:11435
  ```

## llama.cpp (`llama-server`)
```bash
llama-server -m model.gguf --jinja -c 32768 --port 8080
python3 qconverse.py --add-engine llamacpp http://127.0.0.1:8080
```
`--jinja` uses the model's own chat template. **It is needed for tool calling.**

## vLLM
```bash
vllm serve Qwen/Qwen3-8B --max-model-len 32768 --port 8000 \
     --enable-auto-tool-choice --tool-call-parser hermes      # the two tool flags only if you want tools
python3 qconverse.py --add-engine vllm http://127.0.0.1:8000
```
The tool-call parser depends on the model family. Check vLLM's documentation for yours. If the server started with `--api-key`, add the engine with `--key`.

## LM Studio
Start the local server in LM Studio (port 1234 by default), then:
```bash
python3 qconverse.py --add-engine lmstudio http://127.0.0.1:1234
```

## Two or more GPU boxes
Add each one as its own engine (for example `gpu-a` and `gpu-b`). The model list shows `model · engine`, so the same model on two boxes appears twice. Every record says which engine answered.

## Thinking
OpenAI-compatible servers get `chat_template_kwargs: {"enable_thinking": …}`, which Qwen-style templates read. A server that refuses that field is asked again without it, and qConverse remembers. Thinking text is shown live but **never saved** in the record.

## When something doesn't work
- **"Nothing answered at …"** The server isn't running, or isn't on that port. Use `--probe`.
- **"needs a key"** Add the engine with `--key`.
- **Empty replies with thinking on.** qConverse retries once with thinking off. If a model keeps doing it, set its thinking to `off`.
- **"Context full"** Press **Reset context** (the record keeps everything), or raise `ctx_cap`.

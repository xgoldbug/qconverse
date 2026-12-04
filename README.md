# qConverse

**A private chat page for the local models you already run, which saves every conversation as a training record.**

qConverse is one Python file. It uses built-in modules only, so there is nothing to `pip install`. It serves a chat page on your own computer at `http://127.0.0.1:8170/`.

- It talks to your model servers: Ollama, llama.cpp, vLLM, LM Studio, or anything OpenAI-compatible.
- It saves each chat as clean JSONL that you can train on later.
- Your staff use it like any chat app. Their questions, your corrections and your "this one is right" marks become a dataset written in your organisation's own words.

It was built at a car dealership: sales, service, parts, F&I and the office asking a model on the store's own GPU boxes. Nothing in it is dealership-specific, though. The lanes (topics), the system prompt and the tools are all yours to set.

## What it does
- **Live chat** with any model on any engine you add. The reply streams in, and **Stop** works.
- **Fix last.** You say what's wrong, and the model rewrites its last answer. The old answer is kept in the record as superseded, together with your correction. These before/after pairs are the most valuable training rows you will collect.
- **Gold / Note.** Mark an answer as checked, or attach a note to it.
- **Seed** text or a text file as `[MATERIAL]` for the next question.
- **Drop last** removes something pasted by mistake. **Reset context** clears the model's memory while the record keeps everything.
- **Thinking levels:** a model that offers them shows them in a dropdown.
- **Tools:** drop a small JSON card and a script into `tools/`, and models that support tool calling can use it. Every call and result is recorded. See [docs/TOOLS.md](docs/TOOLS.md).
- **Several engines in one list.** Add a second GPU box, or a server on another port, from the **Engines** panel.

## Quick start
```bash
git clone https://github.com/xgoldbug/qconverse && cd qconverse
python3 qconverse.py --selftest      # 60+ checks with stand-in engines; no model or network needed
python3 qconverse.py --probe         # what model servers answer on this computer
python3 qconverse.py                 # start the page and open the browser
```
If Ollama is running on this computer, its models are already in the list. To add another server, use the **Engines** panel on the page, or the command line:
```bash
python3 qconverse.py --add-engine gpu-box http://192.168.1.50:11434
python3 qconverse.py --check-models  # ask every model one tiny question; hide the ones that can't chat
```
See [docs/MODELS.md](docs/MODELS.md) for each kind of server.

## The records
Chats are saved under `data/chats/` as `Chat<MMDD><letter>.jsonl`, each with a readable `.txt` twin. A chat is sealed with `.sha256` files when it ends.

| Line | What it holds |
|---|---|
| 1 | `role: system`, with the prompt's **path and sha256**. The prompt text itself is never stored as a training turn. |
| each turn | `role` (`user` / `assistant` / `tool`), `content`, `model`, `engine`, `node` (this computer), `by` (who typed), `lane`, `ts` |
| assistant | `seconds`, `out_tokens`; with Fix: `superseded`, `correction`, `fixed_from`; with Gold / Note: `notes` |
| tool calls | an `assistant` turn with `tool_calls`, then one `tool` turn per call with `tool_call_id`, `name`, `exit` and the result |

That shape is the ordinary chat-messages format that common fine-tuning tools read. Filter out `superseded` answers, or keep them as negative examples.

## Settings
Settings live in `data/qconverse.json`, which is created on first start.

| Key | Default | What it is |
|---|---|---|
| `engines` | this computer's Ollama | the model servers |
| `default_model` | `qwen3.8:27b` | preselected on the page |
| `lanes` | `["general"]` | topics written on every record, e.g. `["sales", "service", "parts", "fni", "inventory", "admin", "general"]` |
| `ctx_cap` / `max_reply_tokens` | 32768 / 8192 | the most context to request, and the longest reply |
| `temperature` / `repeat_penalty` | 0.4 / 1.05 | sampling |
| `think_default` | `off` | thinking level preselected when a model offers it |
| `tools_dir` / `tool_rounds` | `tools/` / 8 | where tool cards live; the most tool calls in one answer |
| `mirror_dir` | empty | also copy every record to this folder (e.g. a share on another computer) |
| `blocked` | `{}` | models hidden from the list |

The system prompt is `prompts/assistant.txt`. A dealership version is in `prompts/dealer-assistant.txt`; use it with `--prompt prompts/dealer-assistant.txt`.

## Privacy and safety
- **The page answers on this computer only** (`127.0.0.1`). It has a fresh token on every start, refuses requests from other web pages, and serves no files.
- **Nothing leaves the machine** except requests to the engines you add, and the mirror copy if you set one. No telemetry.
- **The records are yours to protect.** Chats can contain whatever staff type. If your people handle customer financial data (at a US dealership that means GLBA), keep `data/` on the store's own machine. Don't sync it to a cloud drive, and tell staff not to paste SSNs, card numbers or credit reports. The default prompts tell the model not to repeat such details back.
- **The model can only reach the tools you put in `tools/`.** A tool whose card says `"approval": "ask"` runs only after someone clicks OK. Read every tool before you add it.

## Works with GPUB
If several people or bots share your GPUs, [GPUB](https://github.com/xgoldbug/gpub) books them. qConverse can chat with a model served under a GPUB booking, and the example `gpu_free` tool lets a model answer "when is the GPU free?". See [docs/GPUB.md](docs/GPUB.md).

## Requirements
Python 3.8+ on macOS, Linux or Windows. A model server: Ollama, or anything OpenAI-compatible. A browser.

## License
MIT. See [LICENSE](LICENSE).

# Adding your own tools

A **tool** is a small program the model may run while it answers: look up a vehicle, read a price list, check a calendar, ask whether a GPU is free. qConverse ships with **no tools switched on**. You decide what goes in.

Each tool is two files in the `tools/` folder:
1. **A card**, `<name>.json`, that tells the model what the tool does and what arguments it takes.
2. **The program** the card runs. It can be in any language.

## 1. The card
```json
{
  "name": "inventory_lookup",
  "description": "Find vehicles in the inventory export by stock number, VIN, model or year. Use it for any question about what is in stock.",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "stock number, VIN, or words like '2024 F-150'"}
    },
    "required": ["query"]
  },
  "run": "python3 inventory_lookup.py",
  "approval": "none",
  "timeout": 30
}
```
| Field | Required | What it is |
|---|---|---|
| `name` | yes | 1–64 letters, digits, `_` or `-`. Unique. |
| `description` | yes | **The model decides when to call the tool from this sentence.** Say what it does and when to use it. |
| `parameters` | no | A JSON Schema object for the arguments (the standard function-calling format). Leave it out for a tool with no arguments. |
| `run` | yes | The command, run **inside the tools folder**: a string (`"python3 my_tool.py"`) or a list (`["python3", "my_tool.py"]`). |
| `approval` | no | `"none"` (default) runs straight away. `"ask"` shows the person at the page the call and its arguments, and runs only after they click OK. **Use `ask` for anything that writes, sends or changes something.** |
| `timeout` | no | Seconds before the tool is stopped (default 30, maximum 600). |

## 2. The program
The contract is deliberately small:
- **Input:** the arguments arrive as one JSON object on **stdin**.
- **Output:** whatever the program prints on **stdout** is the answer the model sees. The first 8,000 characters are kept.
- **Failure:** exit with a non-zero code. The model is told the tool failed, and is shown the end of stderr.

```python
# tools/inventory_lookup.py
import csv, json, sys

q = json.load(sys.stdin)["query"].lower()
rows = [r for r in csv.DictReader(open("inventory.csv")) if q in " ".join(r.values()).lower()]
for r in rows[:20]:
    print(f"{r['stock']}  {r['year']} {r['make']} {r['model']}  {r['color']}  ${r['price']}")
print(f"{len(rows)} match(es)" if rows else "no matches")
```
Test the program without a model:
```bash
cd tools && echo '{"query": "f-150"}' | python3 inventory_lookup.py
```

## 3. Switch it on
- Restart qConverse, or press **Engines → Refresh the model list**. The panel lists the tools it found, and says why any card was skipped.
- `python3 qconverse.py --tools-list` shows the same on the command line.
- The **Tools** checkbox in the page header turns all tools on or off.

Try it: copy `examples/tools/clock.json` and `clock.py` into `tools/`, then ask "what's today's date?".

## Which models can call tools
The model has to support tool calling, and so does the server:
- **Ollama** marks each model's capabilities. Models without tools show **no tools** in the list and are never sent tools.
- **llama.cpp** needs `--jinja`. **vLLM** needs `--enable-auto-tool-choice --tool-call-parser …` (see [MODELS.md](MODELS.md)).
- If a server refuses tools for a model, qConverse asks again without them and remembers.

Small models call tools less reliably than large ones. That is exactly what the records are for (next section).

## What gets recorded
Every call is saved in the chat's `.jsonl`:
```json
{"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "clock", "arguments": "{}"}}], ...}
{"role": "tool", "content": "Thursday 2026-12-03 18:22 CST", "tool_call_id": "call_1", "name": "clock", "exit": 0, "seconds": 0.04, ...}
{"role": "assistant", "content": "Today is Thursday, December 3.", ...}
```
That is the standard tool-calling format for fine-tuning. Conversations in which a model used **your** tools correctly (mark them **Gold**), plus your **Fix** corrections where it didn't, are how you teach a small local model to call your tools well.

## Safety rules for tools
- **A tool runs as you,** with your files and your network. Read every tool before you put it in the folder.
- **Read-only tools can use `"approval": "none"`.** Anything that writes, emails, posts, books or deletes should use `"approval": "ask"`.
- **Never put passwords or API keys in a card.** A tool that needs a key reads it from an environment variable or a local file that isn't in the repository.
- **Keep a tool narrow.** A tool that "runs any shell command" gives the model your whole computer. Make a tool that does one job.
- Records hold tool arguments and results. If a tool returns customer data, the records now contain customer data. See *Privacy* in the README.
- At most `tool_rounds` calls (8 by default) per answer. After that the model must answer with what it has.

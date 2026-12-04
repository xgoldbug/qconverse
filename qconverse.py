#!/usr/bin/env python3
"""qconverse.py — a private chat page for the local models you run, that saves every conversation as a training record.

qConverse serves a chat page on THIS computer (http://127.0.0.1:8170/). It talks to your own model servers ("engines":
Ollama, or anything OpenAI-compatible such as llama.cpp's llama-server, vLLM or LM Studio), and it saves every chat as a
training record: one JSON object per turn, plus a readable .txt twin.

Nothing is sent anywhere except to the engines you add (and, only if you set one, a mirror folder). Python 3.8 or newer,
built-in modules only. Nothing to install.

  python3 qconverse.py              start the page and open the browser
  python3 qconverse.py --selftest   check this copy on this computer (no model or network needed)
    --port N      page port (default 8170, or "port" in the settings file)
    --data DIR    where records and settings live (default: ./data beside this file, or $QCONVERSE_DATA)
    --prompt FILE system prompt file (default prompts/assistant.txt)
    --tools DIR   folder of tool cards (default ./tools beside this file; see docs/TOOLS.md)
    --no-open     do not open the browser
  set-up from the command line (the page's Engines panel does the same; see --help):
    --probe [HOST]  --engines  --add-engine NAME URL [--key K]  --remove-engine NAME
    --check-models [--only TEXT]  --hide MODEL [--reason WHY]  --show MODEL  --default-model MODEL  --tools-list

On the page:
  * Send / Stop; the reply appears while the model writes it
  * Fix last    the model rewrites its LAST answer with your correction; the old answer is kept as superseded
  * Gold / Note mark the last answer as checked, or attach a note to it
  * Seed        add text or a text file as [MATERIAL] for the next question
  * Drop last   remove the last exchange from the record (for something pasted by mistake)
  * Reset context  clear the model's memory of this chat; the record keeps everything
  * New chat / End & seal; lanes (topics written on every record, set in the settings file)
  * Engines     add or remove model servers; hide models you do not want in the list
  * Tools       when tool cards are in the tools folder and the model supports tool calling, the model may call
                them; every call and result is saved in the record (docs/TOOLS.md)

Records: <data>/chats/Chat<MMDD><x>.jsonl (+ .txt). Line 1 is role=system with the prompt's path and sha256
(the prompt is never stored as a training turn). Each turn carries node (this computer), by (who typed), lane, model
and engine. Tool calls are saved as assistant turns with tool_calls, followed by role=tool turns with the result.
Sealed with .sha256 files when the chat ends. Settings: <data>/qconverse.json.

The page is reachable from this computer only (127.0.0.1, a fresh token every start). The model can reach nothing
except the tools you put in the tools folder.
"""
import argparse, datetime, getpass, glob, hashlib, http.client, http.server, json, os, re, secrets, shutil
import shlex, signal, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.parse, urllib.request

TOOL = "qconverse.py"
VERSION = "1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
NODE = socket.gethostname().split(".")[0].lower() or "pc"
SEED_MAX = 60000            # characters of one piece of material
BODY_MAX = 5 * 1024 * 1024  # largest request the page may send
DEFAULTS = {
    "engines": [{"name": "local", "url": "http://127.0.0.1:11434", "kind": "ollama"}],
    "port": 8170,
    "ctx_cap": 32768,          # never ask an engine for a bigger context window than this
    "max_reply_tokens": 8192,
    "temperature": 0.4,
    "repeat_penalty": 1.05,
    "think_default": "off",    # thinking level preselected for a model that offers it
    "default_model": "qwen3.8:27b",
    "mirror_dir": "",          # also copy each record here after every turn (e.g. a shared folder on another computer)
    "blocked": {},             # model name -> reason; hidden from the list
    "lanes": ["general"],      # topics offered on the page and written on every record, e.g. ["sales", "service", "parts"]
    "tools_dir": "",           # folder of tool cards; empty = the "tools" folder beside this file (or --tools)
    "tool_rounds": 8,          # most tool calls the model may chain inside one answer
}
TOOL_OUT_MAX = 8000         # characters of a tool's output handed back to the model (and saved)
TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CORRECTION = "[CORRECTION] {note}\nRewrite your previous answer in full with this correction applied. Output only the corrected answer."


class UserError(Exception):
    """A problem to show the person at the page, in plain words."""


class EngineError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg); self.status = status


class Stopped(Exception):
    pass


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_text(s): return sha_bytes(s.encode("utf-8"))


def atomic_write(path, text):
    """Write the whole file, then swap it in. Retries: on Windows a scanner may hold the old file for a moment."""
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f: f.write(text)
    for i in range(8):
        try: os.replace(tmp, path); return
        except PermissionError:
            if i == 7: raise
            time.sleep(0.15)


# ---------------------------------------------------------------- engines
NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # engines are on your own network: never via a web proxy


def http_json(url, body=None, timeout=8, key=None):
    h = {"Content-Type": "application/json"}
    if key: h["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=h)
    with NOPROXY.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def clean_url(u):
    u = (u or "").strip().rstrip("/")
    if u and "://" not in u: u = "http://" + u
    for tail in ("/api/chat", "/api/tags", "/api", "/v1/chat/completions", "/v1/models", "/v1"):
        if u.endswith(tail): u = u[:-len(tail)]
    p = urllib.parse.urlsplit(u)
    if p.scheme not in ("http", "https") or not p.hostname: raise UserError("That is not an address like http://192.168.1.50:11434")
    return u.rstrip("/")


def detect_kind(url, key=None):
    try:
        if isinstance(http_json(url + "/api/tags", timeout=5).get("models"), list): return "ollama"
    except Exception: pass
    try:
        if isinstance(http_json(url + "/v1/models", timeout=5, key=key).get("data"), list): return "openai"
    except Exception as x:
        raise UserError(f"Nothing answered at {url} as Ollama (/api/tags) or as an OpenAI-compatible server (/v1/models): {plain(x)}")
    raise UserError(f"{url} answered, but not like Ollama or an OpenAI-compatible server.")


def plain(x):
    """One readable line for an exception."""
    if isinstance(x, (UserError, EngineError)): return str(x)
    if isinstance(x, urllib.error.HTTPError): return f"HTTP {x.code} {x.reason}"
    r = getattr(x, "reason", None)
    if isinstance(x, urllib.error.URLError) and r is not None: x = r if isinstance(r, Exception) else Exception(str(r))
    if isinstance(x, (ConnectionRefusedError,)): return "connection refused (nothing is listening there)"
    if isinstance(x, (socket.timeout, TimeoutError)): return "no answer in time"
    return f"{type(x).__name__}: {x}"


# ---------------------------------------------------------------- tools (docs/TOOLS.md)
def load_tools(folder):
    """Read every *.json tool card in the folder. Returns (tools by name, problems as plain sentences)."""
    tools, problems = {}, []
    if not folder or not os.path.isdir(folder): return tools, problems
    for p in sorted(glob.glob(os.path.join(folder, "*.json"))):
        f = os.path.basename(p)
        try:
            with open(p, encoding="utf-8") as fh: c = json.load(fh)
            if not isinstance(c, dict): raise ValueError("not a JSON object")
            name = str(c.get("name") or "")
            if not TOOL_NAME.match(name): raise ValueError("name must be 1-64 letters, digits, _ or -")
            if name in tools: raise ValueError(f"a second card named {name}")
            desc = str(c.get("description") or "").strip()
            if not desc: raise ValueError("no description (the model needs one to know when to use it)")
            params = c.get("parameters") or {"type": "object", "properties": {}}
            if not isinstance(params, dict) or params.get("type") != "object": raise ValueError('"parameters" must be a JSON Schema with "type": "object"')
            run = c.get("run")
            cmd = shlex.split(run) if isinstance(run, str) else [str(x) for x in run] if isinstance(run, list) else []
            if not cmd: raise ValueError('"run" must be the command to start, e.g. "python3 my_tool.py"')
            approval = str(c.get("approval") or "none")
            if approval not in ("none", "ask"): raise ValueError('"approval" must be "none" or "ask"')
            timeout = max(1, min(int(c.get("timeout") or 30), 600))
            tools[name] = {"name": name, "description": desc[:1000], "parameters": params, "cmd": cmd, "approval": approval,
                           "timeout": timeout, "card": f, "dir": folder}
        except Exception as x:
            problems.append(f"tool card {f} skipped: {plain(x)}")
    return tools, problems


def tool_specs(tools):
    """The cards in the standard function-calling shape that Ollama and OpenAI-compatible servers accept."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tools.values()]


def run_tool(t, args):
    """Run one tool: arguments as JSON on stdin, the answer is whatever it prints. Returns (output, exit code, seconds)."""
    t0 = time.time()
    try:
        p = subprocess.run(t["cmd"], input=json.dumps(args, ensure_ascii=False), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", cwd=t["dir"], timeout=t["timeout"])
        out, code = p.stdout, p.returncode
        if code != 0: out = f"[the tool failed with exit code {code}]\n" + (p.stderr or "")[-1500:] + ("\n" + out if out else "")
    except subprocess.TimeoutExpired:
        out, code = f"[the tool did not finish within {t['timeout']} seconds and was stopped]", -1
    except OSError as x:
        out, code = f"[the tool could not be started: {plain(x)}]", -1
    out = out.strip() or "[the tool printed nothing]"
    if len(out) > TOOL_OUT_MAX: out = out[:TOOL_OUT_MAX] + f"\n[cut: the tool printed {len(out):,} characters; only the first {TOOL_OUT_MAX:,} are shown]"
    return out, code, round(time.time() - t0, 2)


def parse_args(raw):
    """Tool arguments arrive as a dict (Ollama) or a JSON string (OpenAI-compatible). Returns (dict, problem or None)."""
    if isinstance(raw, dict): return raw, None
    try:
        d = json.loads(raw or "{}")
        return (d, None) if isinstance(d, dict) else ({}, "the arguments were not a JSON object")
    except Exception:
        return {}, "the arguments were not valid JSON"


def list_models(eng):
    if eng["kind"] == "ollama":
        d = http_json(eng["url"] + "/api/tags", timeout=6)
        return [{"name": m["name"], "size": m.get("size") or 0} for m in d.get("models", []) if "embed" not in m["name"]]
    d = http_json(eng["url"] + "/v1/models", timeout=6, key=eng.get("key"))
    out = []
    for m in d.get("data", []):
        ctx = m.get("max_model_len") or (m.get("meta") or {}).get("n_ctx_train")
        if "embed" not in str(m.get("id", "")): out.append({"name": str(m.get("id")), "size": 0, "ctx": int(ctx) if ctx else None})
    return out


def model_info(eng, m):
    """{'ctx': int|None, 'caps': set|None, 'levels': [thinking levels as words]}"""
    if eng["kind"] != "ollama":
        return {"ctx": m.get("ctx") or eng.get("ctx"), "caps": None, "levels": ["off", "on"]}
    try:
        j = http_json(eng["url"] + "/api/show", {"model": m["name"], "name": m["name"]}, timeout=10)
    except Exception:
        return {"ctx": None, "caps": None, "levels": ["off", "on"]}
    ctx = [v for k, v in (j.get("model_info") or {}).items() if k.endswith(".context_length")]
    caps = set(j["capabilities"]) if isinstance(j.get("capabilities"), list) else None
    vals = (j.get("thinking") or {}).get("values")
    if vals is not None: lv = ["on" if v is True else "off" if v is False else str(v) for v in vals]
    elif caps is None or "thinking" in caps: lv = ["off", "on"]
    else: lv = ["off"]
    order = ["off", "low", "medium", "on", "high", "xhigh", "max"]
    lv = [x for x in order if x in lv] + sorted(set(lv) - set(order))
    return {"ctx": int(ctx[0]) if ctx else None, "caps": caps, "levels": lv or ["off"]}


def stream_lines(eng, path, body, st, timeout=900):
    """POST and yield the reply line by line. st['conn'] lets Stop cut the connection from another thread."""
    u = urllib.parse.urlsplit(eng["url"])
    C = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = C(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)
    h = {"Content-Type": "application/json"}
    if eng.get("key"): h["Authorization"] = "Bearer " + eng["key"]
    st["conn"] = conn
    try:
        try:
            conn.request("POST", (u.path.rstrip("/") + path), json.dumps(body).encode(), h)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as x:
            if st.get("stop"): raise Stopped()
            raise EngineError(0, f"could not reach engine {eng['name']} at {eng['url']}: {plain(x)}")
        if resp.status != 200:
            raw = resp.read(20000).decode("utf-8", "replace")
            try:
                e = json.loads(raw).get("error"); msg = e.get("message") if isinstance(e, dict) else e
            except Exception: msg = None
            raise EngineError(resp.status, f"engine {eng['name']} refused ({resp.status}): {msg or raw[:300] or resp.reason}")
        while True:
            try: line = resp.readline()
            except (OSError, http.client.HTTPException, ValueError) as x:
                if st.get("stop"): raise Stopped()
                raise EngineError(0, f"the connection to engine {eng['name']} broke mid-reply: {plain(x)}")
            if st.get("stop"): raise Stopped()
            if not line: return
            yield line
    finally:
        st["conn"] = None
        try: conn.close()
        except Exception: pass


def _take(st, piece, thinking):
    if thinking:
        st["think_chars"] += len(piece); st["think"] = (st["think"] + piece)[-1500:]
    else:
        st["text"] += piece


def ollama_chat(eng, model, msgs, level, info, opts, st, tools=None):
    body = {"model": model, "messages": msgs, "stream": True,
            "options": {"num_ctx": opts["num_ctx"], "num_predict": opts["num_predict"],
                        "temperature": opts["temperature"], "repeat_penalty": opts["repeat_penalty"]}}
    if (info["caps"] is None or "thinking" in info["caps"]) and not info.get("nothink"):
        body["think"] = False if level == "off" else True if level == "on" else level
    if tools and not info.get("notools"): body["tools"] = tools
    def run():
        out = {"content": "", "done_reason": None, "prompt_tokens": None, "out_tokens": None, "calls": []}
        for raw in stream_lines(eng, "/api/chat", body, st):
            raw = raw.strip()
            if not raw: continue
            j = json.loads(raw)
            if j.get("error"): raise EngineError(0, f"engine {eng['name']}: {j['error']}")
            m = j.get("message") or {}
            if m.get("thinking"): _take(st, m["thinking"], True)
            if m.get("content"): _take(st, m["content"], False); out["content"] += m["content"]
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                out["calls"].append({"id": tc.get("id") or f"call_{len(out['calls']) + 1}", "name": str(fn.get("name") or ""), "raw": fn.get("arguments")})
            if j.get("done"):
                out.update(done_reason=j.get("done_reason"), prompt_tokens=j.get("prompt_eval_count"), out_tokens=j.get("eval_count"))
        return out
    try: return run()
    except EngineError as x:
        if x.status == 400 and "think" in body and "think" in str(x).lower():
            info["nothink"] = True; del body["think"]; return ollama_chat(eng, model, msgs, level, info, opts, st, tools)   # no thinking switch
        if x.status == 400 and "tools" in body and "tool" in str(x).lower():
            info["notools"] = True; return ollama_chat(eng, model, msgs, level, info, opts, st, None)      # this model cannot call tools
        raise


def openai_chat(eng, model, msgs, level, info, opts, st, tools=None):
    body = {"model": model, "messages": msgs, "stream": True, "max_tokens": opts["num_predict"],
            "temperature": opts["temperature"], "stream_options": {"include_usage": True}}
    if not eng.get("no_template_kwargs"): body["chat_template_kwargs"] = {"enable_thinking": level != "off"}
    if tools and not info.get("notools"): body["tools"] = tools
    def run():
        out = {"content": "", "done_reason": None, "prompt_tokens": None, "out_tokens": None, "calls": []}
        parts = {}      # streamed tool calls arrive in pieces, keyed by index
        for raw in stream_lines(eng, "/v1/chat/completions", body, st):
            raw = raw.strip()
            if not raw.startswith(b"data:"): continue
            raw = raw[5:].strip()
            if raw == b"[DONE]": break
            j = json.loads(raw)
            if j.get("error"): raise EngineError(0, f"engine {eng['name']}: {j['error']}")
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                r = d.get("reasoning_content") or d.get("reasoning")
                if r: _take(st, r, True)
                if d.get("content"): _take(st, d["content"], False); out["content"] += d["content"]
                for tc in d.get("tool_calls") or []:
                    slot = parts.setdefault(tc.get("index", len(parts)), {"id": "", "name": "", "raw": ""})
                    fn = tc.get("function") or {}
                    if tc.get("id"): slot["id"] = tc["id"]
                    if fn.get("name"): slot["name"] += fn["name"]
                    if fn.get("arguments"): slot["raw"] += fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                if ch.get("finish_reason"): out["done_reason"] = ch["finish_reason"]
            u = j.get("usage") or {}
            if u: out.update(prompt_tokens=u.get("prompt_tokens"), out_tokens=u.get("completion_tokens"))
        out["calls"] = [{"id": c["id"] or f"call_{i + 1}", "name": c["name"], "raw": c["raw"]} for i, (_, c) in enumerate(sorted(parts.items()))]
        return out
    try: return run()
    except EngineError as x:
        if x.status in (400, 422) and "tools" in body and "tool" in str(x).lower():
            info["notools"] = True; return openai_chat(eng, model, msgs, level, info, opts, st, None)      # server or model has no tool calling
        if x.status in (400, 422) and "chat_template_kwargs" in body:
            eng["no_template_kwargs"] = True; return openai_chat(eng, model, msgs, level, info, opts, st, tools)
        raise


# ---------------------------------------------------------------- one chat
class Chat:
    def __init__(self, app, eng, model, info, by):
        self.app, self.eng, self.model, self.info = app, eng, model, info
        self.engine, self.by0 = eng["name"], by
        self.items, self.pending, self.sealed = [], [], False
        self.created = now()
        self.num_ctx = min(app.cfg["ctx_cap"], info.get("ctx") or app.cfg["ctx_cap"])
        self.prompt_tokens = 0
        with open(app.prompt, "rb") as f: raw = f.read()
        self.prompt_sha = sha_bytes(raw)
        self.system = raw.decode("utf-8", "replace").rstrip() + f"\n\nToday is {datetime.date.today():%A, %Y-%m-%d}.\n"
        self.name, self.jsonl, self.txt = app.new_chat_files()
        self.flush()

    # ---- the record
    def records(self):
        base = {"chat": self.name, "model": self.model}
        def rec(ts, role, content, by, **kw):
            d = {"ts": ts}; d.update(base); d.update(role=role, content=content, node=NODE, by=by, engine=self.engine); d.update(kw); return d
        out = [rec(self.created, "system", "", self.by0, system_pack=self.app.prompt, system_sha256=self.prompt_sha,
                   system_sent_sha256=sha_text(self.system), tool=TOOL, format="messages-jsonl-v1",
                   claude_output_in_training=False, num_ctx=self.num_ctx, engine_kind=self.eng["kind"])]
        for it in self.items:
            if it["type"] == "reset":
                out.append(rec(it["ts"], "context_reset", f"context reset: the model no longer sees the {it['cleared']} earlier messages of this chat (all still saved here)", it["by"]))
                continue
            kw = {"lane": it["lane"], "effort": it["effort"]}
            if it["material"]: kw["material"] = it["material"]
            if it.get("unanswered"): kw["unanswered"] = True
            if it.get("stopped"): kw["stopped"] = True
            out.append(rec(it["ts"], "user", it["content"], it["by"], **kw))
            for a in it["answers"]:
                for stp in a.get("steps") or []:
                    sk = {"lane": it["lane"], **({"superseded": True} if a.get("superseded") else {})}
                    out.append(rec(stp["ts"], "assistant", stp["content"], it["by"], **sk, tool_calls=[
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"] if isinstance(c["args"], str) else json.dumps(c["args"], ensure_ascii=False)}}
                        for c in stp["calls"]]))
                    for c in stp["calls"]:
                        out.append(rec(stp["ts"], "tool", c["result"], it["by"], **sk, tool_call_id=c["id"], name=c["name"], exit=c["exit"], seconds=c["seconds"],
                                       **({"approved": c["approved"]} if "approved" in c else {})))
                kw = {"lane": it["lane"], "seconds": a["seconds"], "out_tokens": a["out_tokens"]}
                for k in ("superseded", "correction", "notes", "fixed_from", "cut_off"):
                    if a.get(k): kw[k] = a[k]
                out.append(rec(a["ts"], "assistant", a["content"], it["by"], **kw))
        return out

    def readable(self):
        L = [f"qConverse {NODE}  user={self.by0}  {self.created}  model={self.model}  engine={self.engine}  prompt_sha={self.prompt_sha[:12]}", ""]
        n = 0
        for it in self.items:
            if it["type"] == "reset": L += [f"--- context reset {it['ts']} ---", ""]; continue
            n += 1
            L.append(f"--- {n} [{it['lane']}] {it['ts']} {it['by']} ---")
            for m in it["material"]: L.append(f"MATERIAL: {m['name']} ({m['chars']:,} characters; the full text is in the .jsonl)")
            L += [f"USER: {it['text']}", ""]
            final = [a for a in it["answers"] if not a.get("superseded")]
            old = [a for a in it["answers"] if a.get("superseded")]
            if final:
                for stp in final[-1].get("steps") or []:
                    for c in stp["calls"]:
                        res = c["result"].replace("\n", " ")
                        L.append(f"TOOL: {c['name']}({c['args'] if isinstance(c['args'], str) else json.dumps(c['args'], ensure_ascii=False)}) -> {res[:200]}{'…' if len(res) > 200 else ''}")
                L.append(f"ASSISTANT: {final[-1]['content']}")
                if final[-1].get("notes"): L.append(f"NOTES: {'; '.join(final[-1]['notes'])}")
            else:
                L.append("ASSISTANT: (no answer: " + ("stopped" if it.get("stopped") else "the engine failed") + ")")
            for a in old: L.append(f"CORRECTED: {a['correction']}  (the earlier answer is kept in the .jsonl as superseded)")
            L.append("")
        return "\n".join(L) + "\n"

    def flush(self):
        atomic_write(self.jsonl, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.records()))
        atomic_write(self.txt, self.readable())
        self.app.mirror([self.jsonl, self.txt])

    # ---- what the model sees
    def exchanges(self): return [it for it in self.items if it["type"] == "ex"]

    def messages(self):
        start = max([i for i, it in enumerate(self.items) if it["type"] == "reset"] or [-1]) + 1
        m = [{"role": "system", "content": self.system}]
        for it in self.items[start:]:
            if it["type"] != "ex" or it.get("unanswered") or not it["answers"]: continue
            m += [{"role": "user", "content": it["content"]}, {"role": "assistant", "content": self.final(it)["content"]}]
        return m

    @staticmethod
    def final(it):
        for a in reversed(it["answers"]):
            if not a.get("superseded"): return a

    def last_answered(self):
        for it in reversed(self.exchanges()):
            if it["answers"] and not it.get("unanswered"): return it

    def fits(self, msgs):
        need = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) for m in msgs) // 3 + 8 * len(msgs)
        if need > self.num_ctx - 256:
            raise UserError(f"Context full: this chat no longer fits {self.model}'s {self.num_ctx:,}-token window. "
                            f"Press Reset context (the record keeps everything) or New chat, or seed less material.")

    def generate(self, msgs, level, by=""):
        app, st = self.app, self.app.status
        self.fits(msgs)
        opts = {"num_ctx": self.num_ctx, "num_predict": max(256, min(app.cfg["max_reply_tokens"], self.num_ctx // 2)),
                "temperature": app.cfg["temperature"], "repeat_penalty": app.cfg["repeat_penalty"]}
        call = ollama_chat if self.eng["kind"] == "ollama" else openai_chat
        if level not in self.info["levels"]: level = "off"
        caps = self.info.get("caps")
        tools = app.tools if app.tools_on and not self.info.get("notools") and (caps is None or "tools" in caps) else {}
        specs = tool_specs(tools) if tools else None
        msgs, steps, rounds = list(msgs), [], max(0, int(app.cfg.get("tool_rounds") or 0))
        st.update(text="", think="", think_chars=0)
        t0 = time.time()
        for rnd in range(rounds + 1):
            r = call(self.eng, self.model, msgs, level, self.info, opts, st, specs if rnd < rounds else None)
            if not (r["calls"] and specs and rnd < rounds): break
            step = {"ts": now(), "content": r["content"], "calls": []}
            ollama = self.eng["kind"] == "ollama"
            parsed = [(c, *parse_args(c["raw"])) for c in r["calls"]]
            msgs.append({"role": "assistant", "content": r["content"] or "",
                         "tool_calls": [{"function": {"name": c["name"], "arguments": a}} if ollama else
                                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["raw"] if isinstance(c["raw"], str) else json.dumps(a)}}
                                        for c, a, _ in parsed]})
            for c, args, problem in parsed:
                t, approved = tools.get(c["name"]), None
                if not t: out, code, secs = f"[there is no tool called {c['name']!r}; the tools are: {', '.join(tools)}]", -1, 0
                elif problem: out, code, secs = f"[{problem}; call {c['name']} again with a JSON object that fits its parameters]", -1, 0
                else:
                    if t["approval"] == "ask":
                        approved = app.ask_approval(t, args)
                    if approved is False:
                        out, code, secs = "[declined by the person at the page. Do not call it again with a variation; answer without it, or ask them.]", -1, 0
                    else:
                        st["op"] = f"running tool {t['name']}"
                        out, code, secs = run_tool(t, args)
                        st["op"] = "thinking"
                if st.get("stop"): raise Stopped()
                step["calls"].append({"id": c["id"], "name": c["name"], "args": args if not problem else c["raw"], "result": out, "exit": code,
                                      "seconds": secs, **({"approved": approved} if approved is not None else {})})
                app.log({"event": "tool_call", "chat": self.name, "tool": c["name"], "exit": code, "seconds": secs, "args_sha256": sha_text(json.dumps(args, sort_keys=True))})
                msgs.append({"role": "tool", "content": out, "tool_name": c["name"]} if ollama else {"role": "tool", "tool_call_id": c["id"], "content": out})
            steps.append(step)
            st.update(text="", think="", think_chars=0)
            self.fits(msgs)
        if not r["content"].strip() and level != "off":
            app.log({"event": "empty_reply_retry", "chat": self.name, "done_reason": r["done_reason"], "thinking_chars": st["think_chars"]})
            st.update(text="", think="", think_chars=0, op="empty reply, trying once more with thinking off")
            r = call(self.eng, self.model, msgs, "off", self.info, opts, st)
        if not r["content"].strip():
            raise UserError(f"{self.model} returned an empty reply. Try again, or pick another model.")
        if r["prompt_tokens"]: self.prompt_tokens = r["prompt_tokens"] + (r["out_tokens"] or 0)
        a = {"ts": now(), "content": r["content"], "seconds": round(time.time() - t0, 1), "out_tokens": r["out_tokens"]}
        if r["done_reason"] == "length": a["cut_off"] = True
        if steps: a["steps"] = steps
        return a

    # ---- actions
    def ask(self, text, lane, by, level):
        seeds, self.pending = self.pending, []
        content = "".join(f"[MATERIAL {s['name']}]\n{s['content']}\n[/MATERIAL]\n\n" for s in seeds) + text
        it = {"type": "ex", "ts": now(), "lane": lane, "by": by, "text": text, "content": content, "effort": level, "answers": [],
              "material": [{"name": s["name"], "sha256": s["sha256"], "chars": s["chars"]} for s in seeds]}
        msgs = self.messages() + [{"role": "user", "content": content}]
        self.items.append(it); self.flush()
        self.app.log({"event": "user", "chat": self.name, "sha256": sha_text(content), "lane": lane})
        try:
            a = self.generate(msgs, level)
        except BaseException as x:
            it["unanswered"] = True; self.pending = seeds + self.pending      # the material waits for the retry
            if isinstance(x, Stopped): it["stopped"] = True
            self.flush(); raise
        it["answers"].append(a); self.flush()
        self.app.log({"event": "assistant", "chat": self.name, "sha256": sha_text(a["content"]), "seconds": a["seconds"]})

    def fix(self, note, level):
        it = self.last_answered()
        if not it: raise UserError("There is no answer to fix yet.")
        old = self.final(it)
        a = self.generate(self.messages() + [{"role": "user", "content": CORRECTION.format(note=note)}], level)
        old["superseded"] = True; old["correction"] = note; a["fixed_from"] = old["ts"]
        it["answers"].append(a); self.flush()
        self.app.log({"event": "fix", "chat": self.name, "sha256": sha_text(a["content"])})

    def note(self, text):
        it = self.last_answered()
        if not it: return False
        self.final(it).setdefault("notes", []).append(text); self.flush(); return True

    def seed(self, name, text):
        name = re.sub(r"[\r\n\[\]]+", " ", str(name or "pasted text")).strip()[:120] or "pasted text"
        content = text[:SEED_MAX]
        self.pending.append({"name": name, "content": content, "sha256": sha_text(content), "chars": len(content)})
        self.app.log({"event": "seed", "chat": self.name, "name": name, "sha256": sha_text(content), "chars": len(content), "orig_chars": len(text)})
        return {"name": name, "chars": len(content), "truncated": len(text) > SEED_MAX}

    def drop(self):
        ex = self.exchanges()
        if not ex: return False
        self.items.remove(ex[-1]); self.flush()
        self.app.log({"event": "drop_last", "chat": self.name, "left": len(ex) - 1}); return True

    def reset(self, by):
        n = len(self.messages()) - 1
        self.items.append({"type": "reset", "ts": now(), "cleared": n, "by": by}); self.prompt_tokens = 0; self.flush()
        self.app.log({"event": "context_reset", "chat": self.name, "cleared": n}); return n

    def seal(self):
        if self.sealed: return
        self.flush(); made = []
        for p in (self.jsonl, self.txt):
            with open(p, "rb") as f: h = sha_bytes(f.read())
            try:
                with open(p + ".sha256", "x", encoding="utf-8", newline="\n") as f: f.write(f"{h}  {os.path.basename(p)}\n")
                made.append(p + ".sha256")
            except FileExistsError: pass
            self.app.log({"event": "chat_sealed", "path": p, "sha256": h})
        self.app.mirror(made); self.sealed = True

    def turns(self):
        out = []
        for it in self.items:
            if it["type"] == "reset":
                out.append({"role": "context_reset", "content": f"context reset: {it['cleared']} earlier messages cleared from the model's view (still in the record)", "ts": it["ts"]}); continue
            out.append({"role": "user", "content": it["text"], "ts": it["ts"], "lane": it["lane"], "by": it["by"], "effort": it["effort"],
                        "material": [{"name": m["name"], "chars": m["chars"]} for m in it["material"]],
                        "unanswered": bool(it.get("unanswered")), "stopped": bool(it.get("stopped"))})
            for a in it["answers"]:
                out.append({"role": "assistant", "content": a["content"], "ts": a["ts"], "seconds": a["seconds"], "superseded": bool(a.get("superseded")),
                            "correction": a.get("correction"), "notes": a.get("notes") or [], "cut_off": bool(a.get("cut_off")),
                            "tools": [{"name": c["name"], "args": (c["args"] if isinstance(c["args"], str) else json.dumps(c["args"], ensure_ascii=False))[:300],
                                       "result": c["result"][:400], "exit": c["exit"], "approved": c.get("approved")}
                                      for stp in a.get("steps") or [] for c in stp["calls"]]})
        return out


# ---------------------------------------------------------------- the app
class App:
    def __init__(self, base, port=None, prompt=None, tools_dir=None):
        self.base = os.path.abspath(base)
        self.chats, self.logdir = os.path.join(self.base, "chats"), os.path.join(self.base, "log")
        for d in (self.chats, self.logdir): os.makedirs(d, exist_ok=True)
        self.cfgfile = os.path.join(self.base, "qconverse.json")
        self.cfg_note = None
        self.cfg = self.load_cfg()
        self.port = int(port or self.cfg.get("port") or DEFAULTS["port"])
        cands = [prompt] if prompt else [os.path.join(self.base, "prompts", "assistant.txt"), os.path.join(HERE, "prompts", "assistant.txt")]
        self.prompt = next((os.path.abspath(p) for p in cands if p and os.path.isfile(p)), None)
        if not self.prompt: raise SystemExit("system prompt file not found: " + " or ".join(str(c) for c in cands))
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.status = {"busy": False, "op": "", "since": 0.0, "error": None, "text": "", "think": "", "think_chars": 0, "stop": False, "conn": None, "mirror": None, "approve": None}
        self.tools_dir = os.path.abspath(os.path.expanduser(tools_dir or self.cfg.get("tools_dir") or os.path.join(HERE, "tools")))
        self.tools, self.tool_problems = load_tools(self.tools_dir)
        self.tools_on = True
        self.cur = None
        self.info, self.models, self.engine_state = {}, [], {}
        try: login = getpass.getuser()
        except Exception: login = ""
        self.default_by = re.sub(r"[^\w .@-]", "", login or "")[:40] or "staff"

    # ---- settings
    def load_cfg(self):
        cfg = json.loads(json.dumps(DEFAULTS))
        if not os.path.exists(self.cfgfile):
            try: cfg["engines"][0]["name"] = self.engine_name(NODE)      # first engine = this computer's own Ollama, under its own name
            except UserError: pass
            atomic_write(self.cfgfile, json.dumps(cfg, indent=2) + "\n"); return cfg
        try:
            with open(self.cfgfile, encoding="utf-8") as f: user = json.load(f)
            if not isinstance(user, dict): raise ValueError("not a JSON object")
        except Exception as x:      # never overwrite a file someone edited by hand; run on the defaults and say so
            self.cfg_note = f"The settings file could not be read ({plain(x)}); running on the defaults and leaving the file alone: {self.cfgfile}"
            self.read_only_cfg = True; return cfg
        cfg.update({k: v for k, v in user.items() if k in DEFAULTS})
        engs = []
        for e in cfg["engines"] if isinstance(cfg["engines"], list) else []:
            try: engs.append({"name": self.engine_name(e["name"]), "url": clean_url(e["url"]), "kind": e.get("kind") if e.get("kind") in ("ollama", "openai") else "ollama",
                              **({"key": str(e["key"])} if e.get("key") else {}), **({"ctx": int(e["ctx"])} if e.get("ctx") else {})})
            except Exception: self.cfg_note = f"One engine in the settings file was skipped (bad name or address): {e!r}"[:300]
        cfg["engines"] = engs
        for k in ("ctx_cap", "max_reply_tokens", "port"):
            try: cfg[k] = int(cfg[k])
            except Exception: cfg[k] = DEFAULTS[k]
        cfg["ctx_cap"] = max(2048, cfg["ctx_cap"])
        for k in ("temperature", "repeat_penalty"):
            try: cfg[k] = float(cfg[k])
            except Exception: cfg[k] = DEFAULTS[k]
        if not isinstance(cfg["blocked"], dict): cfg["blocked"] = {}
        lanes = [re.sub(r"[^\w .-]", "", str(x)).strip().lower()[:40] for x in cfg["lanes"]] if isinstance(cfg["lanes"], list) else []
        cfg["lanes"] = [x for x in lanes if x] or ["general"]
        try: cfg["tool_rounds"] = max(0, min(int(cfg["tool_rounds"]), 30))
        except Exception: cfg["tool_rounds"] = DEFAULTS["tool_rounds"]
        return cfg

    def save_cfg(self):
        if getattr(self, "read_only_cfg", False): raise UserError("The settings file is unreadable, so it is not being overwritten. Fix or rename it, then restart: " + self.cfgfile)
        atomic_write(self.cfgfile, json.dumps(self.cfg, indent=2) + "\n")

    @staticmethod
    def engine_name(s):
        s = re.sub(r"[^a-z0-9-]", "", str(s or "").lower())[:24]
        if not s: raise UserError("Give the engine a short name using letters, digits and dashes, like gpu-box.")
        return s

    def engine(self, name):
        for e in self.cfg["engines"]:
            if e["name"] == name: return e

    # ---- log, files, mirror
    def log(self, event):
        try:
            with open(os.path.join(self.logdir, f"qconverse_log_{datetime.datetime.now():%m%d}.jsonl"), "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"ts": now(), **event}, ensure_ascii=False) + "\n")
        except OSError: pass

    def new_chat_files(self):
        """Chat<MMDD><letter>: a letter is taken only if no file of that name exists in any form."""
        mmdd = datetime.datetime.now().strftime("%m%d")
        for x in "abcdefghijklmnopqrstuvwxyz":
            base = os.path.join(self.chats, f"Chat{mmdd}{x}")
            if glob.glob(glob.escape(base) + ".*"): continue
            try: os.close(os.open(base + ".jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
            except FileExistsError: continue
            self.log({"event": "chat_file", "path": base + ".jsonl"})
            return os.path.basename(base), base + ".jsonl", base + ".txt"
        raise UserError("There are already 26 chats today (Chat<MMDD>a to z). Continue in the open chat, or start again tomorrow.")

    def mirror(self, paths):
        d = self.cfg.get("mirror_dir")
        if not d or not paths: return
        try:
            if not os.path.isdir(d): raise OSError("the folder is not there")
            for p in paths: shutil.copy2(p, os.path.join(d, os.path.basename(p)))
            self.status["mirror"] = None
        except Exception as x:
            self.status["mirror"] = f"mirror copy to {d} failed: {plain(x)}"

    # ---- models
    def refresh_models(self, clear=False):
        if clear: self.info.clear()
        self.reload_tools()
        res = {}
        def one(e):
            try:
                rows = []
                for m in list_models(e):
                    k = (e["name"], e["url"], m["name"])
                    if k not in self.info: self.info[k] = model_info(e, m)
                    rows.append((m, self.info[k]))
                res[e["name"]] = (rows, None)
            except Exception as x:
                res[e["name"]] = ([], plain(x))
        ts = [threading.Thread(target=one, args=(e,), daemon=True) for e in self.cfg["engines"]]
        for t in ts: t.start()
        for t in ts: t.join(60)
        models, state = [], {}
        for e in self.cfg["engines"]:
            rows, err = res.get(e["name"], ([], "no answer in time"))
            state[e["name"]] = {"ok": err is None, "err": err, "models": len(rows)}
            for m, i in sorted(rows, key=lambda r: (r[0]["name"] != self.cfg["default_model"], r[0]["name"])):
                if m["name"] in self.cfg["blocked"]: continue
                bits = [f"{min(self.cfg['ctx_cap'], i['ctx'] or self.cfg['ctx_cap']) // 1024}k ctx"]
                if m["size"]: bits.append(f"{m['size'] / 1e9:.0f} GB")
                if i["levels"] == ["off"]: bits.append("no thinking")
                if i.get("caps") is not None and "tools" not in i["caps"] or i.get("notools"): bits.append("no tools")
                d = self.cfg["think_default"]
                models.append({"name": m["name"], "engine": e["name"], "label": " · ".join(bits), "think": i["levels"],
                               "think_default": d if d in i["levels"] else "off" if "off" in i["levels"] else i["levels"][0]})
        self.models, self.engine_state = models, state
        return models

    def models_view(self, refresh=True, clear=False):
        if refresh or not self.models: self.refresh_models(clear)
        return {"models": self.models, "lanes": list(self.cfg["lanes"]), "default_by": self.default_by, "default_model": self.cfg["default_model"],
                "tools": sorted(self.tools), "tools_dir": self.tools_dir, "tool_problems": self.tool_problems, "tools_on": self.tools_on,
                "engines": [{"name": e["name"], "url": e["url"], "kind": e["kind"], **self.engine_state.get(e["name"], {"ok": False, "err": "not checked yet", "models": 0})} for e in self.cfg["engines"]],
                "blocked": [{"name": n, "reason": r} for n, r in sorted(self.cfg["blocked"].items())],
                "note": self.cfg_note, "settings_file": self.cfgfile, "mirror_dir": self.cfg.get("mirror_dir") or ""}

    def open_chat(self, b):
        eng, name = self.engine(str(b.get("engine") or "")), str(b.get("model") or "")
        if not self.models: self.refresh_models()
        if not eng or not any(m["name"] == name and m["engine"] == eng["name"] for m in self.models):
            raise UserError("Pick a model first. If the list is empty, press Engines and add the address of your model server.")
        info = self.info.get((eng["name"], eng["url"], name)) or {"ctx": None, "caps": None, "levels": ["off", "on"]}
        if self.cur: self.cur.seal()
        self.status["error"] = None
        self.cur = Chat(self, eng, name, info, self.who(b))
        self.log({"event": "chat_open", "chat": self.cur.name, "model": name, "engine": eng["name"], "num_ctx": self.cur.num_ctx})
        return self.cur

    def who(self, b): return re.sub(r"[^\w .@-]", "", str(b.get("by") or ""))[:40].strip() or self.default_by
    @staticmethod
    def lane(b): return re.sub(r"[^\w .-]", "", str(b.get("lane") or ""))[:40].strip().lower() or "general"

    def view(self):
        st, c = self.status, self.cur
        v = {"busy": st["busy"], "op": st["op"], "elapsed": round(time.time() - st["since"]) if st["busy"] else 0, "last_error": st["error"],
             "mirror_error": st["mirror"], "records_dir": self.chats, "chat": None, "turns": [], "pending": [],
             "live": {"text": st["text"], "think": st["think"], "think_chars": st["think_chars"]} if st["busy"] else {},
             "approve": {k: v for k, v in st["approve"].items() if k in ("id", "tool", "args")} if st.get("approve") else None,
             "tools_on": self.tools_on, "tools": len(self.tools)}
        if c:
            v.update(chat=c.name, model=c.model, engine=c.engine, context=c.prompt_tokens, num_ctx=c.num_ctx, turns=c.turns(),
                     pending=[{"name": s["name"], "chars": s["chars"]} for s in c.pending])
        return v

    def worker(self, fn):
        st = self.status
        try: fn()
        except Stopped: self.log({"event": "stopped"})
        except Exception as x:
            st["error"] = plain(x); self.log({"event": "turn_error", "error": st["error"][:500]})
        finally:
            st.update(busy=False, op="", text="", think="", think_chars=0, conn=None, stop=False, approve=None); self.lock.release()

    def ask_approval(self, t, args):
        """A tool whose card says "approval": "ask" waits here until the person at the page answers (or 10 minutes pass)."""
        ev = threading.Event()
        self.status["approve"] = {"id": secrets.token_hex(6), "tool": t["name"], "args": json.dumps(args, ensure_ascii=False)[:2000], "ev": ev, "yes": False}
        self.status["op"] = f"waiting for your OK to run {t['name']}"
        try:
            answered = ev.wait(600)
            yes = bool(answered and self.status["approve"]["yes"])
        finally:
            self.status["approve"] = None
        if self.status.get("stop"): raise Stopped()
        self.log({"event": "tool_approval", "tool": t["name"], "approved": yes, "answered": bool(answered)})
        return yes

    def answer_approval(self, aid, yes):
        a = self.status.get("approve")
        if not a or a["id"] != str(aid or ""): return False
        a["yes"] = bool(yes); a["ev"].set(); return True

    def reload_tools(self):
        self.tools, self.tool_problems = load_tools(self.tools_dir)

    def stop(self):
        st = self.status
        if not st["busy"]: return False
        st["stop"] = True; c = st.get("conn")
        if st.get("approve"): st["approve"]["ev"].set()
        try:
            if c is not None and c.sock is not None: c.sock.shutdown(socket.SHUT_RDWR)
        except Exception: pass
        return True

    def shutdown(self, *_):
        try:
            if self.cur: self.cur.seal()
        finally: os._exit(0)

    # ---- set-up helpers for the command line (the page's Engines panel does the same things)
    def add_engine(self, name, url, key=""):
        name, url, key = self.engine_name(name), clean_url(url), str(key or "").strip()
        if self.engine(name): raise UserError(f"There is already an engine called {name}. Remove it first, or use another name.")
        e = {"name": name, "url": url, "kind": detect_kind(url, key or None)}
        if key: e["key"] = key
        self.cfg["engines"].append(e); self.log({"event": "engine_add", "name": name, "url": url, "kind": e["kind"]}); self.save_cfg()
        return e

    def remove_engine(self, name):
        e = self.engine(str(name or ""))
        if not e: raise UserError("No engine by that name.")
        if self.cur and self.cur.eng is e: raise UserError("The open chat is using that engine. End the chat first.")
        self.cfg["engines"].remove(e); self.log({"event": "engine_remove", "name": e["name"]}); self.save_cfg()

    def hide(self, model, reason=""):
        model = str(model or "").strip()[:200]
        if not model: raise UserError("No model named.")
        self.cfg["blocked"][model] = str(reason or "").strip()[:300] or f"hidden {datetime.date.today():%m%d}"
        self.log({"event": "block", "model": model}); self.save_cfg()

    def show(self, model):
        model = str(model or "").strip()
        if model in self.cfg["blocked"]: del self.cfg["blocked"][model]; self.log({"event": "unblock", "model": model}); self.save_cfg()

    def report(self):
        v = self.models_view(clear=True)
        print(f"settings: {self.cfgfile}\nrecords : {self.chats}\nprompt  : {self.prompt}")
        print(f"defaults: model {self.cfg['default_model']} · thinking {self.cfg['think_default']} · context cap {self.cfg['ctx_cap']:,} · reply cap {self.cfg['max_reply_tokens']:,}")
        if v["note"]: print("NOTE    : " + v["note"])
        for e in v["engines"]:
            kind = "Ollama" if e["kind"] == "ollama" else "OpenAI-compatible"
            print(f"\nengine {e['name']}  {e['url']}  [{kind}]  " + (f"reachable, {e['models']} models" if e["ok"] else f"NOT reachable: {e['err']}"))
            for m in v["models"]:
                if m["engine"] == e["name"]:
                    star = "*" if m["name"] == self.cfg["default_model"] else " "
                    print(f"  {star} {m['name']:<40} {m['label']:<34} thinking: {'/'.join(m['think'])}")
        if not v["engines"]: print("\nNo engines yet. Add one:  --add-engine NAME URL")
        for b in v["blocked"]: print(f"hidden: {b['name']}  ({b['reason']})")
        print(f"\ntools folder: {self.tools_dir}  ({len(self.tools)} tool{'s' if len(self.tools) != 1 else ''}: {', '.join(sorted(self.tools)) or 'none'})")
        for x in self.tool_problems: print("  " + x)
        return v

    def check_models(self, only=None, out=print):
        """Ask every listed model one tiny question through the same path the page uses. Writes no record. Model by model, each loads once."""
        self.refresh_models(clear=True); results = []
        for m in self.models:
            if only and only not in m["name"] and only != m["engine"]: continue
            eng = self.engine(m["engine"]); info = self.info[(eng["name"], eng["url"], m["name"])]
            st = {"text": "", "think": "", "think_chars": 0, "stop": False, "conn": None}
            opts = {"num_ctx": min(self.cfg["ctx_cap"], info.get("ctx") or self.cfg["ctx_cap"]), "num_predict": 256,
                    "temperature": self.cfg["temperature"], "repeat_penalty": self.cfg["repeat_penalty"]}
            msgs = [{"role": "system", "content": "You are a test. Follow the instruction exactly."}, {"role": "user", "content": "Reply with the single word: ready"}]
            t0 = time.time()
            try:
                r = (ollama_chat if eng["kind"] == "ollama" else openai_chat)(eng, m["name"], msgs, "off", info, opts, st)
                good, why = bool(r["content"].strip()), repr(r["content"].strip()[:60]) if r["content"].strip() else "empty reply"
            except Exception as x:
                good, why = False, plain(x)
            results.append({"model": m["name"], "engine": m["engine"], "ok": good, "seconds": round(time.time() - t0, 1), "detail": why})
            out(f"{'PASS' if good else 'FAIL'}  {m['name']} on {m['engine']}  {results[-1]['seconds']} s  {why}")
        return results


PROBE_PORTS = (11434, 11435, 8000, 8001, 8080, 8081, 8092, 1234, 5000, 5001)


def probe(host="127.0.0.1", ports=PROBE_PORTS):
    """Which of the usual model-server ports answer on a host, and as what. Looks only; changes nothing."""
    found = []
    for p in ports:
        try:
            with socket.create_connection((host, p), timeout=0.6): pass
        except OSError: continue
        url, kind, n = f"http://{host}:{p}", None, 0
        try:
            d = http_json(url + "/api/tags", timeout=4)
            if isinstance(d.get("models"), list): kind, n = "ollama", len(d["models"])
        except Exception: pass
        if not kind:
            try:
                d = http_json(url + "/v1/models", timeout=4)
                if isinstance(d.get("data"), list): kind, n = "openai", len(d["data"])
            except urllib.error.HTTPError as x:
                if x.code == 401: kind = "openai, needs a key"
            except Exception: pass
        found.append({"url": url, "kind": kind or "something else (not a model server this program can use)", "models": n})
    return found


# ---------------------------------------------------------------- the page
PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>qConverse</title><style>
:root{--bg:#f6f5f1;--fg:#1d1d1b;--mut:#6b6a64;--card:#fff;--line:#dcd9cf;--acc:#2f5d8a;--you:#e9f0f7;--warn:#9a5b00;--gold:#8a6a00;--bad:#a12a2a}
@media (prefers-color-scheme:dark){:root{--bg:#16171a;--fg:#e8e6e0;--mut:#9a988f;--card:#202226;--line:#34363b;--acc:#7fb0e0;--you:#1f2a36;--warn:#e0a040;--gold:#e5c04a;--bad:#ff8a80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,"Segoe UI",system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;flex-wrap:wrap;gap:6px 8px;align-items:center;z-index:2}
header b{font-size:17px;margin-right:4px}.meta{color:var(--mut);font-size:13px}
select,input,button,textarea{font:inherit;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
#model{max-width:340px}button{cursor:pointer}button.pri{background:var(--acc);color:#fff;border-color:var(--acc)}button:disabled{opacity:.5;cursor:default}
button.stop{background:var(--bad);color:#fff;border-color:var(--bad)}
main{max-width:980px;margin:0 auto;padding:12px 16px 250px}
.t{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin:10px 0;white-space:pre-wrap;overflow-wrap:anywhere}
.t.user{background:var(--you)}.t.sup{opacity:.55;text-decoration:line-through}
.t.context_reset{background:none;border-style:dashed;color:var(--mut);font-size:13px;text-align:center}
.who{font-size:12px;color:var(--mut);margin-bottom:4px}.note{color:var(--gold);font-size:13px}.corr{color:var(--warn);font-size:13px}.mat{color:var(--mut);font-size:13px}
#live{display:none;border-style:dashed}#livethink{color:var(--mut);font-size:12.5px;max-height:7.5em;overflow:hidden;display:flex;flex-direction:column-reverse}
#err{display:none;background:var(--card);border:1px solid var(--bad);color:var(--bad);border-radius:8px;padding:8px 12px;margin:10px 0;white-space:pre-wrap}
footer{position:fixed;bottom:0;left:0;right:0;background:var(--bg);border-top:1px solid var(--line);padding:8px 16px}
footer .row{max-width:980px;margin:0 auto;display:flex;gap:6px 8px;flex-wrap:wrap;align-items:center}textarea{flex:1 1 100%;min-height:74px;resize:vertical}
#busy{color:var(--warn)}#pend{flex:1 1 100%;font-size:13px;color:var(--warn)}
#newbelow{position:fixed;right:18px;bottom:190px;display:none;z-index:9;padding:6px 12px;border-radius:16px}
#panel{display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:20}
#panel .box{background:var(--bg);max-width:760px;margin:6vh auto;padding:16px 18px;border-radius:10px;border:1px solid var(--line);max-height:86vh;overflow:auto}
#panel h3{margin:14px 0 6px;font-size:15px}#panel table{border-collapse:collapse;width:100%;font-size:13.5px}#panel td{padding:4px 6px;border-top:1px solid var(--line);vertical-align:top}
.ok{color:var(--acc)}.bad{color:var(--bad)}.tool{color:var(--mut);font-size:13px;border-left:3px solid var(--line);padding-left:8px;margin:4px 0}
</style></head><body>
<header><b>qConverse</b>
<select id="model" title="model and the engine it runs on"></select>
<label class="meta" title="thinking levels this model offers; higher is more careful and slower">Thinking <select id="effort"></select></label>
<label class="meta">Lane <select id="lane"></select></label>
<label class="meta" title="who is typing; written on every record">Who <input id="who" size="9" maxlength="40"></label>
<button class="act" onclick="newChat()">New chat</button>
<button class="act" onclick="resetCtx()" title="clear the model's memory of earlier turns; the record keeps everything">Reset context</button>
<button class="act" onclick="endChat()">End &amp; seal</button>
<button onclick="openPanel()" title="the servers that run the models, and hidden models">Engines</button>
<label class="meta" title="let the model call the tools in the tools folder (docs/TOOLS.md)"><input type="checkbox" id="toolsOn"> Tools <span id="toolsN"></span></label>
<label class="meta" title="never jump to new output; the page stays where you scrolled it"><input type="checkbox" id="hold"> Hold my place</label>
<span class="meta" id="info">no chat open</span></header>
<main><div id="err"></div><div id="log"></div>
<div id="live" class="t"><div class="who" id="livewho"></div><div id="livethink"></div><div id="livetext"></div></div></main>
<button id="newbelow" onclick="jumpNew()">&darr; new below</button>
<footer><div class="row">
<div id="pend"></div>
<textarea id="msg" placeholder="Ask (Ctrl+Enter sends). Real questions with the details in them make the best records."></textarea>
<button class="pri act" id="send" onclick="send()">Send</button>
<button class="stop" id="stop" onclick="stopTurn()" style="display:none">Stop</button>
<button class="act" onclick="fix()" title="the model rewrites its last answer with your correction; the old one is kept as superseded">Fix last</button>
<button class="act" onclick="note('gold')" title="you checked the last answer and it is right">Gold &#9733;</button>
<button class="act" onclick="noteAsk()">Note</button>
<button class="act" onclick="seedBox()" title="use the text in the box above as material for the next question">Seed text</button>
<button class="act" onclick="document.getElementById('file').click()" title="use a text file as material for the next question">Seed file</button>
<button class="act" onclick="drop()" title="remove the last question and its answers from the record">Drop last</button>
<input type="file" id="file" style="display:none" accept=".txt,.md,.csv,.json,.log,.tsv,text/*">
<span id="busy"></span><span class="meta" id="ctx"></span><span class="meta" id="where"></span></div></footer>
<div id="panel" onclick="if(event.target===this)closePanel()"><div class="box">
<div style="display:flex;justify-content:space-between;align-items:center"><b>Engines and models</b><button onclick="closePanel()">Close</button></div>
<div id="pnote" class="corr"></div>
<h3>Engines (the computers that run the models)</h3><table id="engs"></table>
<p style="display:flex;gap:6px;flex-wrap:wrap"><input id="ename" placeholder="name, e.g. gpu-box" size="14"><input id="eurl" placeholder="address, e.g. http://192.168.1.50:11434" size="34"><input id="ekey" placeholder="key (only if the server needs one)" size="22"><button onclick="addEngine()">Add engine</button></p>
<h3>Tools</h3><p class="meta" id="ptools"></p>
<h3>Hidden models</h3><table id="blocks"></table>
<p><button onclick="blockModel()">Hide the selected model</button> <button onclick="loadModels(true)">Refresh the model list</button></p>
<p class="meta" id="pfiles"></p></div></div>
<script>
const TOKEN="__TOKEN__";
let MODELS=[],VIEW=null,LASTSIG="",LASTN=0,BUSY=false,POLLING=false,HOLD=false,ERRHIDE="",ASKED="";
const $=id=>document.getElementById(id);
function store(k,v){try{if(v===undefined)return localStorage.getItem(k);localStorage.setItem(k,v)}catch(e){return null}}
function sleep(ms){return new Promise(r=>setTimeout(r,ms))}
function esc(s){return String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
async function api(path,body){
  const r=await fetch(path,{method:body?"POST":"GET",headers:{"Content-Type":"application/json","X-Token":TOKEN},body:body?JSON.stringify(body):undefined});
  try{return await r.json()}catch(e){return {error:"unreadable",msg:"The qConverse program sent something unreadable."}}
}
function fail(r){if(r&&r.error){alert(r.msg||r.error);return true}return false}
function curModel(){return MODELS[+$("model").value]||null}
function sel(){const m=curModel()||{};return {engine:m.engine||"",model:m.name||"",lane:$("lane").value,by:$("who").value.trim(),effort:$("effort").value||"off"}}
function atBottom(){const se=document.scrollingElement;return innerHeight+scrollY>=se.scrollHeight-80}
function toBottom(){scrollTo(0,document.scrollingElement.scrollHeight);$("newbelow").style.display="none"}
function jumpNew(){toBottom()}

function fillEffort(){
  const s=$("effort"),m=curModel(),lv=m&&m.think&&m.think.length?m.think:["off"],keep=s.value;
  s.innerHTML=lv.map(v=>`<option value="${esc(v)}">${esc(v)}</option>`).join("");
  s.value=(s.dataset.touched&&lv.includes(keep))?keep:(m&&m.think_default)||lv[0];
}
async function loadModels(clear){
  $("busy").textContent="looking for models…";
  let m;try{m=await api("/api/models"+(clear?"?clear=1":""))}catch(e){$("busy").textContent="The qConverse program is not answering. Is its window still open?";return}
  $("busy").textContent="";
  if(m.error){alert(m.msg||m.error);return}
  const s=$("model"),was=curModel()||{name:store("qcModel")||m.default_model,engine:store("qcEngine")||""};
  MODELS=m.models;
  let pick=MODELS.findIndex(x=>x.name===was.name&&x.engine===was.engine);
  if(pick<0)pick=MODELS.findIndex(x=>x.name===was.name);
  if(pick<0)pick=MODELS.findIndex(x=>x.name===m.default_model);
  s.innerHTML=MODELS.map((x,i)=>`<option value="${i}">${esc(x.name)} · ${esc(x.engine)}${x.label?" — "+esc(x.label):""}</option>`).join("")||'<option value="">no models: press Engines</option>';
  if(pick>=0)s.value=String(pick);
  fillEffort();
  const ln=$("lane"),lk=store("qcLane")||"general";
  ln.innerHTML=m.lanes.map(x=>`<option>${esc(x)}</option>`).join("");ln.value=m.lanes.includes(lk)?lk:"general";
  if(!$("who").value)$("who").value=store("qcWho")||m.default_by||"";
  fillPanel(m);
  $("toolsOn").checked=!!m.tools_on;$("toolsN").textContent="("+m.tools.length+")";$("toolsOn").disabled=!m.tools.length;
  if(!MODELS.length&&$("panel").style.display!=="block")openPanel();
}
function fillPanel(m){
  $("pnote").textContent=m.note||"";
  $("engs").innerHTML=m.engines.map(e=>`<tr><td><b>${esc(e.name)}</b></td><td>${esc(e.url)}<br><span class="meta">${esc(e.kind==="ollama"?"Ollama":"OpenAI-compatible")}</span></td>`+
    `<td class="${e.ok?"ok":"bad"}">${e.ok?"reachable, "+e.models+" models":"NOT reachable: "+esc(e.err)}</td><td><button data-n="${esc(e.name)}" onclick="removeEngine(this.dataset.n)">Remove</button></td></tr>`).join("")||'<tr><td class="bad">No engines yet. Add one below.</td></tr>';
  $("blocks").innerHTML=m.blocked.map(b=>`<tr><td><b>${esc(b.name)}</b></td><td>${esc(b.reason)}</td><td><button data-n="${esc(b.name)}" onclick="unblock(this.dataset.n)">Show again</button></td></tr>`).join("")||'<tr><td class="meta">none hidden</td></tr>';
  $("pfiles").textContent="settings file: "+m.settings_file+(m.mirror_dir?"   ·   mirror folder: "+m.mirror_dir:"");
  $("ptools").innerHTML="folder: "+esc(m.tools_dir)+"<br>"+(m.tools.length?"tools: "+m.tools.map(esc).join(", "):"no tool cards yet (see docs/TOOLS.md); press Refresh after adding one")+
    (m.tool_problems||[]).map(x=>'<br><span class="bad">'+esc(x)+"</span>").join("");
}
function openPanel(){$("panel").style.display="block"}
function closePanel(){$("panel").style.display="none"}
async function addEngine(){const r=await api("/api/engine_add",{name:$("ename").value,url:$("eurl").value,key:$("ekey").value});if(fail(r))return;$("ename").value=$("eurl").value=$("ekey").value="";await loadModels(true)}
async function removeEngine(n){if(!confirm("Remove engine "+n+" from this computer's list? (Nothing is changed on the engine itself.)"))return;if(fail(await api("/api/engine_remove",{name:n})))return;await loadModels(true)}
async function blockModel(){const m=curModel();if(!m)return;const why=prompt("Hide "+m.name+" from the model list?\n\nReason (optional):");if(why===null)return;if(fail(await api("/api/block",{model:m.name,reason:why})))return;await loadModels()}
async function unblock(n){if(fail(await api("/api/unblock",{model:n})))return;await loadModels()}

function sigOf(v){return v.chat+"|"+JSON.stringify(v.turns.map(t=>[t.role,(t.content||"").length,t.superseded?1:0,t.correction||"",(t.notes||[]).length,t.unanswered?1:0,(t.tools||[]).length]))}
function turnHtml(t,v){
  if(t.role==="context_reset")return `<div class="t context_reset">${esc(t.content)}</div>`;
  let who,ex="";
  if(t.role==="user"){
    who=esc(t.by||"you")+(t.lane?" · "+esc(t.lane):"")+(t.effort&&t.effort!=="off"?" · thinking "+esc(t.effort):"");
    (t.material||[]).forEach(m=>{ex+=`<div class="mat">material: ${esc(m.name)} (${Number(m.chars).toLocaleString()} characters)</div>`});
    if(t.unanswered)ex+=`<div class="corr">${t.stopped?"stopped":"no answer (see the message above)"}: this question is not in the model's memory</div>`;
  }else{
    who=esc(v.model);
    if(t.cut_off)ex+='<div class="corr">the reply hit the length limit and may be cut off</div>';
    if(t.correction)ex+=`<div class="corr">corrected: ${esc(t.correction)}</div>`;
    (t.notes||[]).forEach(n=>{ex+=`<div class="note">&#9733; ${esc(n)}</div>`});
  }
  const tl=(t.tools||[]).map(c=>`<div class="tool">tool ${esc(c.name)}(${esc(c.args)})${c.approved===false?" · declined":c.approved===true?" · approved":""}${c.exit&&c.exit!==0?" · failed":""}<br>&rarr; ${esc(c.result)}</div>`).join("");
  return `<div class="t ${t.role}${t.superseded?" sup":""}"><div class="who">${who} · ${esc(t.ts||"")}${t.seconds?" · "+t.seconds+" s":""}</div>${tl}${esc(t.content)}${ex}</div>`;
}
function render(v){
  VIEW=v;const L=$("log"),bottom=atBottom();
  const e=[v.last_error,v.mirror_error].filter(Boolean).join("\n"),eb=$("err");
  if(e&&e!==ERRHIDE){eb.style.display="block";eb.textContent=e+"   (click to hide)";eb.onclick=()=>{ERRHIDE=e;eb.style.display="none"}}else if(!e){eb.style.display="none";ERRHIDE=""}
  $("where").textContent=v.records_dir?" records: "+v.records_dir:"";
  $("pend").innerHTML=(v.pending||[]).length?"material waiting for your next question: "+v.pending.map(p=>esc(p.name)+" ("+Number(p.chars).toLocaleString()+" characters)").join(", ")+' <button class="act" onclick="unseed()">clear</button>':"";
  if(!v.chat){
    if(LASTSIG!=="none"){L.innerHTML='<p class="meta">Pick a model and type a question, or press <b>New chat</b>. Every chat is saved on this computer as a record.</p>';LASTSIG="none";LASTN=0}
    $("info").textContent="no chat open";$("ctx").textContent="";
  }else{
    $("info").textContent=`${v.chat} · ${v.model} on ${v.engine}`;
    const pct=v.num_ctx?Math.round(100*v.context/v.num_ctx):0;
    $("ctx").textContent=` context ${Number(v.context).toLocaleString()} / ${Number(v.num_ctx).toLocaleString()} (${pct}%)`+(pct>=80?": press Reset context or New chat soon":"");
    const sig=sigOf(v);
    if(sig!==LASTSIG){
      const y=scrollY,n=LASTN;L.innerHTML=v.turns.map(t=>turnHtml(t,v)).join("");LASTSIG=sig;LASTN=v.turns.length;
      if(!HOLD&&bottom)toBottom();else{scrollTo(0,y);if(LASTN>n&&n>0)$("newbelow").style.display="block"}
    }
  }
  const lv=v.live||{},on=v.busy&&(lv.text||lv.think),box=$("live");
  if(on){
    box.style.display="block";$("livewho").textContent=(v.model||"model")+" is writing…";
    $("livethink").textContent=lv.think?"thinking ("+Number(lv.think_chars).toLocaleString()+" characters, not saved): …"+lv.think:"";
    $("livetext").textContent=lv.text||"";
    if(!HOLD&&bottom)toBottom();
  }else box.style.display="none";
}
function setBusy(on,txt){
  BUSY=on;$("busy").textContent=on?(txt||"working…"):"";
  document.querySelectorAll("button.act").forEach(b=>b.disabled=on);$("stop").style.display=on?"":"none";
}
async function poll(){
  if(POLLING)return;POLLING=true;
  try{
    for(;;){
      const v=await api("/api/state");
      if(v.error){setBusy(false);$("busy").textContent=v.msg||v.error;break}
      render(v);setBusy(v.busy,`${v.op||"working"}… ${v.elapsed}s`);
      if(v.approve&&v.approve.id!==ASKED){ASKED=v.approve.id;
        const yes=confirm("The model wants to run the tool "+v.approve.tool+" with:\n\n"+v.approve.args+"\n\nOK = run it   Cancel = decline");
        await api("/api/approve",{id:v.approve.id,yes:yes})}
      if(!v.busy)break;
      await sleep(1000);
    }
  }catch(e){setBusy(false);$("busy").textContent="Lost contact with the qConverse program. Is its window still open?"}
  finally{POLLING=false}
}
async function newChat(){
  if(!curModel()){openPanel();return false}
  setBusy(true,"opening…");const r=await api("/api/new",sel());setBusy(false);
  if(fail(r))return false;render(r.view);return true;
}
async function send(){
  const t=$("msg").value.trim();if(!t||BUSY)return;
  const m=curModel();if(!m){openPanel();return}
  if(VIEW&&VIEW.chat&&(m.name!==VIEW.model||m.engine!==VIEW.engine)){
    if(confirm(`This chat is with ${VIEW.model} on ${VIEW.engine}.\n\nOK = start a NEW chat with ${m.name} on ${m.engine}\nCancel = keep asking ${VIEW.model}`)){if(!await newChat())return}
  }
  setBusy(true,"sending…");let r;
  try{r=await api("/api/ask",Object.assign({text:t},sel()))}catch(e){r={error:"network",msg:"Could not reach the qConverse program. Is its window still open? Your text is kept."}}
  if(r.error){setBusy(false);alert(r.msg||r.error);return}
  $("msg").value="";render(r.view);poll();
}
async function stopTurn(){await api("/api/stop",{})}
async function fix(){
  const n=prompt("What is wrong, or framed wrong? The model rewrites its last answer with this.");if(!n)return;
  setBusy(true,"rewriting…");const r=await api("/api/fix",{note:n,effort:$("effort").value});
  if(r.error){setBusy(false);alert(r.msg||r.error);return}render(r.view);poll();
}
async function note(n){if(!n)return;const r=await api("/api/note",{text:n});if(fail(r))return;render(r.view)}
function noteAsk(){note(prompt("Note on the last answer:"))}
async function seedText(label,text){
  const r=await api("/api/seed",Object.assign({label:label,text:text},sel()));if(fail(r))return false;
  render(r.view);if(r.truncated)alert("That material is long: only the first "+Number(r.chars).toLocaleString()+" characters were kept.");return true;
}
async function seedBox(){
  const t=$("msg").value;if(!t.trim()){alert("Paste or type the material into the box first, then press Seed text.");return}
  const label=prompt("Name for this material (for example: service bulletin 24-017):","pasted text");if(label===null)return;
  if(await seedText(label||"pasted text",t))$("msg").value="";
}
$("file").addEventListener("change",ev=>{
  const f=ev.target.files[0];ev.target.value="";if(!f)return;
  if(f.size>4000000){alert("That file is too big to use as material (over 4 MB). Use the part you need.");return}
  const rd=new FileReader();rd.onload=()=>seedText(f.name,String(rd.result));rd.onerror=()=>alert("Could not read that file.");rd.readAsText(f);
});
async function unseed(){const r=await api("/api/unseed",{});if(fail(r))return;render(r.view)}
async function drop(){
  if(!confirm("Remove the LAST question and its answers from this chat's record?\n\nUse this when something was pasted by mistake. It cannot be undone."))return;
  const r=await api("/api/drop",{});if(fail(r))return;render(r.view);
}
async function resetCtx(){
  if(!confirm("Clear the model's memory of the earlier turns in this chat?\n\nThe record keeps everything."))return;
  const r=await api("/api/reset",{by:$("who").value});if(fail(r))return;render(r.view);
}
async function endChat(){if(!confirm("End and seal this chat?"))return;const r=await api("/api/end",{});if(fail(r))return;render(r.view)}
document.addEventListener("change",ev=>{
  const id=ev.target.id;
  if(id==="model"){fillEffort();const m=curModel();if(m){store("qcModel",m.name);store("qcEngine",m.engine)}}
  if(id==="effort")ev.target.dataset.touched="1";
  if(id==="lane")store("qcLane",ev.target.value);
  if(id==="who")store("qcWho",ev.target.value.trim());
  if(id==="hold"){HOLD=ev.target.checked;store("qcHold",HOLD?"1":"0")}
  if(id==="toolsOn")api("/api/tools",{on:ev.target.checked});
});
window.addEventListener("scroll",()=>{if(atBottom())$("newbelow").style.display="none"});
$("msg").addEventListener("keydown",e=>{if(e.key==="Enter"&&(e.metaKey||e.ctrlKey)){e.preventDefault();send()}});
document.addEventListener("keydown",e=>{if(e.key==="Escape")closePanel()});
HOLD=store("qcHold")==="1";$("hold").checked=HOLD;
loadModels().then(poll);
</script></body></html>"""


# ---------------------------------------------------------------- the local web server
def make_handler(app):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass

        def out(self, code, obj, ctype="application/json"):
            b = obj.encode("utf-8") if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def allowed(self):
            host, o = self.headers.get("Host", ""), self.headers.get("Origin")
            ok = {f"127.0.0.1:{app.port}", f"localhost:{app.port}"}
            return host in ok and (o is None or o in {"http://" + h for h in ok})

        def authed(self):
            if not self.allowed():
                app.log({"event": "refused", "why": "origin", "path": self.path}); self.out(403, {"error": "forbidden", "msg": "This page only answers on this computer."}); return False
            if not secrets.compare_digest(self.headers.get("X-Token") or "", app.token):
                app.log({"event": "refused", "why": "stale token", "path": self.path})
                self.out(403, {"error": "stale", "msg": "This page is from an earlier start of qConverse. Reload the page; your text is kept."}); return False
            return True

        def do_GET(self):
            path, _, q = self.path.partition("?")
            if path == "/":
                if not self.allowed(): return self.out(403, "forbidden", "text/plain")
                return self.out(200, PAGE.replace("__TOKEN__", app.token), "text/html")
            if not self.authed(): return
            if path == "/api/state": return self.out(200, app.view())
            if path == "/api/models": return self.out(200, app.models_view(clear="clear=1" in q))
            self.out(404, {"error": "not found"})

        def do_POST(self):
            try: n = int(self.headers.get("Content-Length") or 0)
            except ValueError: n = 0
            if n > BODY_MAX:
                self.close_connection = True; return self.out(413, {"error": "too big", "msg": "That is too much text to send at once."})
            raw = self.rfile.read(n) if n else b""
            if not self.authed(): return
            try:
                b = json.loads(raw.decode("utf-8") or "{}")
                if not isinstance(b, dict): raise ValueError
            except Exception: return self.out(400, {"error": "bad request"})
            path = self.path
            if path == "/api/stop": return self.out(200, {"stopping": app.stop()})
            if path == "/api/approve": return self.out(200, {"ok": app.answer_approval(b.get("id"), b.get("yes") is True)})
            if not app.lock.acquire(blocking=False):
                app.log({"event": "refused", "why": "busy", "path": path})
                return self.out(409, {"error": "busy", "msg": "The model is still answering. Your text is kept; send it when this turn finishes, or press Stop."})
            hold = False
            try:
                hold = self.route(path, b)
            except UserError as x: self.out(400, {"error": "refused", "msg": str(x)})
            except Exception as x:
                app.log({"event": "page_error", "path": path, "error": plain(x)[:500]}); self.out(500, {"error": "error", "msg": plain(x)})
            finally:
                if not hold: app.lock.release()

        def route(self, path, b):
            """Returns True when a background turn took over the lock."""
            c, cfg = app.cur, app.cfg
            if path == "/api/new":
                app.open_chat(b); self.out(200, {"view": app.view()}); return False
            if path == "/api/end":
                if c: c.seal(); app.cur = None
                self.out(200, {"view": app.view()}); return False
            if path == "/api/tools":
                app.tools_on = b.get("on") is True; app.log({"event": "tools_switch", "on": app.tools_on})
                self.out(200, {"view": app.view()}); return False
            if path in ("/api/engine_add", "/api/engine_remove", "/api/block", "/api/unblock"):
                if path == "/api/engine_add": app.add_engine(b.get("name"), b.get("url"), b.get("key"))
                elif path == "/api/engine_remove": app.remove_engine(b.get("name"))
                elif path == "/api/block": app.hide(b.get("model"), b.get("reason") or f"hidden at the page {datetime.date.today():%m%d}")
                else: app.show(b.get("model"))
                self.out(200, {"ok": True}); return False
            if path in ("/api/ask", "/api/seed") and not c: c = app.open_chat(b)
            if not c: raise UserError("No chat is open. Type a question, or press New chat.")
            if path in ("/api/ask", "/api/fix"):
                level = str(b.get("effort") or "off")
                if path == "/api/ask":
                    text = str(b.get("text") or "").strip()
                    if not text: raise UserError("Nothing to send.")
                    lane, by = app.lane(b), app.who(b)
                    work = lambda: c.ask(text, lane, by, level)
                else:
                    note = str(b.get("note") or "").strip()
                    if not note: raise UserError("Say what to correct.")
                    if not c.last_answered(): raise UserError("There is no answer to fix yet.")
                    work = lambda: c.fix(note, level)
                app.status.update(busy=True, op="thinking" if path == "/api/ask" else "rewriting", since=time.time(), error=None, stop=False, text="", think="", think_chars=0)
                threading.Thread(target=app.worker, args=(work,), daemon=True).start()
                self.out(202, {"view": app.view()}); return True
            if path == "/api/note":
                if not c.note(str(b.get("text") or "").strip()[:500]): raise UserError("There is no answer to note yet.")
            elif path == "/api/seed":
                text = str(b.get("text") or "")
                if not text.strip(): raise UserError("That material is empty.")
                r = c.seed(b.get("label"), text); self.out(200, {"view": app.view(), **r}); return False
            elif path == "/api/unseed": c.pending = []
            elif path == "/api/drop":
                if not c.drop(): raise UserError("There is nothing to drop.")
            elif path == "/api/reset": c.reset(app.who(b))
            else:
                self.out(404, {"error": "not found"}); return False
            self.out(200, {"view": app.view()}); return False
    return H


class QuietServer(http.server.ThreadingHTTPServer):
    """A browser or engine dropping its connection is normal; do not print a traceback for it."""
    daemon_threads = True
    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)): return
        super().handle_error(request, client_address)


def pick_base(arg):
    if arg: return os.path.abspath(os.path.expanduser(arg))
    if os.environ.get("QCONVERSE_DATA"): return os.path.abspath(os.path.expanduser(os.environ["QCONVERSE_DATA"]))
    return os.path.join(HERE, "data")


def already_running(port):
    try:
        with NOPROXY.open(f"http://127.0.0.1:{port}/", timeout=2) as r:
            return b"<title>qConverse</title>" in r.read(4000)
    except Exception: return False


def has_desktop():
    """True when a browser can be opened here (on Linux over ssh there is no screen: just print the address)."""
    return sys.platform in ("darwin", "win32") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def serve(app, open_browser=True):
    url = f"http://127.0.0.1:{app.port}/"
    open_browser = open_browser and has_desktop()
    if already_running(app.port):
        print(f"qConverse is already running on this computer: {url}")
        if open_browser:
            import webbrowser; webbrowser.open(url)
        return 0
    try: srv = QuietServer(("127.0.0.1", app.port), make_handler(app))
    except OSError as x:
        print(f"Port {app.port} is in use by another program ({plain(x)}). Start with --port and another number, e.g. --port {app.port + 1}"); return 1
    signal.signal(signal.SIGTERM, app.shutdown); signal.signal(signal.SIGINT, app.shutdown)
    app.log({"event": "start", "tool": TOOL, "port": app.port, "base": app.base, "engines": [e["name"] for e in app.cfg["engines"]], "python": sys.version.split()[0]})
    print(f"qConverse {VERSION} is running:  {url}")
    print(f"  records : {app.chats}\n  settings: {app.cfgfile}\n  prompt  : {app.prompt}\n  tools   : {app.tools_dir} ({len(app.tools)})")
    for x in app.tool_problems: print("  NOTE    : " + x)
    if app.cfg_note: print("  NOTE    : " + app.cfg_note)
    print("Leave this window open while you chat. Close it (or press Ctrl+C) to stop.", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    srv.serve_forever()
    return 0


# ---------------------------------------------------------------- selftest (stand-in engines, no model or network needed)
def _stub_engines():
    """Two pretend engines on this computer: one that speaks like Ollama, one OpenAI-compatible. Returns (urls, seen-requests, servers)."""
    seen = []
    class Base(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def body(self): return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        def js(self, code, obj):
            b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def begin_stream(self, ctype):
            self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        def chunk(self, s):
            b = s.encode(); self.wfile.write(b"%x\r\n" % len(b) + b + b"\r\n"); self.wfile.flush()
        def end_stream(self): self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        def plan(self, b):
            last = b["messages"][-1]["content"]
            if "[CORRECTION]" in last: return ["corrected ", "answer"]
            return ["echo: ", last[-40:]]

    class Ollama(Base):
        def do_GET(self):
            if self.path == "/api/tags":
                return self.js(200, {"models": [{"name": "stub-think:1b", "size": 2_000_000_000}, {"name": "stub-plain:1b", "size": 1_000_000_000},
                                                {"name": "nomic-embed-text:latest", "size": 1}]})
            self.js(404, {"error": "not found"})
        def do_POST(self):
            b = self.body()
            if self.path == "/api/show":
                if b.get("model") == "stub-think:1b":
                    return self.js(200, {"capabilities": ["completion", "thinking", "tools"], "model_info": {"stub.context_length": 262144}, "thinking": {"values": [False, "low", "xhigh"]}})
                return self.js(200, {"capabilities": ["completion"], "model_info": {"stub.context_length": 4096}})
            if self.path != "/api/chat": return self.js(404, {"error": "not found"})
            seen.append(("ollama", b)); lastm = b["messages"][-1]; last = lastm["content"]
            if b["model"] == "stub-plain:1b" and "think" in b: return self.js(400, {"error": '"stub-plain:1b" does not support thinking'})
            if "BOOM" in last: return self.js(500, {"error": "stub engine exploded"})
            self.begin_stream("application/x-ndjson")
            try:
                if b.get("think"): self.chunk(json.dumps({"message": {"role": "assistant", "content": "", "thinking": "pondering "}, "done": False}) + "\n")
                want = "ask_tool" if "ASKTEST" in last else "echo_tool" if "TOOLTEST" in last else None
                if lastm["role"] == "tool":
                    for piece in ["tool said: ", last[:60]]: self.chunk(json.dumps({"message": {"role": "assistant", "content": piece}, "done": False}) + "\n")
                elif want and b.get("tools"):
                    self.chunk(json.dumps({"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": want, "arguments": {"text": "hi"}}}]}, "done": False}) + "\n")
                elif "SLOW" in last:
                    for i in range(300):
                        self.chunk(json.dumps({"message": {"role": "assistant", "content": f"{i} "}, "done": False}) + "\n"); time.sleep(0.05)
                elif not ("EMPTY" in last and b.get("think")):
                    for piece in self.plan(b): self.chunk(json.dumps({"message": {"role": "assistant", "content": piece}, "done": False}) + "\n")
                self.chunk(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
                                       "prompt_eval_count": sum(len(m["content"]) for m in b["messages"]) // 3, "eval_count": 3}) + "\n")
                self.end_stream()
            except OSError: self.close_connection = True

    class OpenAI(Base):
        def ok(self):
            if self.headers.get("Authorization") == "Bearer stubkey": return True
            self.js(401, {"error": {"message": "bad key"}}); return False
        def do_GET(self):
            if self.path == "/v1/models": return self.ok() and self.js(200, {"object": "list", "data": [{"id": "stub-oai", "max_model_len": 8192}]})
            self.js(404, {"error": {"message": "not found"}})
        def do_POST(self):
            b = self.body()
            if self.path != "/v1/chat/completions" or not self.ok(): return
            seen.append(("openai", b))
            self.begin_stream("text/event-stream")
            if (b.get("chat_template_kwargs") or {}).get("enable_thinking"): self.chunk('data: ' + json.dumps({"choices": [{"delta": {"reasoning_content": "hmm "}}]}) + "\n\n")
            lastm = b["messages"][-1]
            if lastm["role"] == "tool":
                for piece in ["tool said: ", lastm["content"][:60]]: self.chunk("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n")
            elif b.get("tools") and "TOOLTEST" in (lastm.get("content") or ""):
                self.chunk("data: " + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c9", "type": "function", "function": {"name": "echo_tool", "arguments": ""}}]}}]}) + "\n\n")
                for frag in ['{"te', 'xt": "h', 'i"}']: self.chunk("data: " + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": frag}}]}}]}) + "\n\n")
            else:
                for piece in self.plan(b): self.chunk("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n")
            self.chunk("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}) + "\n\n")
            self.chunk("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 2}}) + "\n\n")
            self.chunk("data: [DONE]\n\n"); self.end_stream()

    servers = []
    for cls in (Ollama, OpenAI):
        s = QuietServer(("127.0.0.1", 0), cls)
        threading.Thread(target=s.serve_forever, daemon=True).start(); servers.append(s)
    return [f"http://127.0.0.1:{s.server_address[1]}" for s in servers], seen, servers


def selftest():
    ok = [True]
    def check(label, cond):
        ok[0] = ok[0] and bool(cond); print(("PASS " if cond else "FAIL ") + label, flush=True)
    base = tempfile.mkdtemp(prefix="qconverse_selftest_")
    mirror = os.path.join(base, "mirror"); os.makedirs(mirror)
    (o_url, a_url), seen, stubs = _stub_engines()
    os.makedirs(os.path.join(base, "chats")); os.makedirs(os.path.join(base, "prompts"))
    sp = os.path.join(base, "prompts", "assistant.txt")
    with open(sp, "w", encoding="utf-8") as f: f.write("You are the in-house assistant. (Stand-in prompt written by the selftest.)\n")
    mmdd = datetime.datetime.now().strftime("%m%d")
    with open(os.path.join(base, "chats", f"Chat{mmdd}a.txt"), "w") as f: f.write("an older chat written earlier\n")
    cfg = json.loads(json.dumps(DEFAULTS)); cfg.update(engines=[{"name": "spark-a", "url": o_url, "kind": "ollama"}], mirror_dir=mirror, ctx_cap=4096, default_model="stub-think:1b", lanes=["sales", "service", "general"])
    with open(os.path.join(base, "qconverse.json"), "w") as f: json.dump(cfg, f)
    tdir = os.path.join(base, "tools"); os.makedirs(tdir)
    with open(os.path.join(tdir, "echo_tool.py"), "w") as f: f.write("import json, sys\nprint('echoed ' + json.load(sys.stdin)['text'])\n")
    for name, approval in (("echo_tool", "none"), ("ask_tool", "ask")):
        with open(os.path.join(tdir, name + ".json"), "w") as f:
            json.dump({"name": name, "description": "Echo the text back.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                       "run": [sys.executable, "echo_tool.py"], "approval": approval}, f)
    with open(os.path.join(tdir, "broken.json"), "w") as f: f.write('{"name": "bad name!", "run": "x"}')
    app = App(base, port=0, prompt=sp, tools_dir=tdir)
    srv = QuietServer(("127.0.0.1", 0), make_handler(app))
    app.port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{app.port}"

    def call(path, body=None, token=app.token, host=None, origin=None):
        h = {"Content-Type": "application/json", "X-Token": token}
        if host: h["Host"] = host
        if origin: h["Origin"] = origin
        req = urllib.request.Request(root + path, data=None if body is None else json.dumps(body).encode(), headers=h)
        try:
            with NOPROXY.open(req, timeout=30) as r: raw, code = r.read(), r.status
        except urllib.error.HTTPError as x: raw, code = x.read(), x.code
        try: return code, json.loads(raw)
        except Exception: return code, raw.decode("utf-8", "replace")
    def wait(limit=20):
        t0 = time.time()
        while time.time() - t0 < limit:
            v = call("/api/state")[1]
            if not v["busy"]: return v
            time.sleep(0.05)
        return v
    def recs(v):
        with open(os.path.join(base, "chats", v["chat"] + ".jsonl"), encoding="utf-8") as f: return [json.loads(l) for l in f]
    T = {"engine": "spark-a", "model": "stub-think:1b", "lane": "sales", "by": "pat", "effort": "low"}

    try:
        # -- the door
        code, page = call("/")
        check("the page is served on this computer", code == 200 and "<title>qConverse</title>" in page and app.token in page)
        check("a request under another host name is refused", call("/", host="evil.example:80")[0] == 403 and call("/api/state", host="evil.example:80")[0] == 403)
        check("a request from another web page (Origin) is refused", call("/api/state", origin="http://evil.example")[0] == 403)
        c, r = call("/api/state", token="old")
        check("a page from an earlier start is told to reload", c == 403 and r.get("error") == "stale")
        check("the page serves no files (any other path is 404)", call("/api/../../etc/passwd")[0] == 404 and call("/chats/x.jsonl")[0] == 404 and call("/qconverse.json")[0] == 404)

        # -- models
        m = call("/api/models")[1]; names = [(x["name"], x["engine"]) for x in m["models"]]
        check(f"model list from the Ollama-style engine, embedder left out ({names})", names == [("stub-think:1b", "spark-a"), ("stub-plain:1b", "spark-a")])
        mt, mp = m["models"]
        check("thinking levels come from the engine; default is off", mt["think"] == ["off", "low", "xhigh"] and mt["think_default"] == "off" and mp["think"] == ["off"])
        check("context window is capped by the settings (4k of 262k)", mt["label"].startswith("4k ctx") and "2 GB" in mt["label"])
        check("lanes come from the settings file", m["lanes"] == ["sales", "service", "general"])

        # -- a first question opens a chat
        c, r = call("/api/ask", dict(T, text="What is the doc fee?"))
        v = wait()
        check("ask is accepted at once and answered in the background", c == 202 and v["turns"][-1]["role"] == "assistant" and v["turns"][-1]["content"] == "echo: What is the doc fee?")
        check("chat takes the next free letter (a is used by an older .txt)", v["chat"] == f"Chat{mmdd}b")
        R = recs(v); s, u, a = R[0], R[1], R[2]
        check("line 1 is the system record: prompt path + sha256, never the prompt text",
              s["role"] == "system" and s["content"] == "" and len(s["system_sha256"]) == 64 and s["system_pack"].endswith("assistant.txt")
              and s["tool"] == TOOL and s["format"] == "messages-jsonl-v1" and s["claude_output_in_training"] is False)
        check("each turn carries node, by, lane, model, engine", all(x["node"] == NODE and x["by"] == "pat" and x["model"] == "stub-think:1b" and x["engine"] == "spark-a" for x in R)
              and u["lane"] == "sales" and a["lane"] == "sales" and u["effort"] == "low")
        sent = seen[-1][1]
        check("the engine got the system prompt, the options and the thinking level", sent["messages"][0]["role"] == "system" and "in-house assistant" in sent["messages"][0]["content"]
              and sent["think"] == "low" and sent["options"]["num_ctx"] == 4096 and sent["options"]["temperature"] == 0.4 and sent["options"]["repeat_penalty"] == 1.05 and sent["stream"] is True)
        check("thinking text is not saved in the record", "pondering" not in json.dumps(R))
        txt = open(os.path.join(base, "chats", v["chat"] + ".txt"), encoding="utf-8").read()
        check("readable .txt twin beside the record", "USER: What is the doc fee?" in txt and "ASSISTANT: echo: What is the doc fee?" in txt and "[sales]" in txt)
        check("both files copied to the mirror folder", os.path.exists(os.path.join(mirror, v["chat"] + ".jsonl")) and os.path.exists(os.path.join(mirror, v["chat"] + ".txt")))

        # -- seed, then ask
        c, r = call("/api/seed", {"label": "bulletin 24-017", "text": "Torque the bolt to 30 Nm."})
        check("seeding waits for the next question", c == 200 and r["view"]["pending"] == [{"name": "bulletin 24-017", "chars": 25}])
        call("/api/ask", dict(T, text="What torque?")); v = wait(); R = recs(v)
        check("material is folded into the user turn", R[3]["content"] == "[MATERIAL bulletin 24-017]\nTorque the bolt to 30 Nm.\n[/MATERIAL]\n\nWhat torque?"
              and R[3]["material"][0]["name"] == "bulletin 24-017" and len(R[3]["material"][0]["sha256"]) == 64 and v["pending"] == [])
        check("the page shows the question, not the pasted material", v["turns"][2]["content"] == "What torque?" and v["turns"][2]["material"][0]["chars"] == 25)

        # -- fix, gold, note
        c, r = call("/api/fix", {"note": "it is 35 Nm", "effort": "off"}); v = wait(); R = recs(v)
        check("fix keeps the old answer as superseded with the correction, then the new answer",
              c == 202 and R[4]["superseded"] is True and R[4]["correction"] == "it is 35 Nm" and R[5]["content"] == "corrected answer" and R[5]["fixed_from"] == R[4]["ts"] and "superseded" not in R[5])
        check("the correction request is not left in the model's view", [x["role"] for x in seen[-1][1]["messages"]] == ["system", "user", "assistant", "user", "assistant", "user"] and seen[-1][1]["think"] is False)
        call("/api/note", {"text": "gold"}); call("/api/note", {"text": "checked against the bulletin"}); R = recs(wait())
        check("gold and notes land on the current answer", R[5]["notes"] == ["gold", "checked against the bulletin"])
        call("/api/ask", dict(T, text="next")); wait()
        check("after a fix the model sees only the corrected answer", [x["content"] for x in seen[-1][1]["messages"]][-3:-1] == [R[3]["content"], "corrected answer"])

        # -- failures
        call("/api/ask", dict(T, text="BOOM please")); v = wait(); R = recs(v)
        check("an engine failure is shown in plain words and the question is marked unanswered", "exploded" in (v["last_error"] or "") and R[-1]["role"] == "user" and R[-1]["unanswered"] is True)
        call("/api/ask", dict(T, text="after the failure")); v = wait()
        check("a failed question is not sent again with later ones", not any("BOOM" in x["content"] for x in seen[-1][1]["messages"]) and v["last_error"] is None)
        call("/api/ask", dict(T, text="EMPTY reply test")); v = wait()
        check("an empty reply is retried once with thinking off", v["turns"][-1]["content"].startswith("echo:") and seen[-1][1]["think"] is False and seen[-2][1]["think"] == "low")
        call("/api/seed", {"label": "m", "text": "kept"}); call("/api/ask", dict(T, text="SLOW question"))
        time.sleep(0.4); mid = call("/api/state")[1]
        check("the reply is visible while it is being written", mid["busy"] and mid["live"]["text"].startswith("0 1"))
        check("a second question while one is running is refused, not lost", call("/api/ask", dict(T, text="impatient"))[0] == 409)
        t0 = time.time(); call("/api/stop", {}); v = wait(5); R = recs(v)
        check(f"Stop ends the turn quickly ({time.time() - t0:.2f} s) and marks it stopped", not v["busy"] and time.time() - t0 < 3 and R[-1].get("stopped") is True and R[-1].get("unanswered") is True)
        check("material for a stopped question waits for the retry", v["pending"] == [{"name": "m", "chars": 4}])
        call("/api/unseed", {})

        # -- reset, drop, context limit
        c, r = call("/api/reset", {"by": "pat"}); call("/api/ask", dict(T, text="fresh start")); v = wait(); R = recs(v)
        check("Reset context clears the model's view and keeps the record", [x["role"] for x in seen[-1][1]["messages"]] == ["system", "user"] and any(x["role"] == "context_reset" for x in R) and len(R) > 10)
        n = len(R); call("/api/drop", {}); R2 = recs(wait())
        check("Drop last removes the last question and its answer from the record", len(R2) == n - 2 and not any(x["content"] == "fresh start" for x in R2))
        c, r = call("/api/ask", dict(T, text="x" * 20000)); v = wait()
        check("a question too big for the window is refused with advice, before it is sent", "Context full" in (v["last_error"] or "") and len(seen[-1][1]["messages"][-1]["content"]) < 20000)

        # -- tools
        m = call("/api/models")[1]
        check("tool cards are loaded; a bad card is skipped with the reason", m["tools"] == ["ask_tool", "echo_tool"] and len(m["tool_problems"]) == 1 and "broken.json" in m["tool_problems"][0])
        call("/api/ask", dict(T, text="TOOLTEST please")); v = wait(); R = recs(v)
        first, second = seen[-2][1], seen[-1][1]
        check("the engine is offered the tools in the standard shape", [t["function"]["name"] for t in first["tools"]] == ["ask_tool", "echo_tool"] and first["tools"][0]["type"] == "function")
        check("the tool runs and its output goes back to the model", second["messages"][-1] == {"role": "tool", "content": "echoed hi", "tool_name": "echo_tool"}
              and second["messages"][-2]["tool_calls"][0]["function"] == {"name": "echo_tool", "arguments": {"text": "hi"}} and v["turns"][-1]["content"] == "tool said: echoed hi")
        check("the record holds the call and the result, then the answer", [x["role"] for x in R[-3:]] == ["assistant", "tool", "assistant"]
              and R[-3]["tool_calls"][0]["function"] == {"name": "echo_tool", "arguments": '{"text": "hi"}'} and R[-2]["content"] == "echoed hi" and R[-2]["tool_call_id"] == R[-3]["tool_calls"][0]["id"] and R[-2]["exit"] == 0)
        check("the page shows the tool call", v["turns"][-1]["tools"][0]["name"] == "echo_tool" and v["turns"][-1]["tools"][0]["result"] == "echoed hi")
        txt = open(os.path.join(base, "chats", v["chat"] + ".txt"), encoding="utf-8").read()
        check("the .txt twin lists the tool call", 'TOOL: echo_tool({"text": "hi"}) -> echoed hi' in txt)
        for yes in (True, False):
            call("/api/ask", dict(T, text="ASKTEST please")); t0 = time.time(); ap = None
            while time.time() - t0 < 10 and not ap:
                ap = call("/api/state")[1].get("approve"); time.sleep(0.05)
            call("/api/approve", {"id": ap["id"] if ap else "", "yes": yes}); v = wait(); R = recs(v)
            if yes: check("a tool marked approval=ask waits for the OK, then runs", ap and ap["tool"] == "ask_tool" and R[-2]["content"] == "echoed hi" and R[-2]["approved"] is True)
            else: check("a declined tool is not run and the model is told", R[-2]["content"].startswith("[declined") and R[-2]["approved"] is False)
        call("/api/tools", {"on": False}); call("/api/ask", dict(T, text="TOOLTEST again")); v = wait()
        check("switching tools off sends none", "tools" not in seen[-1][1] and v["turns"][-1]["content"].startswith("echo:") and v["tools_on"] is False)
        call("/api/tools", {"on": True}); call("/api/reset", {"by": "pat"})

        # -- the model without a thinking switch
        c, r = call("/api/new", dict(T, model="stub-plain:1b", effort="off")); v0 = r["view"]
        call("/api/ask", dict(T, model="stub-plain:1b", effort="off", text="plain model")); v = wait()
        check("a model with no thinking switch is sent none", v["turns"][-1]["content"] == "echo: plain model" and "think" not in seen[-1][1])
        prev = f"Chat{mmdd}b"
        with open(os.path.join(base, "chats", prev + ".jsonl"), "rb") as f: h = sha_bytes(f.read())
        seal = open(os.path.join(base, "chats", prev + ".jsonl.sha256")).read().split()
        check("New chat seals the previous one (.sha256 matches the file)", v["chat"] == f"Chat{mmdd}c" and seal == [h, prev + ".jsonl"] and os.path.exists(os.path.join(base, "chats", prev + ".txt.sha256")))
        check("the seal files reach the mirror too", os.path.exists(os.path.join(mirror, prev + ".jsonl.sha256")))

        # -- engines and hidden models
        c, r = call("/api/engine_add", {"name": "Spark B!", "url": a_url + "/v1", "key": "stubkey"})
        m = call("/api/models?clear=1")[1]
        eb = [e for e in m["engines"] if e["name"] == "sparkb"]
        check("adding an engine detects its kind (OpenAI-compatible) and lists its models", c == 200 and eb and eb[0]["kind"] == "openai" and eb[0]["ok"] and ("stub-oai", "sparkb") in [(x["name"], x["engine"]) for x in m["models"]])
        check("the key is never sent back to the page", "stubkey" not in json.dumps(m))
        call("/api/new", {"engine": "sparkb", "model": "stub-oai", "by": "pat", "lane": "service", "effort": "on"})
        call("/api/ask", {"engine": "sparkb", "model": "stub-oai", "by": "pat", "lane": "service", "effort": "on", "text": "over the other protocol"}); v = wait()
        kind, sent = seen[-1]
        check("a chat through the OpenAI-compatible engine works", v["turns"][-1]["content"] == "echo: over the other protocol" and kind == "openai" and sent["chat_template_kwargs"] == {"enable_thinking": True} and v["context"] == 13)
        call("/api/ask", {"engine": "sparkb", "model": "stub-oai", "by": "pat", "lane": "service", "effort": "off", "text": "TOOLTEST over openai"}); v = wait()
        sent = seen[-1][1]
        check("OpenAI-compatible: streamed call pieces are joined, the result goes back by call id",
              sent["messages"][-1] == {"role": "tool", "tool_call_id": "c9", "content": "echoed hi"} and sent["messages"][-2]["tool_calls"][0]["function"]["arguments"] == '{"text": "hi"}'
              and v["turns"][-1]["content"] == "tool said: echoed hi")
        check("an address nothing answers on is refused with a reason", call("/api/engine_add", {"name": "ghost", "url": "http://127.0.0.1:9"})[0] == 400)
        check("the engine of the open chat cannot be removed", call("/api/engine_remove", {"name": "sparkb"})[0] == 400)
        call("/api/block", {"model": "stub-plain:1b", "reason": "test"}); m = call("/api/models")[1]
        check("a hidden model leaves the list and can be shown again", "stub-plain:1b" not in [x["name"] for x in m["models"]] and m["blocked"][0]["name"] == "stub-plain:1b")
        call("/api/unblock", {"model": "stub-plain:1b"})
        check("settings are saved to the file", "sparkb" in open(os.path.join(base, "qconverse.json")).read() and "stub-plain" not in open(os.path.join(base, "qconverse.json")).read())
        c, r = call("/api/end", {});
        check("End & seal closes the chat", c == 200 and r["view"]["chat"] is None and os.path.exists(os.path.join(base, "chats", f"Chat{mmdd}d.jsonl.sha256")))
        check("no chat open: actions say so", call("/api/note", {"text": "x"})[0] == 400)
        c, r = call("/api/ask", {"engine": "nope", "model": "nope", "text": "hi"})
        check("an unknown model is refused with advice", c == 400 and "Engines" in r["msg"])

        # -- the command-line set-up helpers
        ports = [int(u.rsplit(":", 1)[1]) for u in (o_url, a_url)]
        found = {r["url"]: r for r in probe("127.0.0.1", ports + [9])}
        check("--probe tells an Ollama server from an OpenAI-compatible one that needs a key", found[o_url]["kind"] == "ollama" and found[o_url]["models"] == 3 and found[a_url]["kind"] == "openai, needs a key" and len(found) == 2)
        n = len(glob.glob(os.path.join(base, "chats", "*.jsonl")))
        res = app.check_models(out=lambda s: None)
        check(f"--check-models asks every listed model and writes no record ({[(r['model'], r['ok']) for r in res]})",
              [r["ok"] for r in res] == [True, True, True] and len(glob.glob(os.path.join(base, "chats", "*.jsonl"))) == n)
        b3 = tempfile.mkdtemp(prefix="qconverse_selftest_"); a3 = App(b3, port=0, prompt=sp)
        check("a first start names its engine after this computer and points at its own Ollama", a3.cfg["engines"][0]["url"] == "http://127.0.0.1:11434" and a3.cfg["engines"][0]["name"] in (App.engine_name(NODE), "spark-a"))

        # -- a damaged settings file is never overwritten
        b2 = tempfile.mkdtemp(prefix="qconverse_selftest_"); open(os.path.join(b2, "qconverse.json"), "w").write("{ not json")
        a2 = App(b2, port=0, prompt=sp)
        check("an unreadable settings file is left alone and reported", a2.cfg_note and open(os.path.join(b2, "qconverse.json")).read() == "{ not json")
        logs = "".join(open(p, encoding="utf-8").read() for p in glob.glob(os.path.join(base, "log", "*.jsonl")))
        check("the log holds events and checksums, not chat text", "chat_open" in logs and "doc fee" not in logs and "Torque" not in logs)
    finally:
        srv.shutdown()
        for s in stubs: s.shutdown()
    print(f"selftest scratch folder (safe to remove): {base}")
    print("SELFTEST " + ("PASSED" if ok[0] else "FAILED"))
    return ok[0]


def main():
    ap = argparse.ArgumentParser(description=f"qConverse {VERSION}: a private chat page for your local models that saves every chat as a training record")
    ap.add_argument("--port", type=int); ap.add_argument("--data"); ap.add_argument("--prompt"); ap.add_argument("--tools", metavar="DIR", help="folder of tool cards")
    ap.add_argument("--no-open", action="store_true"); ap.add_argument("--selftest", action="store_true")
    g = ap.add_argument_group("set-up (each of these does its job and exits; restart the page afterwards)")
    g.add_argument("--engines", action="store_true", help="list the engines, whether each answers, and every model with its context and thinking levels")
    g.add_argument("--probe", nargs="?", const="127.0.0.1", metavar="HOST", help="look for model servers on the usual ports of this computer (or HOST); changes nothing")
    g.add_argument("--add-engine", nargs=2, metavar=("NAME", "URL"), help="add a model server; its kind (Ollama or OpenAI-compatible) is detected")
    g.add_argument("--key", help="with --add-engine: the server's API key, if it needs one")
    g.add_argument("--remove-engine", metavar="NAME")
    g.add_argument("--check-models", action="store_true", help="ask every listed model one tiny question (loads each model once; writes no record)")
    g.add_argument("--only", metavar="TEXT", help="with --check-models: only models whose name contains TEXT, or the engine named TEXT")
    g.add_argument("--hide", metavar="MODEL", help="hide a model from the page's list"); g.add_argument("--reason", help="with --hide: why")
    g.add_argument("--show", metavar="MODEL", help="show a hidden model again")
    g.add_argument("--default-model", metavar="MODEL", help="the model preselected on the page")
    g.add_argument("--tools-list", action="store_true", help="list the tool cards found, and any that were skipped and why")
    a = ap.parse_args()
    if a.selftest: sys.exit(0 if selftest() else 1)
    if a.probe:
        rows = probe(a.probe)
        for r in rows: print(f"{r['url']}  {r['kind']}" + (f"  {r['models']} models" if r["models"] else ""))
        if not rows: print(f"Nothing answered on {a.probe} at ports {', '.join(map(str, PROBE_PORTS))}.")
        print("To use one:  --add-engine NAME URL   (a server on another port: give its full address)")
        sys.exit(0)
    try: app = App(pick_base(a.data), port=a.port, prompt=a.prompt, tools_dir=a.tools)
    except OSError as x:
        sys.exit(f"Cannot use the data folder ({plain(x)}). Copy the qConverse folder to this computer's own disk, or pass --data with a folder you can write to.")
    setup = [a.add_engine, a.remove_engine, a.hide, a.show, a.default_model]
    try:
        if a.add_engine:
            e = app.add_engine(a.add_engine[0], a.add_engine[1], a.key); print(f"added engine {e['name']}  {e['url']}  [{e['kind']}]")
        if a.remove_engine: app.remove_engine(a.remove_engine); print(f"removed engine {a.remove_engine} from the settings (nothing changed on the engine itself)")
        if a.hide: app.hide(a.hide, a.reason); print(f"hidden: {a.hide}")
        if a.show: app.show(a.show); print(f"shown again: {a.show}")
        if a.default_model: app.cfg["default_model"] = a.default_model.strip(); app.save_cfg(); print(f"default model: {a.default_model.strip()}")
    except UserError as x: sys.exit(str(x))
    if a.tools_list:
        print(f"tools folder: {app.tools_dir}")
        for t in app.tools.values(): print(f"  {t['name']:<24} approval {t['approval']:<4}  timeout {t['timeout']}s  run: {' '.join(t['cmd'])}\n      {t['description']}")
        if not app.tools: print("  no tool cards (see docs/TOOLS.md)")
        for x in app.tool_problems: print("  " + x)
        sys.exit(1 if app.tool_problems else 0)
    if a.check_models:
        res = app.check_models(a.only)
        bad = [r for r in res if not r["ok"]]
        print(f"{len(res) - len(bad)} of {len(res)} models answered." + ("" if not bad else "  To hide one that cannot chat:  --hide MODEL --reason \"why\""))
        sys.exit(1 if bad else 0)
    if a.engines or any(setup):
        app.report()
        if any(setup) and already_running(app.port): print("\nThe page is running: restart it to pick up this change.")
        sys.exit(0)
    sys.exit(serve(app, open_browser=not a.no_open))


if __name__ == "__main__":
    main()

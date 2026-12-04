# qConverse with GPUB

[GPUB](https://github.com/xgoldbug/gpub) books GPUs for people, bots and scheduled jobs, so that a training run and a chat model don't land on the same card at the same time. qConverse doesn't need GPUB. If you already use it, the two fit together in three ways.

## 1. Serve the chat model under a booking
On the GPU box itself, book the GPU and start the model server in one step. `gpub run` waits for the earliest slot, runs the command right there, keeps the booking alive while the server runs, and releases it when the server stops:
```bash
gpub run --gpu gpu-a-5090 --for 3h --wait 30m -- llama-server -m model.gguf --jinja -c 32768 --port 8080
```
Then add the engine to qConverse once:
```bash
python3 qconverse.py --add-engine gpu-a http://192.168.1.50:8080
```
Or book ahead, and let the GPUB host agent start the server when the slot begins:
```bash
gpub book --gpu gpu-a-5090 --at "08:00" --for 10h --every "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR" \
          --job 'llama-server -m /models/model.gguf --jinja -c 32768 --port 8080'
```

## 2. A standing chat model beside other work
If a chat model stays loaded all day on a box that also runs batch jobs, give it a **shared** booking sized to what it uses. GPUB then fits other work beside it, instead of starting a job that won't fit:
```bash
gpub book --gpu gpu-b-gb10 --at now --for 12h --shared 40G --purpose "qConverse chat model"
```
**Watch for exclusive bookings.** Before an *exclusive* slot, the GPUB host agent asks the local Ollama to unload its models. A chat on that box will then pause while the model reloads, or fail until the slot ends. Before you depend on a box for chat, check `gpub status` or `gpub free`.

## 3. Let the model answer "when is the GPU free?"
`examples/tools/gpu_free.json` + `gpu_free.py` is a read-only tool that asks the GPUB coordinator for free windows (`GET /free`). It books nothing.
```bash
cp examples/tools/gpu_free.* tools/
export GPUB_URL=http://192.168.1.20:8766      # your coordinator
python3 qconverse.py
```
Then ask: *"Is there a 2-hour block free on any GPU today?"* The model calls `gpu_free`, reads the windows and answers. The call and the answer go into the record like any other tool call.

**A booking tool should ask first.** If you write one that books, set `"approval": "ask"` on its card, so a person confirms every booking (see [TOOLS.md](TOOLS.md)).

## Who is using the GPU
The GPUB status page (`http://<coordinator>:8766/`) and `gpub status` show what is booked and running on every GPU. Every qConverse record names its engine, so you can match chats to the box that served them.

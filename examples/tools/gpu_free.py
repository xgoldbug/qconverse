"""gpu_free: read-only look at a GPUB coordinator's free windows (GET /free). Books nothing.

Set GPUB_URL to the coordinator, e.g. http://192.168.1.20:8766 (default http://127.0.0.1:8766).
GPUB: https://github.com/xgoldbug/gpub
"""
import json, os, sys, urllib.parse, urllib.request

args = json.load(sys.stdin)
base = os.environ.get("GPUB_URL", "http://127.0.0.1:8766").rstrip("/")
q = urllib.parse.urlencode({"resource": str(args.get("resource") or "any"), "duration_min": int(args.get("minutes") or 60), "limit": 3})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    with opener.open(f"{base}/free?{q}", timeout=10) as r:
        print(json.dumps(json.load(r), indent=1)[:6000])
except Exception as x:
    print(f"could not reach the GPUB coordinator at {base}: {x}")
    sys.exit(1)

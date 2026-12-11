#!/usr/bin/env python3
"""Ask Rewind a question from the command line (same API the web chat uses).
   .venv/bin/python3 bench/ask.py "What happened around 5:06 pm?" """
import json, sys, time, urllib.request
q = sys.argv[1]
req = urllib.request.Request("http://127.0.0.1:8000/api/chat", data=json.dumps({"question": q}).encode(),
                             headers={"Content-Type": "application/json"})
ev = None
for raw in urllib.request.urlopen(req, timeout=300):
    line = raw.decode().strip()
    if line.startswith("event:"):
        ev = line[6:].strip()
    elif line.startswith("data:"):
        d = json.loads(line[5:])
        if ev == "context":
            evs = ", ".join("E%s %s%s" % (k, v["time"], " clip" if v["clip"] else "") for k, v in list(d["events"].items())[:8])
            print("Q: %s\n   window=%s  candidates=%d: %s" % (q, d["window"], len(d["events"]), evs))
        elif ev == "done":
            print("   A (%ss): %s\n   cited=%s invalid=%s\n" % (d["seconds"], d["text"], d["cited"], d.get("invalid")))
        elif ev == "error":
            print("   ERROR", d)

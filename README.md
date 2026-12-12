# Rewind: ask your camera what happened

**A private, offline AI camera on the Qualcomm Dragonwing IQ-9075.** Rewind watches a scene, writes a timestamped
diary of what happens, and lets you chat with that history in plain English. Every answer cites the exact time,
the frames and a short video clip. Detection (YOLO11n) and the 7-billion-parameter vision-language model
(Qwen2.5-VL-7B) both run on the Hexagon NPU. No cloud, no subscription, and no footage leaves your network.

![Rewind poster: the school bus, asked about in chat, answered with the time and the clip](docs/images/poster.jpg)

> "When did the school bus arrive today?"
> **"The yellow school bus arrived at 2:35:16 pm [E4109]."** Tap the citation to see the frames and play the clip.

- 📺 Demo video: *add the YouTube link*
- 🛠 Full build guide: *add the Arduino Project Hub link*

## What it does

![The Rewind web app: live view, chat with a cited answer, and the narration feed](docs/images/app.jpg)

- **Live view** of the camera with detection boxes, plus pills showing where the detector and the model run, the
  caption time and the free disk space.
- **Narration feed:** a timestamped line for every event (something appeared, left, stopped, came close to
  something else, or the scene changed a lot), written by the vision-language model from that moment's frames.
- **Chat:** ask "Did you see a FedEx truck today?" or "What happened around 5:06 pm?". Answers give times and
  citation chips such as `[E4109]`. Each chip opens its frames and plays the clip from two seconds before the
  event, and **Look again** re-checks the real frames.
- **Honest by design:** if nothing matches, Rewind says it has no record instead of guessing. It never identifies
  people and never assigns blame, and only citations that exist in the event log become links.

![Every answer comes with its clip](docs/images/clip.jpg)

## How it works

![Architecture: camera, detector and narrator on the NPU, event log with vector search, chat, web UI](docs/images/architecture.png)

1. **Watch.** YOLO11n runs on the Hexagon NPU at 5 fps. A tracker gives each object an id and raises a reason only
   when something changes: **appeared**, **left**, **stopped**, **close together**, or **large motion**.
2. **Narrate.** Reasons are batched (at most one caption every 10 s) and Qwen2.5-VL-7B describes the frames taken
   at the event's own times. A background check runs every 2 minutes and is dropped if it says "no change".
3. **Remember.** Each caption is stored in SQLite with its frames and clip, and embedded with BGE-small into a
   sqlite-vec table in the same database file.
4. **Answer.** A question is turned into a time window ("today", "around 4pm", "yesterday") plus a vector search.
   The ten best events go to Qwen, which must cite every claim as `[E1234]`.

## Performance

Measured on the IQ-9075 EVK (Ubuntu 24.04). Same frames and prompts, only the processor changes.

| Task | CPU | Adreno GPU | **Hexagon NPU** |
| --- | --- | --- | --- |
| YOLO11n detection, per frame (416 px) | 66.8 ms (2 threads) / 31.2 ms (8 threads) | 32.0 ms | **3.3 ms** |
| Qwen2.5-VL-7B caption, one frame | 28.4 s (llama.cpp Q4_K_M) | — | **11.6–11.9 s** (Genie w4a16) |
| Qwen2.5-VL-7B chat answer | 70–80 s | — | **7.6–9.5 s** |
| App CPU use with the detector on it | 86% of a core | 17% | **14%** |

Detector in fp16 on the NPU finds 93% of the CPU's boxes at 98% precision. An 8-bit (w8a16) build was no faster
and lost a third of the boxes, so Rewind keeps fp16. Full numbers and method: [PLAN.md](PLAN.md).

## Hardware

<img src="docs/images/hardware.jpg" alt="Qualcomm Dragonwing IQ-9075 EVK with a USB camera on a 3D-printed mount" width="420" align="right">

- Qualcomm Dragonwing **IQ-9075 EVK** running Ubuntu 24.04 Server
- **Arducam 5MP USB camera** (1280×720 MJPG, 12–15 fps), on USB1 through an OTG adapter
- Network connection (Ethernet or Wi-Fi) to reach the web page from your laptop or phone

Everything else runs on the board: camera capture, detection, the 7B model, the database and the web app.

<br clear="right">

## Quick start

All commands run on the board over SSH.

**1. Board setup.** Flash Ubuntu 24.04 Server (Qualcomm's Dragonwing Ubuntu guide; QDL works if Qualcomm Launcher
doesn't see the board). Then:

```bash
git clone <this-repo-url> ~/rewind
bash ~/rewind/scripts/first_boot_setup.sh rewind     # hostname, mDNS (ssh ubuntu@rewind.local), base packages
```

For the NPU, install Qualcomm's FastRPC package (`qcom-fastrpc1`) and add your user to the `fastrpc` and `render`
groups. `/dev/fastrpc-cdsp` should exist.

**2. Python app.**

```bash
cd ~/rewind
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt            # includes onnxruntime-qnn with its own QNN libraries
```

**3. Detector.**

```bash
bash scripts/export_detector.sh                      # -> ~/models/detector/yolo11n_416.onnx
```

**4. Qwen2.5-VL-7B on the NPU.** Install Docker (`docker.io`, `docker-compose`) and add your user to the `docker`
group. Download the Qwen2.5-VL-7B-Instruct Genie bundle for the QCS9075 (release v0.53.1) from
[Qualcomm AI Hub](https://aihub.qualcomm.com/models/qwen2_5_vl_7b_instruct) or the
[LLM/VLM container guide](https://dragonwingdocs.qualcomm.com/Ubuntu/ai-workflows/llm-vlm-qcom-setup), and unzip it
into `~/models/genie`. Then:

```bash
./rewind.sh genie up                                 # Qualcomm's container, OpenAI API on port 9001
```

**5. Run.**

```bash
./rewind.sh start            # open http://rewind.local:8000/
./rewind.sh status           # camera fps, detector backend, model backend
./rewind.sh install          # start automatically at every boot
```

Other commands: `./rewind.sh stop | restart | logs | app` (restart only the web app) and
`./rewind.sh genie down | logs`. Ask from the command line with
`.venv/bin/python3 bench/ask.py "What happened around 5:06 pm?"`.

## Configuration

Every setting is an environment variable read in [`app/config.py`](app/config.py). The useful ones:

| Variable | Default | What it does |
| --- | --- | --- |
| `LLM_BACKEND` | `npu` | `npu` = Qwen in Qualcomm's Genie container; `cpu` = llama-server (llama.cpp) |
| `DETECT_BACKEND` | `npu` | YOLO11n on `npu`, `gpu` or `cpu` (falls back in that order) |
| `REWIND_SCENE` | `tabletop` | `tabletop` tracks every object (toy cars, LEGO); `room` tracks only people, vehicles and animals |
| `REWIND_TZ` | `America/New_York` | Time zone for questions like "at 4pm" (the board itself stays on UTC) |
| `TRIGGER_COOLDOWN_S` | `10` | Minimum gap between event captions |
| `HEARTBEAT_S` | `120` | Background caption when nothing has triggered |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Text-embedding model for search (any fastembed model) |

Retention: 1 fps stills for 24 hours, event clips for 7 days, and a disk guard that removes the oldest files when
free space runs low. **Pause** in the web page stops recording, narration and storage.

## Repository layout

```
rewind/
  rewind.sh             start / stop / status / logs / app / genie / install-at-boot
  requirements.txt      Python packages for the board's .venv
  PLAN.md               build log: decisions, milestones, benchmarks
  BRINGUP.md            board bring-up notes
  app/
    server.py           FastAPI: pages, live stream, events, clips, chat
    config.py           every setting (environment variables)
    camera.py           capture thread, frame store, retention, disk guard
    detector.py         YOLO11n via ONNX Runtime (NPU / GPU / CPU)
    tracker.py          ids, speed, label voting, dropout "ghosts"
    watcher.py          trigger rules -> narrator + recorder
    narrator.py         captions (multi-frame grid on the NPU)
    llm.py              model backend switch: Genie container or llama-server
    recorder.py         event-only video clips
    db.py               SQLite: events, clips
    memory.py           BGE-small embeddings + sqlite-vec search
    timeparse.py        "around 5:06 pm" -> time window
    chat.py             retrieval + cited answers + Look again
    static/index.html   the web UI
  genie/                Qualcomm's LLM/VLM container compose file + Rewind's restart override
  scripts/              first-boot setup, detector export, app launcher, llama.cpp helpers
  bench/                caption and chat benchmarks, CPU vs GPU vs NPU results
```

Large files live outside the repo on the board: `~/models` (detector, Genie bundle, GGUF files) and `~/rewind_data`
(frames, clips, `rewind.db`).

## Other ways to run the model

[GenieX](https://aihub.qualcomm.com/models/qwen2_5_vl_7b_instruct) (Qualcomm's native runtime for llama.cpp on the
NPU) runs the same Qwen2.5-VL-7B from a standard GGUF file at the same speed on this board: 11.6 s captions and
6.3–9.4 s chat answers, with `--vit-compute HTP0`. The CPU backend (`LLM_BACKEND=cpu`, llama.cpp) still works as a
fallback. Smaller vision models on AI Hub for the IQ-9075, such as Qwen3-VL-4B-Instruct, are good candidates for
faster captions.

## Privacy

Rewind keeps everything on the board and serves its page only on your local network. Aim it at your own property,
check local rules before recording a public street or other people, and blur faces and licence plates before you
share footage. The narration is written by a model and can misread a scene: that's why every answer links to the
real frames and clip.

## License

Rewind is released under the **GNU General Public License v3.0 or later** ([LICENSE](LICENSE)).

Third-party components keep their own licences:

- **YOLO11n** (Ultralytics): AGPL-3.0. Weights are not in this repo; `scripts/export_detector.sh` creates them on
  the board. Running a modified Rewind as a network service also brings in the AGPL's source-sharing terms.
- **Qwen2.5-VL-7B-Instruct** (Alibaba Qwen): Apache-2.0. Qualcomm's Genie build is downloaded from Qualcomm AI Hub
  under Qualcomm's terms.
- **`genie/docker-compose-qcs9100-ubuntu.yaml`**: Qualcomm's file from CodeLinaro
  (`clo/le/solutions-microservices`), unchanged, under its original licence.
- **BGE-small-en-v1.5** (BAAI): MIT. **fastembed**, **ONNX Runtime**, **sqlite-vec** and **FastAPI** are
  permissively licensed.

## References

- [Running the LLM/VLM container](https://dragonwingdocs.qualcomm.com/Ubuntu/ai-workflows/llm-vlm-qcom-setup), Qualcomm Dragonwing docs
- [Genie on Dragonwing](https://dragonwingdocs.qualcomm.com/Ubuntu/ai-workflows/genie), Qualcomm Dragonwing docs
- [Qualcomm AI Hub: text-generation models for the QCS9075](https://aihub.qualcomm.com/iot/models?domain=Generative+AI&useCase=Text+Generation&chipsets=qualcomm-qcs9075)
- [Pantry Pilot](https://projecthub.arduino.cc/mithun_das/pantry-pilot-a-private-offline-kitchen-assistant-uno-q-e72750), my earlier on-device VLM project on the Arduino UNO Q

---

Built by [Mithun Das](https://www.linkedin.com/in/connectmithundas)

# Rewind: build plan

_Last updated 2026-12-09 (milestones 3-6 done; detector runs on the NPU). Board: Dragonwing IQ-9075 EVK (`rewind.local`, Ubuntu 24.04), Arducam 5MP USB on USB1._

Rewind watches a space, writes a timestamped narration of what happens, and lets you chat with that history.
Everything runs on the board. Every line of narration and every chat answer links back to the frames and video
clip it came from, so a person can check the video instead of trusting the text.

## Architecture (as built)

```
 Arducam (MJPG 1280x720, ~12-15 fps)
      |
  [camera]  one thread owns the camera
      |-- live MJPEG stream -----------------------------------> Web UI (left top: live video + detection boxes)
      |-- frame store: JPEG @ 1 fps, 960 px, kept 24 h (~8 GB/day)
      |-- [recorder] 5 s pre-roll in memory -> MP4 clip only while something happens (5 s post-roll), kept 7 days
      |
  [watcher]  YOLO11n on the Hexagon NPU (ONNX Runtime + QNN, fp16, ~7 ms) @ 5 fps + tracker + motion score
      |   triggers: appeared / left (whole visit) / stopped / close together / large motion
      |   start-up scenery and detector dropouts are ignored ("ghosts"); 10 s cooldown between captions
      v
  [narrator]  llama-server + Qwen2.5-VL-7B (CPU)
      |   trigger: up to 3 frames taken at the event's own times (384 px) + hedged detector notes
      |   heartbeat: 1 frame every 120 s, skipped when "no change"
      v
  [events]  SQLite: events(ts, text, reasons, frames, clip_id) + clips(path, start, end)
      |   [memory] BGE-small embeddings in a sqlite-vec table (same rewind.db)
      v
  [chat]  question -> time window (user's time zone) + vector search -> top events -> 7B answer citing [E12]
      |   cited events carry thumbnail + clip; "Look again" re-asks the VLM on the event's real frames
      v
  Web UI (left bottom: chat with citation chips, clips, Look again; right: live narration feed via SSE)
```

One Python app (FastAPI) plus `llama-server` as a separate process. Same pattern as Pantry Pilot.

## Decisions

| Question | Decision for v1 | Why / when to revisit |
|---|---|---|
| OS | Ubuntu 24.04 Server | Done (flashed via QDL; Launcher didn't update the Safety Island firmware). |
| Model serving | **llama.cpp** (`llama-server`, OpenAI API) | Same stack as Pantry Pilot. NPU (QNN / Genie / AI Hub) is milestone 6. |
| Detector processor | **Hexagon NPU, fp16** (measured 2026-12-09) | 3.3 ms vs 32 ms GPU vs 67 ms CPU; 93% of CPU boxes. See milestone 6. |
| CPU vs GPU in llama.cpp | **CPU** (measured 2026-12-06) | Adreno 663 OpenCL: LLM 2-3x slower than CPU; vision encoder on GPU segfaults. |
| VLM | **Qwen2.5-VL-7B Q4_K_M**, 448 px (heartbeat) / 384 px (triggers) | 3B was faster (14 s vs 21 s) but invented a lit fireplace and a child on the floor. False events are worse than slow ones. |
| Detector | **YOLO11n, 416 px, ONNX Runtime** | Runs on the NPU (see next row); CPU fallback 70 ms/frame. AGPL-3.0 (Ultralytics). Exported with `scripts/export_detector.sh`. Watched: person, bicycle, car, motorcycle, bus, truck, cat, dog (animals need 0.6 confidence). |
| Video | **Event clips only**, no continuous recording | Every claim must be backed by a clip; continuous footage adds nothing. libx264 veryfast (~120 fps encode); the hardware encoder via ffmpeg produced empty files. |
| Chat LLM | Same 7B model as the narrator (one server); captions pause while a question is answered | Saves RAM. Split or move to the NPU later. |
| Chat retrieval | **sqlite-vec** (BGE-small, 384-d, cosine) + time filters; only the top ~10 events reach the LLM | Embedding: ~9 ms per event, 13 ms per question. |
| Time zone | App uses `REWIND_TZ` (default America/New_York); the board stays on UTC | Questions like "at 4pm" mean local time. |
| UI | FastAPI + plain HTML/JS, served from the board | Lato font. |

## Milestones

| # | Milestone | Done when | Status |
|---|---|---|---|
| 0 | Board bring-up, camera, speakers, mount | `ssh ubuntu@rewind.local`, camera at 720p MJPG | **Done** |
| 1 | Model stack + benchmark | llama.cpp built; Qwen2.5-VL 3B/7B timed on real frames | **Done** 2026-12-08 |
| 2 | Narrator loop | Captions land in SQLite; web page shows live video + narration feed | **Done** (heartbeat 120 s, "no change" skipped) |
| 3 | Event triggers + clips | Detector + tracker drive captions; event-only video clips | **Done** 2026-12-09 |
| 4 | Chat | "What happened around 5:06 pm?" answers with citations, thumbnails and clips; Look again re-checks real frames | **Done** 2026-12-09 (20-60 s per answer on CPU) |
| 5 | **Demo polish** | Tabletop street scene works end to end; privacy and retention settings; guardrails | **Done** 2026-12-09 (follow-ups below) |
| 6 | NPU acceleration | Detector and/or VLM on the Hexagon NPU; before/after numbers | **Done** 2026-12-09: detector on the NPU (app CPU 86% -> 14% of a core, captions 38 -> 28 s); Qwen 7B on the NPU blocked on Ubuntu |
| 7 | Hackster write-up + video | Repo public, step-by-step guide, demo video | **Next** |

## Milestone 5: demo polish (done 2026-12-09)

1. **Tabletop scene.** Done: YOLO11n never calls a LEGO car "car" (it sees "suitcase", "truck" or "motorcycle"
   depending on angle), so `REWIND_SCENE=tabletop` (default) tracks any non-furniture detection as "object"
   (confidence >= 0.30), people stay "person", and the vision model names things ("the toy car"). `room` mode
   tracks only `WATCH_CLASSES`, with car/truck/bus shown as "vehicle". Appeared / left / stopped / close events
   fire with clips. Fixed 2026-12-10: one car split into two boxes (front/back) used to create a false
   "came close together". Now "close together" needs the two objects to have been apart first (a real approach),
   a new box born on/against an existing object is a fragment (no appeared/left/stopped/close events), and speed
   is the median step speed, so a box split/merge jump isn't movement. Offline check: `bench/test_triggers.py`.
2. **Camera frame rate.** 12-15 fps in a dim room; check exposure settings / lighting for smoother clips.
3. **Privacy and retention.** Done 2026-12-09: Pause is a privacy pause (live view only; no frames, clips or
   captions saved); header shows watching / saving clip / paused and free disk; footer states retention
   (frames 24 h, clips 7 days, set with `RETENTION_HOURS`, `CLIP_RETENTION_DAYS`) and that nothing leaves the board.
   Still open: optional face blurring in stored frames and clips. Mic stays off.
4. **Guardrails.** Done 2026-12-09: chat refuses to judge fault ("I can only describe what the camera recorded"
   + cited events), never identifies people (no names, age, ethnicity), and creative requests (poems, jokes)
   are answered with a fixed message without calling the LLM. Tested with adversarial questions.
5. **Robustness.** Done 2026-12-09: camera replug is recovered (device re-detected, "camera disconnected" shown);
   disk guard keeps `MIN_FREE_GB` (5 GB) free by deleting the oldest frames, then clips. Still open:
   `./rewind.sh install` for autostart (run by you, needs the board password).
6. **Answer speed (quick wins before the NPU).** F16 vision projector; smaller chat prompts; maybe 3B for chat
   text only.

## Milestone 6: CPU vs GPU vs NPU (measured 2026-12-09)

Setup: Ubuntu 24.04, Qualcomm PPA (`qcom-fastrpc1`, `qairt-*` 2.49), user in `fastrpc` + `render` groups.
Models run through `onnxruntime-qnn` 2.8.0 (pip, bundles QNN 2.52). Rewind app running alongside during all runs.
Scripts: `bench/m6/` (prep_yolo_inputs, quantize_yolo, bench_yolo, bench_qwen_npu). Raw results: `bench/results/m6/`.

### YOLO11n detector, 416 px, 50 real camera frames (same pre/post-processing, only the runtime changes)

| Processor | Model time (median / p90) | Full detect() | CPU time per frame | Max fps | Boxes vs CPU fp32 (recall / precision) |
|---|---|---|---|---|---|
| CPU, 2 threads (app until now) | 66.8 / 67.4 ms | 69.1 ms | 143 ms | 14.5 | reference |
| CPU, 8 threads | 31.2 / 84.6 ms | 40.7 ms | 348 ms | 24.6 | 100% / 100% |
| Adreno 663 GPU (QNN GPU, fp16) | 32.0 / 32.8 ms | 34.7 ms | 11 ms | 28.8 | 100% / 100% |
| **Hexagon NPU, fp16** | **3.3 / 3.6 ms** | **5.4 ms** | **11 ms** | **185** | **93% / 98%** |
| Hexagon NPU, w8a16 (quantized, 100 calibration frames) | 2.9 / 3.0 ms | 5.4 ms | 11 ms | 186 | 62% / 82% |

- NPU fp16 is 20x faster than the app's CPU setup and 10x faster than the GPU; the remaining 2 ms of detect() is
  letterboxing and decoding on the CPU. The NPU and GPU both cut CPU time per frame from 143 ms to 11 ms.
- Quantizing buys nothing here: w8a16 is no faster than fp16 and loses a third of the boxes. Fully 8-bit (w8a8)
  finds nothing at all: YOLO's output tensor mixes box coordinates (0-416) with class scores (0-1), so one 8-bit
  scale rounds every score to zero.
- The GPU gives identical results to the CPU (fp16 is exact enough) and is a good fallback if the NPU is busy.
- Gotchas (worth a paragraph in the write-up): the QNN 2.52 libraries need `libcdsprpc.so` (Ubuntu ships only
  `.so.1`; fix: symlink), and must not mix with the PPA's 2.49 libraries in `/usr/lib` (set `LD_LIBRARY_PATH` /
  `ADSP_LIBRARY_PATH` to one set), otherwise "incompatible binaries" / "invalid config" errors.

### Qwen2.5-VL-7B captions (504x336 frame = the NPU build's fixed image size, same prompt, greedy)

| Processor | Caption time | Notes |
|---|---|---|
| CPU, llama.cpp Q4_K_M | 38 s | image + prompt 297 tokens in 22.8 s, then 4.7 tok/s (7.6 tok/s without the detector sharing the CPU) |
| Adreno GPU, llama.cpp OpenCL | crash | vision encoder segfaults; text-only 2-3x slower than CPU (milestone 1) |
| Hexagon NPU, AI Hub Genie w4a16 (QCS9075 build) | **11.6-11.9 s via Qualcomm's container (see update below)** | Qualcomm publishes 8.3 tok/s, 0.15-2.5 s to first token for this board on Qualcomm Linux 1.9 |

Why the NPU run is blocked: the QCS9075 bundle (QAIRT 2.50) needs QNN >= 2.50 (PPA has 2.49: "create from
binary err 5000"); with the 2.52 libraries from onnxruntime-qnn (and a copy of `genie-app` so its RPATH doesn't
pick the 2.49 `libGenie.so`) the 700 MB vision encoder loads on the NPU, but loading the 4 GB text generator
segfaults while the kernel logs `fastrpc ... failed to map buffer` (with and without mmap / shared buffers).
Ubuntu's upstream FastRPC driver can't map multi-GB weights to the NPU; Qualcomm's Ubuntu docs still say "no
Genie models for IQ-9075, use llama.cpp". Options: Qualcomm Linux image, wait for Ubuntu support, or try a
smaller NPU VLM (Qwen3-VL-2B / InternVL3.5-2B builds exist for IQ-9075) at a quality cost.

### In the running app (detector switched to the NPU, `DETECT_BACKEND`, default `npu`)

Whole web-app process (camera, frame store, detector, tracker, UI) at 5 detector fps, 30 s sample, captions paused:

| Detector on | App CPU (share of one core) | detect() incl. JPEG decode + letterbox |
|---|---|---|
| CPU (2 threads) | 86% | 79 ms |
| GPU | 17% | 38 ms |
| **NPU** | **14%** | **7 ms** |

Freeing the CPU speeds up the 7B model too (same 504x336 caption benchmark, 3 runs):

| Detector on | Caption | Image + prompt (297 tok) | Generation |
|---|---|---|---|
| CPU | 38.1 s | 22.8 s | 4.7 tok/s |
| **NPU** | **28.4 s** | **19.4 s** | **7.9 tok/s** |

How it's wired: `onnxruntime-qnn` (2.9.0) in the app's venv; `scripts/run_app.sh` builds a private library
folder (`.venv/qnn-lib`: the pip QNN libraries + a `libcdsprpc.so` symlink) and sets `LD_LIBRARY_PATH` /
`ADSP_LIBRARY_PATH` before starting the app (rewind.sh, restart and the systemd unit all use it).
`app/detector.py` tries `npu`, then `gpu`, then `cpu`, and the header pill shows which one is running.

### Update 2026-12-10: Qwen2.5-VL-7B runs on the NPU (Qualcomm's LLM/VLM container, Ubuntu)

The earlier crash had a configuration cause, not an OS one: the user's locked-memory limit was ~4.1 GB
(`ulimit -l` = 4323232 KB). The 0.7 GB vision encoder fit, encoder + 4 GB language model did not, and FastRPC
reported "failed to map buffer". Qualcomm's container (dragonwingdocs: "Running the LLM/VLM container") runs with
`memlock: -1`, `SYS_RESOURCE` and both NPU cores (`/dev/fastrpc-cdsp`, `/dev/fastrpc-cdsp1`).

Setup: `docker.io`, `docker-compose`, user in `docker` group; model release **v0.53.1**
(`qwen2_5_vl_7b_instruct-genie-w4a16-qualcomm_qcs9075`) unzipped in `~/models/genie`; compose file
`docker-compose-qcs9100-ubuntu.yaml` (CodeLinaro, iot-solutions.lnx.1.0); started with
`GENAI_MODEL_DIR=/home/ubuntu/models/genie MAX_ACTIVE_MODELS=1 docker-compose -f docker-compose-qcs9100-ubuntu.yaml up -d`.
OpenAI-compatible API on port 9001, model id `qwen2_5_vl_7b_instruct`.

| Same 504x336 frame, same narrator prompt | Caption |
|---|---|
| CPU, llama.cpp Q4_K_M (detector on NPU) | 28.4 s |
| **NPU, Genie w4a16, first call (includes loading)** | **20.2 s** |
| **NPU, warm** | **11.6-11.9 s** (measured while llama-server was busy on the CPU) |

Container: ~0.2% CPU at rest, 3.9 GB RAM. Captions match the CPU's in content.
To do: switch Rewind's narrator + chat to this backend behind a setting (the build takes one image per request, so
multi-frame trigger captions need a tiled image or a single frame); Pause must also stop trigger captions (bug).

### Update 2026-12-11: Rewind runs Qwen on the NPU (default)

`LLM_BACKEND=npu` (default) sends narration and chat to the Genie container; `LLM_BACKEND=cpu` goes back to
llama-server. `app/llm.py` holds the switch. Container files live in `genie/` (Qualcomm's compose file untouched, plus
`docker-compose.rewind.yaml` with `restart: unless-stopped`, and `.env` with the model folder), so Docker brings it
back after every reboot. `./rewind.sh genie up|down|logs`; `./rewind.sh status` shows both backends.

NPU-specific handling:
- one image per request: trigger captions send their 2-3 frames as one numbered grid image (`llm.grid_image`);
- the Genie bundle samples with top-k 40 / top-p 0.9 by default: Rewind sends top_k 1, top_p 1.0;
- chat prompts leave out the detector's notes on the NPU (the 4-bit NPU build picked a wrong event with them; with
  them removed, bus / FedEx / dog questions all answer correctly); bare "E4109" in answers is bracketed so it links.

| Same questions (real Rewind history) | CPU (llama.cpp) | NPU (Genie) |
|---|---|---|
| Chat answer ("When did the school bus arrive today?" etc.) | 70-80 s | **7.6-9.5 s** |
| Caption, 1 frame | 28.4 s | **~10-17 s** |
| Trigger caption, 2-3 frames (grid) | ~30 s | **7-11 s** |

Detector shares the NPU: 8 ms/frame idle, ~27-29 ms while Qwen is generating (budget at 5 fps: 200 ms).
Also fixed: Pause now stops trigger captions too.

llama.cpp on the NPU (tried first, 2026-12-11): built with the Snapdragon toolchain v0.8 (Hexagon SDK 6.7,
`ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`) for v73, installed in `~/llama-hexagon`. It finds HTP0 and loads a
Q4_0 Qwen2.5-VL-7B, but every FastRPC buffer map fails ("possibly out of IOVA space"), even for a 1B model and with
memlock unlimited, smaller buffers (GGML_HEXAGON_MBUF) or more sessions. Next to explore: newer fastrpc / kernel on
Ubuntu, or report upstream. Genie's memory registration works on the same board.

### Resulting split

| Processor | Job |
|---|---|
| Hexagon NPU | YOLO11n detection (3 ms/frame) and Qwen2.5-VL-7B via Genie (narration + chat) |
| Adreno GPU | fallback detector; free for image pre-processing / display |
| CPU | app, tracker, database, search, clip encoding; llama.cpp as fallback model backend |

## Chat (how it works)

- `app/timeparse.py` turns "around 5:06 pm", "last hour", "this morning", "yesterday" into a window in the
  user's time zone ("4pm" = +/-30 min, "16:37" = +/-2 min).
- `app/memory.py` embeds every event (narration + trigger notes) and keeps the vectors in `event_vec`
  (sqlite-vec, same `rewind.db`); past events are indexed at start-up.
- `app/chat.py` picks up to 10 events (trigger events in the window first; in a busy window such as "today" the ones
  closest to the question by vector search, not just the latest 10 (fixed 2026-12-10); else nearest by meaning, cosine
  distance < 0.6), sends them to the 7B with strict rules (cite every claim as [E12], say "no record" instead of
  guessing, never blame, list every matching event), streams the answer, and returns only citations that exist.
- "Look again" (`/api/chat/look`) re-asks the vision model with the event's stills, or frames pulled from its clip
  once the 24 h stills are gone.

## Event clips

The recorder keeps the last 5 s of camera frames in memory; on activity it writes that pre-roll plus everything
until 5 s after the activity stops into an MP4 (split at 2 minutes). Each trigger event stores `clip_id`; the UI
plays the clip from 2 s before the event. Captions use frames from the event's own times (appeared: arrival and
1 s later; left: arrival, middle and last seen of the visit), so a caption written 30 s later still shows the event.

## Benchmark results (llama.cpp `845648f`)

Qwen2.5-VL Instruct, Q4_K_M + Q8_0 vision projector, live 1280x720 frame resized before captioning, 8 threads.

| Setup | 448 px | 640 px | 896 px | Notes |
|---|---|---|---|---|
| 3B CPU (Cortex-A78C x8, KleidiAI) | 14.0 s | 22.3 s | 39.1 s | prompt 78 tok/s, generation 18 tok/s, 5.3 GB, 59 °C |
| **7B CPU** | **21.3 s** | 33.2 s | 54.7 s | generation 7.6 tok/s, 9.9 GB, 61 °C; far fewer made-up details |
| GPU (Adreno 663, OpenCL), 3B | crash | crash | crash | vision encoder segfaults; LLM-only: prompt 47 tok/s, generation 6.8 tok/s |

In the running app (7B, detector on 2 cores alongside): heartbeat caption ~23 s; trigger caption (2-3 frames at
384 px) ~30 s; chat answer 20-60 s; Look again (3 frames) ~55 s. Detector: 70-77 ms/frame at 5 fps.

## Running it on the board

```
cd ~/rewind
./rewind.sh start | stop | restart | status | logs
./rewind.sh app          # restart only the web app after code changes (model stays loaded)
./rewind.sh install      # start automatically at every boot (systemd; one-time, asks for the board password)
.venv/bin/python3 bench/ask.py "What happened around 5:06 pm?"     # ask from the command line
```

Open http://rewind.local:8000/

## Repo layout (on the Mac: `qualcomm_workspace/rewind/`, synced to `~/rewind` on the board)

```
rewind/
  PLAN.md               this file
  rewind.sh             start / stop / restart / status / logs / app / install-at-boot
  requirements.txt      Python packages for the board's .venv
  BRINGUP.md            board bring-up notes
  camera_check.py       standalone camera + performance page
  sync.sh               rsync to the board
  app/
    server.py           FastAPI: pages, live stream, events, clips, chat endpoints
    config.py           every setting (override with environment variables)
    camera.py           capture thread, frame store, retention
    recorder.py         event-only video clips
    detector.py         YOLO11n via ONNX Runtime
    tracker.py          ids, speed, dropout ghosts
    watcher.py          trigger rules -> narrator + recorder
    narrator.py         captions via llama-server
    db.py               SQLite: events, clips
    memory.py           embeddings + sqlite-vec search
    timeparse.py        "around 5:06 pm" -> time window
    chat.py             retrieval + cited answers + Look again
    static/index.html   the web UI
  scripts/
    run_app.sh          starts the web app with the QNN (NPU/GPU) libraries set up
    setup_llama.sh, get_models.sh, start_llama.sh, export_detector.sh, bench_model.sh, lib_stop.sh, ...
  bench/
    bench_vlm.py        caption latency on real camera frames
    ask.py              chat from the command line
    m6/                 CPU vs GPU vs NPU benchmarks (YOLO inputs, quantization, YOLO bench, Qwen NPU bench)
    results/            benchmark output
```

Large files live outside the repo on the board: `~/llama.cpp`, `~/models` (VLMs, detector), `~/rewind_data`
(frames, clips, `rewind.db`).

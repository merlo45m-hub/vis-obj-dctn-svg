# Changelog

## 2026-12-10 — Cloud planner failover and session resume

- Added a `cloud_model` planner tool (OpenAI-compatible `/v1/chat/completions`, optional bearer key from `CLOUD_MODEL_API_KEY`), `--provider cloud`, `--cloud-model-url`, and `--no-fallback-local`. When cloud planning fails, the studio records the failure as a warning and runs `local_model` with the same prompt/detections/output format; the manifest shows the failed cloud step, the successful local step, `model_provider: local`, and a `failover` record. `--no-fallback-local` stops with the cloud error.
- Added `session.json` checkpoints and `--session-id`/`--resume`; completed steps are skipped, a completed session returns the existing manifest with `resumed: true`, and a failed session resumes from the first incomplete step. The test suite is now 48 passing.
- Real failover smoke: `--provider cloud --cloud-model-url http://127.0.0.1:9/v1/chat/completions` got connection refused, fell back to the phone model, returned `route: detect_3d`, and produced a 3,044-byte SVG and GLB with no errors.
- Docs: README, `docs/studio-contract.md`, and this changelog updated.
- Limits: the cloud adapter is OpenAI-compatible and needs a URL/key; resume is checkpoint-based, not multi-turn chat; cloud and local planners may produce different plans or quality.

## 2026-12-10 — Local model routing: phone llama-server into the studio

- Added a real `local_model` tool to `StudioOrchestrator`. It posts to the phone-hosted `llama-server` `/v1/chat/completions`, asks for a JSON plan with `route`, `svg_prompt`, `output_format`, and `reason`, and feeds the plan back into the SVG prompt and 3D output format. Invalid plans or unsupported routes fail the step; there is no silent fallback.
- Added `main.py studio --local-model` and `--local-model-url` (default `http://10.9.0.2:8080/v1/chat/completions`), plus a fake `local_model` routing test. The test suite is now 45 passing.
- Real phone/VPS proof: `llama-server` built on the phone with KleidiAI/SME and the Google QAT Q4_0 model, started on port 8080; `main.py studio test.jpg --prompt "make a 3D model of the bottle and person" --format glb --backend trimesh --output-dir output/real-local-model --local-model --json` returned `route: detect_3d`, 3 detections, a 2,837-byte template SVG, a 4,668-byte GLB, `preview.html`, and a one-line `project.jsonl`, with no errors/warnings. The model-planning step took 27.0s; the full run took 28.2s.
- Docs: README, `docs/studio-contract.md`, and this changelog updated. The SVG remains the deterministic template because the neural SVG model is not installed; the local model is routing/planning, not SVG generation.
- Limits: the phone server must be running; the plan takes about 27s; the `describe` route is rejected in this slice; no fine-tune or phone UI yet.

## 2026-12-10 — Real studio loop: deterministic SVG fallback, preview, project log, CI

- Added `svg_gen/template.py`: a valid SVG built from the prompt and detected boxes, with a recorded `generator: template`, `fallback: true`, and `object_count`. It is deterministic, not a neural SVG generator.
- Changed `svg_gen.generate_svg` to fall back to the template when `llama-cpp-python`/the GGUF ensemble is unavailable or returns empty output, instead of returning `success: false`/an empty SVG. The fallback records the model error for diagnosis.
- Extended `StudioOrchestrator`: added `log_project` (real JSONL append with `entry_id`/metadata), `preview.html` (SVG, step table, artifacts, links to the manifest/model/log), and `svg_generator`/`svg_fallback`/`log_entry_id`/`project_log` artifacts. The vector-memory default step is no longer used by the studio loop.
- Added `tests/test_svg_template.py` (3 tests: detections, no detections, and the real `generate_svg` fallback); 44 tests pass.
- CI now runs the real studio loop after the real 3D and checks the preview, SVG, GLB, and JSONL project log.
- Real evidence: `main.py studio test.jpg` with `llama-cpp-python` absent produced 3 detections, a 2,816-byte valid SVG, a 4,668-byte GLB, a preview, a project log, and a clean manifest; the full `scripts/ci.sh` run passed 44 tests plus evaluation 3/3, manifest evaluation 3/3, and the 3D/studio real slices.
- Docs: README, `docs/studio-contract.md`, and this changelog updated; the README marks the studio loop as real for detection/template SVG/3D/preview/log and lists the neural SVG, vector memory, and phone UI as still unverified.
- Limits: the template is deterministic and not a model-backed SVG result; the neural SVG path (llama.cpp + GGUF) and vector memory remain unverified; the phone UI and full app-level AI Studio surface remain.

## 2026-12-09 — 7-day radar cap and SVG search

- Added a default 7-day `createdAt` cap to every discover query (`DEFAULT_MAX_AGE_DAYS=7`, overridable per query). Older candidates are excluded with `older_than_cap`, age, and created date. An empty-state test found 3 recent new candidates, 31 excluded, and 13 older than 7 days.
- Ran a 7-day SVG search. It found mostly 3.3B/6.7GB models, adapters, or image-to-image conversions, with no clean small generation replacement; `ultimate-svg` remains no_source.

## 2026-12-09 — Fresh alternatives for the three blocked entries

- Replaced `VA3C/TripoSR`, `NVIDIA/Nemotron-3.5-Rerank`, and `ayeeyokoris/MOSS-TTS-Nano-100M-SO-EN-HD` with `fastforks/triposr-fp16` (released 2026-12-08, ~0.84GB), `JLCorchero/bge-reranker-v2-m3-onnx-int8` (2026-12-07, ~1.36GB), and `hereandnowai/hn-voice-indian-english` (2026-12-04, ~0.14GB).
- Pinned check: 14 entries, 0 `auth_required`, 0 errors, 1 `no_source` (`ultimate-svg`). The three new entries are public and valid; they are not downloaded. The fresh TTS is Indian English; the 3D/reranker are candidates, not local models.

## 2026-12-09 — HF token and daily 1B mobile radar

- Added `_model_size` to the watcher: safetensors metadata gives exact parameter counts; GGUF/unknown-size repos fall back to repo size. Added 10 new-release queries sorted by `createdAt` and a 1.0B / 1.5GB cap across all 20 radar queries.
- First run with the supplied token: 20 queries, 12 candidates, 6 new. The six are a mobile face-embedding ONNX (size/params unknown) and five rerankers, including a 0.12B/0.38GB turath-dalil model and 1.36GB/0.59GB/0.17GB/0.15GB bge/KURE/ettin ONNX repos. The 0.12B model is the only exact-parameter-count hit; the rest are small by repo size or have unknown counts.
- Token stored at `/root/secrets/hf_token` mode 0600 and used by the watcher. The three previously 401 pinned repos still return 404 with this token, so it does not grant access to them.
- Daily radar job `1251456d1d0d` renamed `model-watch-daily` at 08:00; pinned job `6b01c7d9bf19` every 6h. No auto-download; GGUF parameter counts are not exposed, so the size cap is a proxy.
- Report behavior: excluded candidates are recorded with reason/basis (`params_above_cap`, `size_above_cap`); `discover_errors` is separate; quiet mode prints new only when there are no query errors. Size basis is `safetensors`, `repo-size proxy`, or `unknown`.
- Verified: clear-one-ID polarity produced exactly one new candidate and 18 excluded, then restoring the state produced 0 bytes; `HF_TOKEN=invalid` produced 3 auth_required/401, 0 errors, 1 no_source, exit 0; cron smoke job `de6616dbbab6` delivered message 29506; the daily job has catch-up enabled; the phone production quiet script exited 0.
- The supplied token was pasted in chat; treat it as exposed and rotate it in HF settings, then replace `/root/secrets/hf_token`. The watcher reads the file and never prints it.

## 2026-12-09 — Model watch and cron

- Added `scripts/model_watch.py` and `config/model_watch.json`: pinned HF/GitHub source checks with state, updates/auth-required/errors/no-source, and a category candidate radar with optional pipeline filters. The watcher is stdlib-only, never downloads, and supports `--quiet` for cron. Reports/state are local and gitignored.
- First pinned run: 14 entries — 10 unchanged/public, 3 `auth_required` (`VA3C/TripoSR`, `NVIDIA/Nemotron-3.5-Rerank`, `ayeeyokoris/MOSS-TTS-Nano-100M-SO-EN-HD`), 1 `no_source` (`ultimate-svg`). The radar found 21 candidates across 8 queries; TTS/ASR returned zero after pipeline filters; new leads included SVG GGUF and small language models. These are candidates for review, not recommendations or auto-upgrades.
- Cron: phone scripts `model_watch_pinned.sh` (every 6h), `model_watch_discover.sh` (Mondays 08:00), and a one-shot smoke that delivered the first pinned report to Telegram (job `462b970daf90`, message id 29406). Recurring jobs: pinned `6b01c7d9bf19`, radar `1251456d1d0d`; both silent when healthy.
- Docs: `docs/model-watch.md`; README/CHANGELOG updated; `reports/` gitignored. HF token support via `HF_TOKEN`, `/root/.huggingface/token`, or `/root/secrets/hf_token`; the token is never printed.
- Limits: no auto-download; the radar is not size-filtered and can be noisy; three repos need token/access; `ultimate-svg` has no source; detector SHA256 still missing; hosted runner not proven.

## 2026-12-09 — Real detect-to-3D manifest slice

- Added `${steps.<id>.data.<path>}` output references to the manifest contract: declared dependencies are required, validation uses schema-typed placeholders for references, execution resolves the real values, and step records include the resolved parameters.
- Added `build_detect_3d_manifest` and `main.py 3d`: detect → model through the contract, writes `detections.json` and a GLB/SCAD, loads the mesh with trimesh, and exits non-zero if the manifest fails or the mesh is empty/invalid.
- Added `tests/test_detect_3d.py` (3 tests): reference wiring, undeclared-dependency rejection, and stop-and-keep-detections.
- Real evidence: 3 detections → a 4,668-byte GLB (108 vertices / 204 faces; bounds from `[3.249, 22.795, 0.0]` to `[70.801, 56.608, 47.571]`) and a 405-byte SCAD; 41 tests pass. Forced model-unavailable run stops at detect with no mesh; the model is restored.
- Docs: `docs/real-3d-slice.md`; README/studio-contract/engines-modules updated; the CI script runs the real 3D when `test.jpg`/the model exist.
- Limits: code-based primitives (boxes/cylinders), not photogrammetry or mesh diffusion; broad studio prototype; phone UI; model-backed reasoning; detector SHA256 still missing; hosted runner not proven.

## 2026-12-09 — Custom evaluation suites, CI entrypoint, and manifest evaluation gate

- Added declarative suite loading (`engines/evaluation.py` `load_cases`): case types `detection_semantic`, `detection_availability`, and `reasoning_plan`; JSON file, dict, or list; unknown types fail loudly instead of passing.
- Added `build_evaluation_manifest` and an `evaluate` step to the manifest contract. The executor runs the suite, writes `evaluation.json`, and the step succeeds only when zero cases fail; failures keep the report and stop later steps.
- Added `main.py evaluate-manifest` and `main.py engines evaluate --suite`; added `evaluation_cases.example.json` (3 default cases).
- Added `requirements-test.txt`, `scripts/ci.sh`, and `.gitea/workflows/ci.yml`; `scripts/ci.sh` runs the unit suite and the real evaluation/manifest gate only when `test.jpg` and the model exist.
- Real evidence: default suite 3/3; with the model temporarily unavailable 2/3 — semantic detection fails on the contour fallback, availability passes, reasoning passes — and the manifest step fails with `1 evaluation case(s) failed`. Model restored. `scripts/ci.sh` normal: 38 tests pass, 3/3 evaluation, manifest gate 3/3.
- Added `docs/evaluation-suites.md`; README and plan updated.
- Limits: the Gitea Actions workflow has not run on a hosted runner; the sample image/model are local, so hosted CI skips the real slice; three case types cover the current engines; reasoning remains deterministic; detector SHA256 still missing; broad studio remains a prototype.

## 2026-12-09 — Algorithms/modules/engines foundation

- Added `engines/` placement: pure algorithms, module contracts, engine registry, ordered fallback/execution.
- Detection module: YOLOv10n ONNX primary + OpenCV contour fallback (generic boxes, no semantic classes). Forced fallback verified with the model temporarily unavailable: primary fails, contour succeeds, `fallback_used` and attempts recorded.
- Reasoning module: deterministic planning algorithm (model-backed reasoning is an extension point, not claimed).
- Added `main.py engines detect|plan` CLI and `tests/test_engines.py` (8 tests: ordered fallback, all-fail actionable, non-local skip, fake rejection, invalid params, real reasoning with/without detections, real detection output).
- 24 tests pass. The real detection test skips when `test.jpg` is absent.
- Added `docs/engines-modules.md`; updated README/plan/checkpoint.
- Limits: contour fallback is generic and may be empty/noisy; reasoning is deterministic; detector SHA256 still missing; broad studio remains a prototype.

## 2026-12-09 — Evaluation harness and manifest module steps

- Added `engines/evaluation.py`: semantic/availability cases, primary requirement gate, engine/fallback/attempt/latency records, report writer.
- Real evaluation: 3/3 normal; with the model temporarily unavailable 2/3 — semantic detection fails on contour fallback, availability passes, reasoning passes. The fallback is not accepted as a semantic equivalent.
- Manifest module steps: `build_module_manifest`, `validate_manifest(..., engine_registry=...)`, `execute_manifest(..., engine_registry=...)`, and `main.py detect-engine-manifest`. Module step records include engine/fallback/attempts.
- Real manifest: primary YOLO; forced fallback contour with `fallback_used: true`; model restored.
- Added `tests/test_manifest_engines.py` (6) and `tests/test_evaluation.py` (2); 32 tests pass.
- Limits: default evaluation suite uses `test.jpg`; custom cases/CI and evaluation-report wiring next; reasoning deterministic; contour fallback generic; detector SHA256 still missing; broad studio prototype.

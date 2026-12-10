# Model watch

`scripts/model_watch.py` checks the model sources pinned in `config/model_watch.json` and lists public Hugging Face candidates per category. It does not download models. Upgrades stay manual and fail-closed, matching the download script's verifiable-hash behavior.

## Modes

```bash
cd /root/vis-obj-dctn-svg
python3 scripts/model_watch.py --mode pinned
python3 scripts/model_watch.py --mode discover
python3 scripts/model_watch.py --mode all
python3 scripts/model_watch.py --mode pinned --quiet
```

- `pinned`: checks each configured HF repo/GitHub release against the local state. The first run seeds a baseline; later runs report updates, auth-required entries, errors, and no-source entries.
- `discover`: searches Hugging Face per category and reports candidates. `pipeline_contains` and the config's `max_params_b`/`max_storage_gb` filters results; the current config caps candidates at 1.0B parameters or 1.5GB repository size. It is still a candidate list, not a recommendation.
- `all`: both.
- `--quiet`: prints only updates/new candidates/transitions, for cron. Manual runs without `--quiet` print the full report.

Reports go to `reports/model_watch_latest.json`; state goes to `reports/model_watch_state.json`. Both are local runtime data and are gitignored. The exit code is 0 when the check run completes; findings are in the JSON/report.

## Current pinned result

14 entries:

- 10 unchanged/public: GitHub YOLOv10n v1.1, harness-hub Inkling, unsloth Inkling alternate, Xylolabs Unlimited SVG, Christian Engel Nemotron rerank ONNX, NVIDIA Nemotron Parse, Qwen3 Embedding, GigaAM ASR, FunAudioLLM Qwen Audio, and Marco Giacobbe Qwen Audio GGUF.
- 3 fresh baselines: `tripo-fp16-fresh` (`fastforks/triposr-fp16`, released 2026-12-08, ~0.84GB), `bge-reranker-onnx-fresh` (`JLCorchero/bge-reranker-v2-m3-onnx-int8`, released 2026-12-07, ~1.36GB), and `hn-voice-en-indian-fresh` (`hereandnowai/hn-voice-indian-english`, released 2026-12-04, ~0.14GB). These replace the three old 404 entries; they are not downloaded.
- 1 `no_source`: `ultimate-svg`; the source is unknown/not found in the download-script comments.

The pinned check now reports 14 entries, 0 auth_required, 0 errors, and 1 no_source. The fresh alternatives are public and valid; the daily radar still runs separately.

## Daily 1B mobile radar

The config has 20 queries: 10 broad queries sorted by downloads and 10 new-release queries sorted by `createdAt` (limit 5). Every query caps at 1.0B parameters or 1.5GB repository size. Every discover query is also capped to the last 7 days by `createdAt` (`DEFAULT_MAX_AGE_DAYS=7`, overridable per query); older candidates are excluded with `older_than_cap`, age, and created date. Safetensors metadata gives an exact parameter count; GGUF repos expose a file/repo total, not parameter counts, so the 1.5GB cap is a proxy for those. A test with an empty state found 3 recent new candidates, 31 excluded, and 13 older than 7 days.

## Token / gated models

Public metadata checks work without a token. To track or access the 404/401 repos, put an HF token in one of these VPS paths (or set `HF_TOKEN`):

```text
/root/.huggingface/token
/root/secrets/hf_token
```

The watcher reads them but never prints the token. The supplied token is at `/root/secrets/hf_token` with mode 0600 and was used for the first daily radar run. The three old blocked entries were replaced with fresh public alternatives, so there is no 404 for them; `ultimate-svg` still has no source. Do not paste the token in chat; store it in the VPS secret store or one of the paths above and rerun.

## Cron

Phone scripts in `~/.hermes/scripts/` SSH to the VPS and run the watcher quietly:

- `model_watch_pinned.sh` — every 6h, delivers updates/new/transitions only.
- `model_watch_discover.sh` — daily 08:00, delivers new radar candidates only.
- `model_watch_smoke.sh` — one-shot smoke; it delivered the first pinned report to Telegram (job `462b970daf90`, message id 29406).

Cron jobs: pinned `6b01c7d9bf19` (next 20:37), daily radar `1251456d1d0d` / `model-watch-daily` (next 2026-12-10 08:00). Both deliver to Telegram and are silent when healthy. If the phone is off, a tick can be missed; run the script manually or use a VPS timer.

## Limits

- No auto-download; no automatic model replacement.
- The HF search is lexical and can return mismatched candidates; the pipeline filter helps TTS/ASR but not every category.
- Gated/private repos need a token with access; a 404/401 may still mean the token lacks access.
- GGUF metadata does not expose parameter counts; the 1.5GB cap is a repository-size proxy for GGUF/unknown-size repos, not a parameter count.
- `ultimate-svg` has no known source; the pinned config needs a repo/URL before it can be tracked.
- The 7-day cap is a recency window, not a quality claim. The 7-day SVG search found no clean small generation replacement (mostly 3.3B/6.7GB models, adapters, or image-to-image conversions), so `ultimate-svg` remains no_source.
- The fresh TTS alternative is Indian English, not neutral English/Spanish; the fresh 3D and reranker are candidates, not downloaded models. Detector SHA256 is still unrecorded; the watcher checks the GitHub release, not model provenance.
- The watcher is not covered by the pytest suite; it was verified by manual pinned/discover runs, quiet runs, and the cron smoke delivery.

## Verification

- Polarity: cleared `ridloabelian/turath-dalil-reranker-nli-onnx` from `discover_seen`; a quiet run printed exactly that candidate (1 new, 18 excluded). Restored the state; the next quiet run produced 0 bytes.
- Token path: with `HF_TOKEN=invalid` and a temporary state/report, the pinned check exited 0 with 3 `auth_required` (HTTP 401), 0 errors, and 1 `no_source`; it reported the access path instead of crashing.
- Cron smoke: job `de6616dbbab6` (`model-watch-daily-smoke`) ran the non-quiet discover and delivered to Telegram (message id 29506). The recurring `model-watch-daily` job remains quiet and now has catch-up enabled.
- Production path: the phone `model_watch_discover.sh` quiet run exited 0 with no model output.


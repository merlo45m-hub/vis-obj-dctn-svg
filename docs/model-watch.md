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
- `discover`: searches Hugging Face per category and reports candidates. `pipeline_contains` filters results in `config/model_watch.json`; it is still a candidate list, not a recommendation, and is not size-filtered.
- `all`: both.
- `--quiet`: prints only updates/new candidates/transitions, for cron. Manual runs without `--quiet` print the full report.

Reports go to `reports/model_watch_latest.json`; state goes to `reports/model_watch_state.json`. Both are local runtime data and are gitignored. The exit code is 0 when the check run completes; findings are in the JSON/report.

## Current pinned result

14 entries:

- 10 unchanged/public: GitHub YOLOv10n v1.1, harness-hub Inkling, unsloth Inkling alternate, Xylolabs Unlimited SVG, Christian Engel Nemotron rerank ONNX, NVIDIA Nemotron Parse, Qwen3 Embedding, GigaAM ASR, FunAudioLLM Qwen Audio, and Marco Giacobbe Qwen Audio GGUF.
- 3 `auth_required` (HTTP 401): `VA3C/TripoSR`, `NVIDIA/Nemotron-3.5-Rerank`, and `ayeeyokoris/MOSS-TTS-Nano-100M-SO-EN-HD`. These may be gated/private or need a token with access.
- 1 `no_source`: `ultimate-svg`; the source is unknown/not found in the download-script comments.

The discover radar found 21 candidates across 8 queries. TTS and ASR returned zero after pipeline filters; the radar is not size-filtered, so candidates still need a local-fit check. Recent new candidates include SVG GGUF models and small language models; treat them as leads, not upgrades.

## Token / gated models

Public metadata checks work without a token. To track or access the 401 repos, put an HF token in one of these VPS paths (or set `HF_TOKEN`):

```text
/root/.huggingface/token
/root/secrets/hf_token
```

The watcher reads them but never prints the token. If a repo is gated, the token also needs access granted to that repo. Do not paste the token in chat; store it in the VPS secret store or one of the paths above and rerun.

## Cron

Phone scripts in `~/.hermes/scripts/` SSH to the VPS and run the watcher quietly:

- `model_watch_pinned.sh` — every 6h, delivers updates/new/transitions only.
- `model_watch_discover.sh` — Mondays 08:00, delivers new radar candidates only.
- `model_watch_smoke.sh` — one-shot smoke; it delivered the first pinned report to Telegram (job `462b970daf90`, message id 29406).

Cron jobs: pinned `6b01c7d9bf19` (next 20:37), radar `1251456d1d0d` (next Monday 08:00). Both deliver to Telegram and are silent when healthy. If the phone is off, a tick can be missed; run the script manually or use a VPS timer.

## Limits

- No auto-download; no automatic model replacement.
- The HF search is lexical and can return mismatched candidates; the pipeline filter helps TTS/ASR but not every category.
- Gated/private repos need a token with access; a 401 may still mean the token lacks access.
- `ultimate-svg` has no known source; the pinned config needs a repo/URL before it can be tracked.
- Detector SHA256 is still unrecorded; the watcher checks the GitHub release, not model provenance.
- The watcher is not covered by the pytest suite; it was verified by manual pinned/discover runs, quiet runs, and the cron smoke delivery.

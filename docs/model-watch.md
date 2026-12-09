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
- 3 `auth_required`/404: `VA3C/TripoSR`, `NVIDIA/Nemotron-3.5-Rerank`, and `ayeeyokoris/MOSS-TTS-Nano-100M-SO-EN-HD`. The supplied token still returns 404 for these, so it does not grant access.
- 1 `no_source`: `ultimate-svg`; the source is unknown/not found in the download-script comments.

The first daily radar run: 20 queries, 12 candidates, 6 new. The six new candidates are a mobile face-embedding ONNX (size/params unknown) and five rerankers: a 1.36GB bge-reranker ONNX repo, a 0.12B/0.38GB turath-dalil reranker, a 0.15GB KURE reranker, a 0.17GB ettin reranker, and a 0.59GB bge-reranker ONNX repo. The 0.12B model is the only one with an exact parameter count; the others are small by repo size, with some parameter counts unknown. The daily cron job `1251456d1d0d` (renamed `model-watch-daily`) runs at 08:00 and delivers only new candidates; the pinned job `6b01c7d9bf19` runs every 6h. No auto-download.

## Daily 1B mobile radar

The config has 20 queries: 10 broad queries sorted by downloads and 10 new-release queries sorted by `createdAt` (limit 5). Every query caps at 1.0B parameters or 1.5GB repository size. Safetensors metadata gives an exact parameter count; GGUF repos expose a file/repo total, not parameter counts, so the 1.5GB cap is a proxy for those. The first run with the supplied token: 20 queries, 12 candidates, 6 new.

## Token / gated models

Public metadata checks work without a token. To track or access the 404/401 repos, put an HF token in one of these VPS paths (or set `HF_TOKEN`):

```text
/root/.huggingface/token
/root/secrets/hf_token
```

The watcher reads them but never prints the token. The supplied token is at `/root/secrets/hf_token` with mode 0600 and was used for the first daily radar run. The three repos still return 404, so this token does not grant access to them; they may be gated/private or need a token with access. Do not paste the token in chat; store it in the VPS secret store or one of the paths above and rerun.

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
- Detector SHA256 is still unrecorded; the watcher checks the GitHub release, not model provenance.
- The watcher is not covered by the pytest suite; it was verified by manual pinned/discover runs, quiet runs, and the cron smoke delivery.

## Verification

- Polarity: cleared `ridloabelian/turath-dalil-reranker-nli-onnx` from `discover_seen`; a quiet run printed exactly that candidate (1 new, 18 excluded). Restored the state; the next quiet run produced 0 bytes.
- Token path: with `HF_TOKEN=invalid` and a temporary state/report, the pinned check exited 0 with 3 `auth_required` (HTTP 401), 0 errors, and 1 `no_source`; it reported the access path instead of crashing.
- Cron smoke: job `de6616dbbab6` (`model-watch-daily-smoke`) ran the non-quiet discover and delivered to Telegram (message id 29506). The recurring `model-watch-daily` job remains quiet and now has catch-up enabled.
- Production path: the phone `model_watch_discover.sh` quiet run exited 0 with no model output.


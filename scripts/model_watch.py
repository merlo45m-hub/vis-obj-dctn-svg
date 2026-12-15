#!/usr/bin/env python3
"""Watch model revisions and HF candidates; never download models.

Default mode: pinned. It compares the configured HF/GitHub sources with a
local state file and prints only changes/errors in quiet mode. Discover mode
lists public HF candidates per category for manual review.

An optional HF token can be supplied via HF_TOKEN or /root/.huggingface/token
or /root/secrets/hf_token; it is never printed. Public metadata checks work
without a token; gated/private repos are reported as auth_required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "model_watch.json"
DEFAULT_STATE = ROOT / "reports" / "model_watch_state.json"
DEFAULT_REPORT = ROOT / "reports" / "model_watch_latest.json"
USER_AGENT = "vis-obj-dctn-svg/model-watch/0.1"
TIMEOUT = 20
MAX_FILES = 80
DEFAULT_MAX_AGE_DAYS = 7


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except Exception as exc:
        raise RuntimeError(f"Cannot read {path}: {exc}") from exc


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _token() -> str | None:
    value = os.environ.get("HF_TOKEN", "").strip()
    if value:
        return value
    for candidate in (Path("/root/.huggingface/token"), Path("/root/secrets/hf_token")):
        try:
            value = candidate.read_text(encoding="utf-8").strip()
            if value:
                return value
        except OSError:
            pass
    return None


def _http_json(url: str, token: str | None = None, retries: int = 2) -> tuple[Any, dict | None]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_error: dict | None = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8")), None
        except urllib.error.HTTPError as exc:
            last_error = {"http": exc.code, "error": f"HTTP {exc.code}"}
            if exc.code in (401, 403, 404):
                return None, last_error
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt < retries:
                    time.sleep(2)
                    continue
            return None, last_error
        except Exception as exc:
            last_error = {"error": f"{type(exc).__name__}: {exc}"}
            if attempt < retries:
                time.sleep(1)
                continue
            return None, last_error
    return None, last_error


def _sha256_file(path: Path) -> str | None:
    if not path or not path.exists():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _files_from_siblings(info: dict) -> dict[str, dict]:
    files: dict[str, dict] = {}
    for sibling in info.get("siblings") or []:
        name = sibling.get("rfilename") or sibling.get("path")
        if name:
            files[name] = {"size": None, "oid": None}
    return files


def _paths_info(repo_id: str, revision: str, token: str | None) -> tuple[dict[str, dict] | None, dict | None]:
    url = f"https://huggingface.co/api/models/{repo_id}/revision/{revision}/paths-info"
    data, error = _http_json(url, token)
    if error:
        return None, error
    if isinstance(data, dict):
        data = data.get("paths") or []
    files: dict[str, dict] = {}
    for item in data or []:
        name = item.get("path") or item.get("rfilename")
        if not name:
            continue
        lfs = item.get("lfs") or {}
        files[name] = {
            "size": item.get("size"),
            "oid": lfs.get("sha256") or item.get("oid"),
        }
    return files, None


def _github_release(repo: str) -> tuple[dict | None, dict | None]:
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    data, error = _http_json(url)
    if error:
        return None, error
    assets = data.get("assets") or []
    asset = assets[0] if assets else None
    return {
        "tag": data.get("tag_name"),
        "published_at": data.get("published_at"),
        "asset_name": (asset or {}).get("name"),
        "asset_size": (asset or {}).get("size"),
        "asset_digest": (asset or {}).get("digest"),
        "asset_count": len(assets),
    }, None


def _check_pinned(entry: dict, state: dict, token: str | None) -> dict:
    entry_id = entry.get("id") or entry.get("repo_id") or entry.get("repo") or "unknown"
    record: dict[str, Any] = {
        "id": entry_id,
        "category": entry.get("category"),
        "source": entry.get("source"),
        "note": entry.get("note", ""),
        "status": "error",
    }
    pinned_state = state.setdefault("pinned", {})
    previous = pinned_state.get(entry_id)
    previous_status = (previous or {}).get("status")

    if entry.get("source") == "github":
        release, error = _github_release(entry["repo"])
        if error:
            record["error"] = error
            return record
        local_path = ROOT / entry["local_path"] if entry.get("local_path") else None
        asset_digest = release.get("asset_digest")
        if asset_digest and asset_digest.startswith("sha256:"):
            asset_digest = asset_digest.split(":", 1)[1]
        changed = (
            previous is None
            or previous.get("tag") != release.get("tag")
            or previous.get("asset_digest") != asset_digest
            or previous.get("published_at") != release.get("published_at")
        )
        current = {
            "source": "github",
            "repo": entry["repo"],
            "asset": entry.get("asset"),
            "tag": release.get("tag"),
            "published_at": release.get("published_at"),
            "asset_name": release.get("asset_name"),
            "asset_size": release.get("asset_size"),
            "asset_digest": asset_digest,
            "asset_count": release.get("asset_count"),
            "local_sha256": _sha256_file(local_path) if local_path else None,
            "status": "baseline" if previous is None else ("updated" if changed else "unchanged"),
        }
        current["status_changed"] = changed
        pinned_state[entry_id] = current
        record.update(current)
        return record

    repo_id = entry.get("repo_id")
    if not repo_id:
        record["status"] = "no_source"
        return record

    info, error = _http_json(f"https://huggingface.co/api/models/{repo_id}", token)
    if error:
        record["error"] = error
        record["status"] = "auth_required" if error.get("http") in (401, 403) else "not_found" if error.get("http") == 404 else "error"
        record["status_changed"] = bool(previous) and previous_status != record["status"]
        return record
    if info.get("gated") or info.get("private"):
        record["status"] = "auth_required"
        record["gated"] = bool(info.get("gated"))
        record["private"] = bool(info.get("private"))
        record["status_changed"] = bool(previous) and previous_status != "auth_required"
        return record

    revision = entry.get("revision") or "main"
    files, path_error = _paths_info(repo_id, revision, token)
    files_note = None
    if path_error:
        files = _files_from_siblings(info)
        files_note = f"paths-info unavailable: {path_error.get('error') or path_error.get('http')}"
    latest_sha = info.get("sha")
    last_modified = info.get("lastModified")
    changed = previous is None or previous.get("sha") != latest_sha or previous.get("files") != files
    status = "baseline" if previous is None else ("updated" if changed else "unchanged")
    current = {
        "source": "huggingface",
        "repo_id": repo_id,
        "revision": revision,
        "sha": latest_sha,
        "last_modified": last_modified,
        "files": files,
        "file_count": len(files),
        "status": status,
        "files_note": files_note,
    }
    current["status_changed"] = changed
    pinned_state[entry_id] = current
    record.update(
        {
            "repo_id": repo_id,
            "revision": revision,
            "sha": latest_sha,
            "last_modified": last_modified,
            "file_count": len(files),
            "files": list(files.items())[:MAX_FILES],
            "files_note": files_note,
            "status": status,
        }
    )
    return record


def _model_size(base: dict) -> tuple[float | None, float | None, str]:
    """Return (params_b, size_gb, basis) from HF metadata.

    safetensors carries an exact parameter count. GGUF repos expose a file
    total, not parameter counts, so the size is a repo-size proxy.
    """
    safetensors = base.get("safetensors") or {}
    parameters = safetensors.get("parameters") or {}
    params = safetensors.get("total")
    if params is None:
        numeric = [v for v in parameters.values() if isinstance(v, (int, float))]
        params = sum(numeric) if numeric else None
    gguf = base.get("gguf") or {}
    storage = base.get("usedStorage")
    gguf_total = gguf.get("totalFileSize") or gguf.get("total")
    size_bytes = None
    if isinstance(storage, (int, float)) and storage > 0:
        size_bytes = storage
    if isinstance(gguf_total, (int, float)) and gguf_total > 0:
        size_bytes = max(size_bytes or 0, gguf_total)
    params_b = params / 1_000_000_000 if isinstance(params, (int, float)) and params > 0 else None
    size_gb = size_bytes / 1_000_000_000 if isinstance(size_bytes, (int, float)) and size_bytes > 0 else None
    if params_b is not None:
        basis = "safetensors"
    elif size_gb is not None:
        basis = "repo-size proxy"
    else:
        basis = "unknown"
    return params_b, size_gb, basis


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _check_discover(query: dict, state: dict, token: str | None) -> dict:
    category = query.get("category")
    search = query.get("query", "")
    limit = int(query.get("limit", 3))
    sort = query.get("sort", "downloads")
    direction = query.get("direction", "-1")
    max_params_b = query.get("max_params_b")
    max_storage_gb = query.get("max_storage_gb")
    max_age_days = query.get("max_age_days", DEFAULT_MAX_AGE_DAYS)
    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=max_age_days)
        if max_age_days is not None
        else None
    )
    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(
        {"search": search, "limit": limit, "sort": sort, "direction": direction}
    )
    results, error = _http_json(url, token)
    if error:
        return {"category": category, "query": search, "error": error, "candidates": []}

    seen = set(state.setdefault("discover_seen", []))
    candidates = []
    excluded = []
    pipeline_contains = str(query.get("pipeline_contains") or "").lower()
    for item in results or []:
        model_id = item.get("id") or item.get("modelId")
        if not model_id:
            continue
        full, full_error = _http_json(f"https://huggingface.co/api/models/{model_id}", token)
        base = full if full else item
        params_b, size_gb, size_basis = _model_size(base)
        if max_params_b is not None and params_b is not None and params_b > max_params_b:
            excluded.append({
                "id": model_id,
                "reason": "params_above_cap",
                "params_b": params_b,
                "size_gb": size_gb,
                "size_basis": size_basis,
            })
            continue
        if max_storage_gb is not None and params_b is None and size_gb is not None and size_gb > max_storage_gb:
            excluded.append({
                "id": model_id,
                "reason": "size_above_cap",
                "params_b": params_b,
                "size_gb": size_gb,
                "size_basis": size_basis,
            })
            continue
        created_at = base.get("createdAt") or item.get("createdAt")
        created_dt = _parse_iso(created_at)
        if cutoff is not None and created_dt is not None and created_dt < cutoff:
            excluded.append({
                "id": model_id,
                "reason": "older_than_cap",
                "created_at": created_at,
                "age_days": round((
                    datetime.now(timezone.utc) - created_dt
                ).total_seconds() / 86400, 2),
                "params_b": params_b,
                "size_gb": size_gb,
                "size_basis": size_basis,
            })
            continue
        candidate = {
            "id": model_id,
            "downloads": base.get("downloads") if full else item.get("downloads"),
            "likes": base.get("likes") if full else item.get("likes"),
            "created_at": base.get("createdAt") or item.get("createdAt"),
            "last_modified": base.get("lastModified") or item.get("lastModified"),
            "pipeline_tag": base.get("pipeline_tag") or item.get("pipeline_tag"),
            "library_name": base.get("library_name") or item.get("library_name"),
            "gated": base.get("gated"),
            "private": base.get("private"),
            "file_count": len(base.get("siblings") or []) if full else None,
            "params_b": params_b,
            "size_gb": size_gb,
            "size_basis": size_basis,
            "tags": (base.get("tags") or [])[:20],
            "new": model_id not in seen,
        }
        if full_error:
            candidate["error"] = full_error
        if pipeline_contains:
            tag = str(candidate.get("pipeline_tag") or "").lower()
            if pipeline_contains not in tag:
                continue
        candidates.append(candidate)
        if model_id not in seen:
            seen.add(model_id)
    state["discover_seen"] = sorted(seen)
    return {
        "category": category,
        "query": search,
        "error": None,
        "candidates": candidates,
        "excluded": excluded,
    }


def _print_report(report: dict, quiet: bool) -> None:
    mode = report.get("mode")
    pinned = report.get("pinned") or []
    discover = report.get("discover") or []
    if mode == "pinned":
        updated = [item for item in pinned if item.get("status") == "updated"]
        auth = [item for item in pinned if item.get("status") == "auth_required"]
        errors = [item for item in pinned if item.get("status") in ("error", "not_found")]
        no_source = [item for item in pinned if item.get("status") == "no_source"]
        if quiet:
            interesting = [
                item for item in pinned
                if item.get("status") == "updated" or item.get("status_changed")
            ]
            if not interesting:
                return
        else:
            interesting = pinned
        print(f"Model watch {report.get('generated_at')} (pinned)")
        print(
            f"Entries: {len(pinned)} | updated: {len(updated)} | auth_required: {len(auth)} "
            f"| errors: {len(errors)} | no_source: {len(no_source)}"
        )
        for item in interesting:
            status = item.get("status")
            label = item.get("repo_id") or item.get("repo") or item.get("id")
            print(f"- [{status}] {item.get('id')} ({item.get('category')}): {label}")
            if item.get("sha"):
                print(f"  sha: {item['sha']}")
            if item.get("last_modified"):
                print(f"  last_modified: {item['last_modified']}")
            if item.get("file_count") is not None:
                print(f"  files: {item['file_count']}")
            if item.get("tag"):
                print(f"  release: {item['tag']} ({item.get('published_at')})")
            if item.get("status_changed"):
                print(f"  status changed from previous run")
            if item.get("error"):
                print(f"  error: {item['error']}")
            if item.get("note"):
                print(f"  note: {item['note']}")
    else:
        candidates = [candidate for item in discover for candidate in (item.get("candidates") or [])]
        new = [candidate for candidate in candidates if candidate.get("new")]
        discover_errors = [item for item in discover if item.get("error")]
        excluded_count = sum(len(item.get("excluded") or []) for item in discover)
        if quiet and not new and not discover_errors:
            return
        print(f"Model radar {report.get('generated_at')} (discover)")
        print(
            f"Queries: {len(discover)} | candidates: {len(candidates)} | new: {len(new)} "
            f"| excluded: {excluded_count}"
        )
        for item in discover:
            item_candidates = item.get("candidates") or []
            if quiet and not any(candidate.get("new") for candidate in item_candidates) and not item.get("error"):
                continue
            print(f"[{item.get('category')}] {item.get('query')}")
            if item.get("error"):
                print(f"  error: {item['error']}")
            for candidate in item_candidates:
                if quiet and not candidate.get("new"):
                    continue
                params_text = (
                    f"{candidate['params_b']:.2f}B"
                    if candidate.get("params_b") is not None else "unknown"
                )
                size_text = (
                    f"{candidate['size_gb']:.2f}GB"
                    if candidate.get("size_gb") is not None else "unknown"
                )
                print(
                    f"  {candidate['id']} | dl={candidate.get('downloads')} | likes={candidate.get('likes')} "
                    f"| last={candidate.get('last_modified')} | created={candidate.get('created_at') or '-'} "
                    f"| params={params_text} | size={size_text} ({candidate.get('size_basis') or '?'}) "
                    f"| pipe={candidate.get('pipeline_tag')} | lib={candidate.get('library_name')} "
                    f"| gated={candidate.get('gated')} | new={candidate.get('new')}")
                if candidate.get("error"):
                    print(f"    error: {candidate['error']}")
            if item.get("excluded") and not quiet:
                for row in item["excluded"]:
                    params_text = (
                        f"{row['params_b']:.2f}B" if row.get("params_b") is not None else "unknown"
                    )
                    size_text = (
                        f"{row['size_gb']:.2f}GB" if row.get("size_gb") is not None else "unknown"
                    )
                    print(
                        f"    excluded: {row['id']} | reason={row.get('reason')} "
                        f"| params={params_text} | size={size_text} ({row.get('size_basis') or '?'})"
                        f" | age={row.get('age_days') if row.get('age_days') is not None else 'unknown'}d "
                        f"| created={row.get('created_at') or '-'}"
                    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch model revisions/candidates; does not download")
    parser.add_argument("--mode", choices=["pinned", "discover", "all"], default="pinned")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--quiet", action="store_true", help="Print only changes/new candidates")
    args = parser.parse_args()

    try:
        config = _read_json(Path(args.config), None)
        if not isinstance(config, dict):
            print(f"Model watch: missing/invalid config: {args.config}", file=sys.stderr)
            return 1
        state = _read_json(Path(args.state), {"version": 1, "pinned": {}, "discover_seen": []})
        if not isinstance(state, dict):
            state = {"version": 1, "pinned": {}, "discover_seen": []}
        token = _token()
        pinned_records: list[dict] = []
        discover_results: list[dict] = []

        if args.mode in ("pinned", "all"):
            for entry in config.get("pinned") or []:
                pinned_records.append(_check_pinned(entry, state, token))
        if args.mode in ("discover", "all"):
            for query in config.get("discover") or []:
                discover_results.append(_check_discover(query, state, token))

        state["last_run"] = _now()
        _write_json(Path(args.state), state)
        report = {
            "generated_at": _now(),
            "mode": args.mode,
            "pinned": pinned_records,
            "discover": discover_results,
            "auth_required": [item for item in pinned_records if item.get("status") == "auth_required"],
            "errors": [item for item in pinned_records if item.get("status") in ("error", "not_found")],
            "no_source": [item for item in pinned_records if item.get("status") == "no_source"],
            "discover_errors": [item for item in discover_results if item.get("error")],
        }
        _write_json(Path(args.report), report)
        _print_report(report, args.quiet)
        return 0
    except Exception as exc:
        print(f"Model watch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

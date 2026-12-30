#!/usr/bin/env python3

import argparse
import csv
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

INTERACTION_CSV_FIELDS = [
    "loop_index",
    "sequence",
    "case_id",
    "benchmark",
    "source",
    "source_file",
    "source_line",
    "error",
    "done_reason",
    "duration_seconds",
    "ttft_seconds",
    "prompt_tokens",
    "output_tokens",
    "prompt_tokens_per_second",
    "output_tokens_per_second",
    "load_seconds",
    "scored",
    "passed",
    "started_at",
]

LOOP_CSV_FIELDS = [
    "loop_index",
    "started_at",
    "ended_at",
    "interaction_count",
    "scored_count",
    "passed_count",
    "pass_rate",
    "avg_duration_seconds",
    "avg_ttft_seconds",
    "stop_requested",
]

CASE_SUMMARY_CSV_FIELDS = [
    "benchmark",
    "case_id",
    "source",
    "runs",
    "scored_runs",
    "passed_runs",
    "failed_runs",
    "pass_rate",
    "errors",
    "hit_output_limit",
    "avg_duration_seconds",
    "avg_ttft_seconds",
    "avg_prompt_tokens",
    "avg_output_tokens",
    "avg_prompt_tokens_per_second",
    "avg_output_tokens_per_second",
    "last_loop_index",
]

BENCHMARK_SUMMARY_CSV_FIELDS = [
    "benchmark",
    "runs",
    "scored_runs",
    "passed_runs",
    "failed_runs",
    "pass_rate",
    "errors",
    "hit_output_limit",
    "avg_duration_seconds",
    "avg_ttft_seconds",
    "avg_prompt_tokens",
    "avg_output_tokens",
    "avg_prompt_tokens_per_second",
    "avg_output_tokens_per_second",
    "last_loop_index",
]

AVERAGED = (
    "duration_seconds",
    "ttft_seconds",
    "prompt_tokens",
    "output_tokens",
    "prompt_tokens_per_second",
    "output_tokens_per_second",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def write_csv_rows(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_csv_row(path: Path, fieldnames: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def average_or_none(total: float, count: int, digits: int = 6) -> Optional[float]:
    if count <= 0:
        return None
    return round(total / count, digits)


def run_command(argv: List[str], timeout: Optional[int] = None) -> Dict[str, Any]:
    started_at = utc_now()
    started_mono = time.monotonic()
    result: Dict[str, Any] = {
        "argv": argv,
        "started_at": started_at,
    }
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        result.update(
            {
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "duration_seconds": round(time.monotonic() - started_mono, 6),
            }
        )
    except FileNotFoundError as exc:
        result.update(
            {
                "returncode": None,
                "stdout": "",
                "stderr": str(exc),
                "duration_seconds": round(time.monotonic() - started_mono, 6),
                "error": "command_not_found",
            }
        )
    except PermissionError as exc:
        result.update(
            {
                "returncode": None,
                "stdout": "",
                "stderr": str(exc),
                "duration_seconds": round(time.monotonic() - started_mono, 6),
                "error": "permission_denied",
            }
        )
    except subprocess.TimeoutExpired as exc:
        result.update(
            {
                "returncode": None,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
                "duration_seconds": round(time.monotonic() - started_mono, 6),
                "error": "timeout",
            }
        )
    except OSError as exc:
        result.update(
            {
                "returncode": None,
                "stdout": "",
                "stderr": str(exc),
                "duration_seconds": round(time.monotonic() - started_mono, 6),
                "error": "os_error",
            }
        )
    return result


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def is_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and row and all(type(cell) is int for cell in row) for row in value)
    )


def extract_grids(output_text: str) -> Optional[List[Any]]:
    """Return the last complete answer in the text as a list of grids.

    Scans outermost JSON values only, so a grid is never mistaken for its last row.
    A bare grid counts as a one-grid answer.
    """
    decoder = json.JSONDecoder()
    answer: Optional[List[Any]] = None
    position = output_text.find("[")
    while position != -1:
        try:
            value, end = decoder.raw_decode(output_text, position)
        except (json.JSONDecodeError, RecursionError):
            end = position + 1
        else:
            if is_grid(value):
                answer = [value]
            elif isinstance(value, list) and value and all(is_grid(item) for item in value):
                answer = value
        position = output_text.find("[", end)
    return answer


def load_cases(paths: List[Path]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                payload = json.loads(line)
                payload["_source_file"] = str(path)
                payload["_source_line"] = line_number
                if "id" not in payload:
                    raise ValueError(f"{path}:{line_number} is missing an id")
                if "prompt" not in payload:
                    raise ValueError(f"{path}:{line_number} is missing a prompt")
                cases.append(payload)
    return cases


def discover_suite_files(suite_paths: List[str]) -> List[Path]:
    discovered: List[Path] = []
    for raw_path in suite_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Suite path does not exist: {path}")
        if path.is_dir():
            discovered.extend(sorted(path.glob("*.jsonl")))
        else:
            discovered.append(path)
    if not discovered:
        raise FileNotFoundError("No .jsonl benchmark files found")
    return discovered


def tokens_per_second(count: Any, nanoseconds: Any) -> Optional[float]:
    return round(count / (nanoseconds / 1e9), 4) if count and nanoseconds else None


def redact(text: str) -> str:
    """Drop the lines of system_profiler output that identify one machine or its user."""
    private = ("Serial Number", "Hardware UUID", "Provisioning UDID", "Computer Name", "User Name")
    return "\n".join(line for line in text.splitlines() if not line.strip().startswith(private))


def parse_host(value: str) -> tuple:
    parts = urlsplit(value if "//" in value else f"//{value}")
    # ponytail: plain HTTP only, which is all a local Ollama serves. Use HTTPSConnection for a remote one.
    return parts.hostname or "127.0.0.1", parts.port or 11434


def evaluate_case(case: Dict[str, Any], output_text: str) -> Dict[str, Any]:
    scoring = case.get("scoring") or {}
    expected = case.get("expected")
    if expected is None:
        return {"scored": False}

    scoring_type = scoring.get("type", "exact")
    actual_normalized = normalize_text(output_text)
    expected_normalized = normalize_text(str(expected))
    passed = False

    if scoring_type == "exact":
        passed = actual_normalized == expected_normalized
    elif scoring_type == "contains":
        passed = expected_normalized in actual_normalized
    elif scoring_type == "numeric":
        tolerance = float(scoring.get("tolerance", 0))
        try:
            actual_value = float(actual_normalized.split()[0])
            expected_value = float(expected_normalized)
            passed = abs(actual_value - expected_value) <= tolerance
        except (ValueError, IndexError):
            passed = False
    elif scoring_type == "arc_json":
        parsed = extract_grids(output_text)
        result = {
            "scored": True,
            "type": scoring_type,
            "passed": parsed == expected,
            "expected": expected,
            "parsed_output": parsed,
        }
        if parsed is None:
            result["warning"] = "No grid could be extracted from model output"
        return result
    else:
        return {
            "scored": False,
            "warning": f"Unsupported scoring type: {scoring_type}",
        }

    return {
        "scored": True,
        "type": scoring_type,
        "passed": passed,
        "expected": expected,
    }


def build_prompt(case: Dict[str, Any]) -> str:
    system_prompt = case.get("system_prompt")
    user_prompt = str(case["prompt"])
    if not system_prompt:
        return user_prompt
    return (
        "System instructions:\n"
        f"{system_prompt.strip()}\n\n"
        "User request:\n"
        f"{user_prompt.strip()}"
    )


def find_manifest_path(model: str, models_root: Path) -> Optional[Path]:
    manifests_root = models_root / "manifests"
    if not manifests_root.exists():
        return None

    if ":" in model:
        name, tag = model.rsplit(":", 1)
    else:
        name, tag = model, "latest"

    name_parts = tuple(part for part in name.split("/") if part)
    if not name_parts:
        return None

    for candidate in manifests_root.rglob(tag):
        if not candidate.is_file():
            continue
        relative_parts = candidate.relative_to(manifests_root).parts
        if len(relative_parts) < len(name_parts) + 1:
            continue
        if tuple(relative_parts[-(len(name_parts) + 1) : -1]) == name_parts:
            return candidate
    return None


def snapshot_model_files(model: str, models_root: Path) -> Dict[str, Any]:
    snapshot: Dict[str, Any] = {
        "captured_at": utc_now(),
        "model": model,
        "models_root": str(models_root),
        "models_root_exists": models_root.exists(),
    }
    if not models_root.exists():
        snapshot["error"] = "models_root_missing"
        return snapshot

    manifest_path = find_manifest_path(model, models_root)
    if manifest_path is None:
        total_bytes = 0
        file_count = 0
        for path in models_root.rglob("*"):
            if path.is_file():
                stats = path.stat()
                total_bytes += stats.st_size
                file_count += 1
        snapshot.update(
            {
                "mode": "store_fallback",
                "manifest_path": None,
                "total_store_bytes": total_bytes,
                "total_store_file_count": file_count,
            }
        )
        return snapshot

    manifest_data: Dict[str, Any]
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        snapshot.update(
            {
                "mode": "manifest_unreadable",
                "manifest_path": str(manifest_path),
            }
        )
        return snapshot

    blob_entries: List[Dict[str, Any]] = []
    total_reported_bytes = 0
    total_actual_bytes = 0
    layer_entries: List[Dict[str, Any]] = []
    if isinstance(manifest_data.get("config"), dict):
        layer_entries.append(manifest_data["config"])
    if isinstance(manifest_data.get("layers"), list):
        layer_entries.extend(manifest_data["layers"])

    for entry in layer_entries:
        digest = entry.get("digest")
        if not digest:
            continue
        blob_name = digest.replace(":", "-")
        blob_path = models_root / "blobs" / blob_name
        actual_size = blob_path.stat().st_size if blob_path.exists() else None
        reported_size = entry.get("size")
        if isinstance(reported_size, int):
            total_reported_bytes += reported_size
        if isinstance(actual_size, int):
            total_actual_bytes += actual_size
        blob_entries.append(
            {
                "digest": digest,
                "media_type": entry.get("mediaType"),
                "reported_size_bytes": reported_size,
                "blob_path": str(blob_path),
                "blob_exists": blob_path.exists(),
                "blob_actual_size_bytes": actual_size,
            }
        )

    snapshot.update(
        {
            "mode": "manifest",
            "manifest_path": str(manifest_path),
            "manifest_size_bytes": manifest_path.stat().st_size,
            "manifest_json": manifest_data,
            "blob_files": blob_entries,
            "total_reported_blob_bytes": total_reported_bytes,
            "total_actual_blob_bytes": total_actual_bytes,
        }
    )
    return snapshot


class SystemSampler(threading.Thread):
    def __init__(
        self,
        output_path: Path,
        interval_seconds: int,
        state_provider,
    ) -> None:
        super().__init__(daemon=True)
        self.output_path = output_path
        self.interval_seconds = max(1, interval_seconds)
        self.state_provider = state_provider
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def sample_once(self) -> None:
        runner_state = self.state_provider()
        payload = {
            "captured_at": utc_now(),
            "runner_state": runner_state,
            "commands": {
                "uptime": run_command(["uptime"]),
                "vm_stat": run_command(["vm_stat"]),
                "memory_pressure": run_command(["memory_pressure"]),
                "swapusage": run_command(["sysctl", "vm.swapusage"]),
                "top": run_command(["top", "-l", "1", "-stats", "pid,command,cpu,mem,threads,state"]),
            },
        }
        append_jsonl(self.output_path, payload)

    def run(self) -> None:
        self.sample_once()
        while not self.stop_event.wait(self.interval_seconds):
            self.sample_once()


class BenchmarkRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stop_requested = False
        self.host, self.port = parse_host(args.host)
        self.current_socket: Optional[socket.socket] = None
        self.current_case_id: Optional[str] = None
        self.current_loop_index: Optional[int] = None
        self.models_root = Path(args.models_root).expanduser().resolve()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_slug = args.model.replace(":", "_").replace("/", "_")
        self.session_dir = Path(args.output_root).expanduser().resolve() / f"{timestamp}_{model_slug}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.interactions_path = self.session_dir / "interactions.jsonl"
        self.loops_path = self.session_dir / "loops.jsonl"
        self.interactions_csv_path = self.session_dir / "interactions.csv"
        self.loops_csv_path = self.session_dir / "loops.csv"
        self.case_summary_csv_path = self.session_dir / "case_summary.csv"
        self.benchmark_summary_csv_path = self.session_dir / "benchmark_summary.csv"
        self.case_aggregate: Dict[str, Dict[str, Any]] = {}
        self.benchmark_aggregate: Dict[str, Dict[str, Any]] = {}
        self.initialize_csv_outputs()

    def initialize_csv_outputs(self) -> None:
        write_csv_rows(self.interactions_csv_path, INTERACTION_CSV_FIELDS, [])
        write_csv_rows(self.loops_csv_path, LOOP_CSV_FIELDS, [])
        write_csv_rows(self.case_summary_csv_path, CASE_SUMMARY_CSV_FIELDS, [])
        write_csv_rows(self.benchmark_summary_csv_path, BENCHMARK_SUMMARY_CSV_FIELDS, [])

    def state_snapshot(self) -> Dict[str, Any]:
        return {
            "stop_requested": self.stop_requested,
            "current_loop_index": self.current_loop_index,
            "current_case_id": self.current_case_id,
            "model": self.args.model,
        }

    def handle_interrupt(self, signum, frame) -> None:
        del signum, frame
        self.stop_requested = True
        self.close_current_request()

    def close_current_request(self) -> None:
        """Hang up on Ollama, which makes it stop generating."""
        if self.current_socket is not None:
            try:
                self.current_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def capture_system_specs(self) -> None:
        specs = {
            "captured_at": utc_now(),
            "platform": sys.platform,
            "python": sys.version,
            "commands": {
                "uname": run_command(["uname", "-srm"]),
                "sw_vers": run_command(["sw_vers"]),
                "cpu_brand": run_command(["sysctl", "-n", "machdep.cpu.brand_string"]),
                "memory_bytes": run_command(["sysctl", "-n", "hw.memsize"]),
                "logical_cpus": run_command(["sysctl", "-n", "hw.logicalcpu"]),
                "physical_cpus": run_command(["sysctl", "-n", "hw.physicalcpu"]),
                "system_profiler": run_command(["system_profiler", "SPHardwareDataType", "SPSoftwareDataType"], timeout=120),
                "ollama_version": run_command(["ollama", "--version"]),
                "ollama_list": run_command(["ollama", "list"]),
            },
        }
        profile = specs["commands"]["system_profiler"]
        profile["stdout"] = redact(profile["stdout"])
        write_json(self.session_dir / "system_specs.json", specs)

    def model_error(self) -> Optional[str]:
        """Return why the model cannot run, or None if it can."""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            conn.request("POST", "/api/show", json.dumps({"model": self.args.model}))
            reply = conn.getresponse()
            body = reply.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException) as exc:
            return f"Cannot reach Ollama at {self.host}:{self.port}: {exc}"
        finally:
            conn.close()
        if reply.status == 404:
            return f"{self.args.model} is not installed. Run: ollama pull {self.args.model}"
        return None if reply.status == 200 else f"Ollama returned HTTP {reply.status}: {body[:500]}"

    def run_ollama_prompt(self, prompt_text: str) -> Dict[str, Any]:
        request = {
            "model": self.args.model,
            "prompt": prompt_text,
            "stream": True,
            "options": {"num_ctx": self.args.num_ctx, "num_predict": self.args.num_predict},
        }
        started_at = utc_now()
        started_mono = time.monotonic()
        response: List[str] = []
        thinking: List[str] = []
        ttft_seconds: Optional[float] = None
        final: Dict[str, Any] = {}
        error: Optional[str] = None

        conn = http.client.HTTPConnection(self.host, self.port)
        try:
            conn.connect()
            self.current_socket = conn.sock
            if self.stop_requested:
                self.close_current_request()
            conn.request("POST", "/api/generate", json.dumps(request))
            reply = conn.getresponse()
            if reply.status != 200:
                error = f"HTTP {reply.status}: {reply.read().decode('utf-8', errors='replace')[:500]}"
            else:
                for line in reply:
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        error = chunk["error"]
                        break
                    if ttft_seconds is None and (chunk.get("response") or chunk.get("thinking")):
                        ttft_seconds = round(time.monotonic() - started_mono, 6)
                    response.append(chunk.get("response") or "")
                    thinking.append(chunk.get("thinking") or "")
                    if chunk.get("done"):
                        final = chunk
                if not final and not error:
                    error = "Stream ended before the model finished"
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            self.current_socket = None
            conn.close()
        if error and self.stop_requested:
            error = "interrupted"

        return {
            "started_at": started_at,
            "error": error,
            "done_reason": final.get("done_reason"),
            "response": "".join(response),
            "thinking": "".join(thinking),
            "duration_seconds": round(time.monotonic() - started_mono, 6),
            "ttft_seconds": ttft_seconds,
            "load_seconds": round(final.get("load_duration", 0) / 1e9, 6) if final else None,
            "prompt_tokens": final.get("prompt_eval_count"),
            "output_tokens": final.get("eval_count"),
            "prompt_tokens_per_second": tokens_per_second(
                final.get("prompt_eval_count"), final.get("prompt_eval_duration")
            ),
            "output_tokens_per_second": tokens_per_second(final.get("eval_count"), final.get("eval_duration")),
        }

    def unload_model(self) -> Dict[str, Any]:
        return run_command(["ollama", "stop", self.args.model])

    def sleep_with_interrupt(self, total_seconds: int) -> None:
        remaining = total_seconds
        while remaining > 0 and not self.stop_requested:
            time.sleep(1)
            remaining -= 1

    def make_interaction_csv_row(self, record: Dict[str, Any]) -> Dict[str, Any]:
        result = record.get("result", {})
        evaluation = record.get("evaluation", {})
        return {
            "loop_index": record.get("loop_index"),
            "sequence": record.get("sequence"),
            "case_id": record.get("case_id"),
            "benchmark": record.get("benchmark"),
            "source": record.get("source"),
            "source_file": record.get("source_file"),
            "source_line": record.get("source_line"),
            "error": result.get("error"),
            "done_reason": result.get("done_reason"),
            "duration_seconds": result.get("duration_seconds"),
            "ttft_seconds": result.get("ttft_seconds"),
            "prompt_tokens": result.get("prompt_tokens"),
            "output_tokens": result.get("output_tokens"),
            "prompt_tokens_per_second": result.get("prompt_tokens_per_second"),
            "output_tokens_per_second": result.get("output_tokens_per_second"),
            "load_seconds": result.get("load_seconds"),
            "scored": evaluation.get("scored"),
            "passed": evaluation.get("passed"),
            "started_at": result.get("started_at"),
        }

    def blank_aggregate(self, benchmark: str, case_id: Optional[str] = None, source: Optional[str] = None) -> Dict[str, Any]:
        return {
            "benchmark": benchmark,
            "case_id": case_id,
            "source": source,
            "runs": 0,
            "scored_runs": 0,
            "passed_runs": 0,
            "failed_runs": 0,
            "errors": 0,
            "hit_output_limit": 0,
            "totals": {name: 0.0 for name in AVERAGED},
            "counts": {name: 0 for name in AVERAGED},
            "last_loop_index": None,
        }

    def update_aggregate_bucket(self, bucket: Dict[str, Any], record: Dict[str, Any]) -> None:
        result = record.get("result", {})
        evaluation = record.get("evaluation", {})
        bucket["runs"] += 1
        if evaluation.get("scored"):
            bucket["scored_runs"] += 1
            if evaluation.get("passed"):
                bucket["passed_runs"] += 1
            else:
                bucket["failed_runs"] += 1
        if result.get("error"):
            bucket["errors"] += 1
        if result.get("done_reason") == "length":
            bucket["hit_output_limit"] += 1
        for name in AVERAGED:
            value = result.get(name)
            if isinstance(value, (int, float)):
                bucket["totals"][name] += float(value)
                bucket["counts"][name] += 1

        bucket["last_loop_index"] = record.get("loop_index")

    def update_aggregate_stats(self, record: Dict[str, Any]) -> None:
        if record.get("case_id") == "__warmup__":
            return

        benchmark = record.get("benchmark") or "unlabeled"
        source = record.get("source")
        case_id = record.get("case_id")

        case_key = f"{benchmark}::{case_id}"
        if case_key not in self.case_aggregate:
            self.case_aggregate[case_key] = self.blank_aggregate(benchmark=benchmark, case_id=case_id, source=source)
        self.update_aggregate_bucket(self.case_aggregate[case_key], record)

        if benchmark not in self.benchmark_aggregate:
            self.benchmark_aggregate[benchmark] = self.blank_aggregate(benchmark=benchmark)
        self.update_aggregate_bucket(self.benchmark_aggregate[benchmark], record)

    def aggregate_to_csv_row(self, bucket: Dict[str, Any]) -> Dict[str, Any]:
        scored_runs = bucket["scored_runs"]
        passed_runs = bucket["passed_runs"]
        failed_runs = bucket["failed_runs"]
        pass_rate = None
        if scored_runs:
            pass_rate = round(passed_runs / scored_runs, 6)

        return {
            "benchmark": bucket.get("benchmark"),
            "case_id": bucket.get("case_id"),
            "source": bucket.get("source"),
            "runs": bucket["runs"],
            "scored_runs": scored_runs,
            "passed_runs": passed_runs,
            "failed_runs": failed_runs,
            "pass_rate": pass_rate,
            "errors": bucket["errors"],
            "hit_output_limit": bucket["hit_output_limit"],
            **{
                f"avg_{name}": average_or_none(bucket["totals"][name], bucket["counts"][name])
                for name in AVERAGED
            },
            "last_loop_index": bucket.get("last_loop_index"),
        }

    def refresh_summary_csvs(self) -> None:
        case_rows = [
            self.aggregate_to_csv_row(bucket)
            for _, bucket in sorted(self.case_aggregate.items(), key=lambda item: item[0])
        ]
        benchmark_rows = [
            self.aggregate_to_csv_row(bucket)
            for _, bucket in sorted(self.benchmark_aggregate.items(), key=lambda item: item[0])
        ]
        write_csv_rows(self.case_summary_csv_path, CASE_SUMMARY_CSV_FIELDS, case_rows)
        write_csv_rows(self.benchmark_summary_csv_path, BENCHMARK_SUMMARY_CSV_FIELDS, benchmark_rows)

    def append_interaction(self, record: Dict[str, Any]) -> None:
        append_jsonl(self.interactions_path, record)
        append_csv_row(self.interactions_csv_path, INTERACTION_CSV_FIELDS, self.make_interaction_csv_row(record))
        self.update_aggregate_stats(record)

    def write_loop_benchmark_summary(self, loop_dir: Path, interaction_records: List[Dict[str, Any]]) -> None:
        aggregate: Dict[str, Dict[str, Any]] = {}
        for record in interaction_records:
            if record.get("case_id") == "__warmup__":
                continue
            benchmark = record.get("benchmark") or "unlabeled"
            if benchmark not in aggregate:
                aggregate[benchmark] = self.blank_aggregate(benchmark=benchmark)
            self.update_aggregate_bucket(aggregate[benchmark], record)
        rows = [
            self.aggregate_to_csv_row(bucket)
            for _, bucket in sorted(aggregate.items(), key=lambda item: item[0])
        ]
        write_csv_rows(loop_dir / "benchmark_summary.csv", BENCHMARK_SUMMARY_CSV_FIELDS, rows)

    def run_loop(self, loop_index: int, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.current_loop_index = loop_index
        loop_dir = self.session_dir / f"loop_{loop_index:05d}"
        loop_dir.mkdir(parents=True, exist_ok=True)
        loop_started_at = utc_now()

        before_snapshot = snapshot_model_files(self.args.model, self.models_root)
        write_json(loop_dir / "model_snapshot_before.json", before_snapshot)
        write_json(
            loop_dir / "machine_state_before.json",
            {
                "captured_at": utc_now(),
                "ollama_ps": run_command(["ollama", "ps"]),
                "ollama_list": run_command(["ollama", "list"]),
            },
        )

        interaction_records: List[Dict[str, Any]] = []
        if self.args.warmup_prompt:
            self.current_case_id = "__warmup__"
            warmup_result = self.run_ollama_prompt(self.args.warmup_prompt)
            warmup_record = {
                "loop_index": loop_index,
                "sequence": 0,
                "case_id": "__warmup__",
                "benchmark": "warmup",
                "source": "runner",
                "prompt": self.args.warmup_prompt,
                "result": warmup_result,
                "evaluation": {"scored": False},
            }
            interaction_records.append(warmup_record)
            write_json(loop_dir / "warmup.json", warmup_record)
            self.append_interaction(warmup_record)

        for position, case in enumerate(cases, start=1):
            if self.stop_requested:
                break
            self.current_case_id = case["id"]
            prompt_text = build_prompt(case)
            result = self.run_ollama_prompt(prompt_text)
            if result["error"]:
                evaluation = {"scored": False, "warning": result["error"]}
            else:
                evaluation = evaluate_case(case, result["response"])
            record = {
                "loop_index": loop_index,
                "sequence": position,
                "case_id": case["id"],
                "benchmark": case.get("benchmark"),
                "source": case.get("source"),
                "source_file": case.get("_source_file"),
                "source_line": case.get("_source_line"),
                "prompt": prompt_text,
                "case": case,
                "result": result,
                "evaluation": evaluation,
            }
            interaction_records.append(record)
            write_json(loop_dir / f"{position:03d}_{case['id']}.json", record)
            self.append_interaction(record)

        unload_result = self.unload_model()
        after_snapshot = snapshot_model_files(self.args.model, self.models_root)
        write_json(loop_dir / "model_snapshot_after.json", after_snapshot)
        write_json(
            loop_dir / "machine_state_after.json",
            {
                "captured_at": utc_now(),
                "ollama_ps": run_command(["ollama", "ps"]),
                "ollama_list": run_command(["ollama", "list"]),
                "ollama_stop": unload_result,
            },
        )

        scored = [entry for entry in interaction_records if entry.get("evaluation", {}).get("scored")]
        passed = [entry for entry in scored if entry["evaluation"]["passed"]]
        measured = [entry for entry in interaction_records if entry.get("case_id") != "__warmup__"]
        avg_duration_seconds = average_or_none(
            sum(float(entry["result"].get("duration_seconds", 0.0)) for entry in measured),
            len(measured),
        )
        ttft_values = [
            float(entry["result"]["ttft_seconds"])
            for entry in measured
            if isinstance(entry["result"].get("ttft_seconds"), (int, float))
        ]
        avg_ttft_seconds = average_or_none(sum(ttft_values), len(ttft_values))
        pass_rate = None
        if scored:
            pass_rate = round(len(passed) / len(scored), 6)
        loop_summary = {
            "loop_index": loop_index,
            "started_at": loop_started_at,
            "ended_at": utc_now(),
            "interaction_count": len(interaction_records),
            "scored_count": len(scored),
            "passed_count": len(passed),
            "pass_rate": pass_rate,
            "avg_duration_seconds": avg_duration_seconds,
            "avg_ttft_seconds": avg_ttft_seconds,
            "stop_requested": self.stop_requested,
            "model_snapshot_before": str(loop_dir / "model_snapshot_before.json"),
            "model_snapshot_after": str(loop_dir / "model_snapshot_after.json"),
        }
        write_json(loop_dir / "summary.json", loop_summary)
        append_jsonl(self.loops_path, loop_summary)
        append_csv_row(self.loops_csv_path, LOOP_CSV_FIELDS, loop_summary)
        self.write_loop_benchmark_summary(loop_dir, interaction_records)
        self.refresh_summary_csvs()
        self.current_case_id = None
        return loop_summary

    def write_session_metadata(self, suites: List[Path], cases: List[Dict[str, Any]]) -> None:
        payload = {
            "created_at": utc_now(),
            "model": self.args.model,
            "pause_seconds": self.args.pause_seconds,
            "sample_interval_seconds": self.args.sample_interval,
            "max_loops": self.args.max_loops,
            "warmup_prompt": self.args.warmup_prompt,
            "models_root": str(self.models_root),
            "suite_files": [str(path) for path in suites],
            "case_count": len(cases),
            "cwd": os.getcwd(),
            "args": vars(self.args),
        }
        write_json(self.session_dir / "session.json", payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run repeatable macOS benchmarks against an Ollama model until interrupted."
    )
    parser.add_argument("--model", required=True, help="Ollama model tag, for example gemma4:e2b")
    parser.add_argument(
        "--suite",
        action="append",
        required=True,
        help="JSONL suite file or directory. Repeat to include multiple paths.",
    )
    parser.add_argument(
        "--output-root",
        default="runs",
        help="Directory where logs and snapshots will be written",
    )
    parser.add_argument(
        "--pause-seconds",
        type=int,
        default=60,
        help="Seconds to wait between loops after unloading the model",
    )
    parser.add_argument(
        "--sample-interval",
        type=int,
        default=5,
        help="Seconds between macOS system samples",
    )
    parser.add_argument(
        "--models-root",
        default="~/.ollama/models",
        help="Path to the local Ollama model store",
    )
    parser.add_argument(
        "--warmup-prompt",
        default="Reply with READY only.",
        help="Prompt used to force an initial model load before timed cases. Use an empty string to disable.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434",
        help="Ollama address. Defaults to OLLAMA_HOST, then 127.0.0.1:11434.",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=32768,
        help="Context size in tokens. Set explicitly because Ollama's default depends on each Mac's memory.",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=32768,
        help="Most tokens the model may generate per prompt, thinking included.",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=0,
        help="Optional loop cap for testing. 0 means run until Ctrl+C.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, discover suites, and write metadata without calling Ollama.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    suites = discover_suite_files(args.suite)
    cases = load_cases(suites)
    runner = BenchmarkRunner(args)
    runner.write_session_metadata(suites, cases)
    runner.capture_system_specs()

    if not args.dry_run and shutil.which("ollama") is None:
        print("ollama was not found in PATH. Install it or rerun with --dry-run.", file=sys.stderr)
        return 2

    if not args.dry_run:
        problem = runner.model_error()
        if problem:
            print(problem, file=sys.stderr)
            return 2
        if shutil.which("caffeinate"):
            # Keep the Mac awake until this process exits. A new session keeps Ctrl+C from ending it early.
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], start_new_session=True)

    signal.signal(signal.SIGINT, runner.handle_interrupt)
    signal.signal(signal.SIGTERM, runner.handle_interrupt)

    sampler = SystemSampler(
        output_path=runner.session_dir / "system_samples.jsonl",
        interval_seconds=args.sample_interval,
        state_provider=runner.state_snapshot,
    )
    sampler.start()

    try:
        if args.dry_run:
            print(f"Dry run complete. Session written to {runner.session_dir}")
            return 0

        loop_index = 1
        while not runner.stop_requested:
            runner.run_loop(loop_index, cases)
            if args.max_loops and loop_index >= args.max_loops:
                break
            if runner.stop_requested:
                break
            runner.sleep_with_interrupt(args.pause_seconds)
            loop_index += 1
    finally:
        sampler.stop()
        sampler.join(timeout=10)
        if shutil.which("ollama") is not None:
            unload_attempt = runner.unload_model()
            write_json(runner.session_dir / "final_unload_attempt.json", unload_attempt)

    print(f"Benchmark session finished. Logs are in {runner.session_dir}")
    return 130 if runner.stop_requested else 0


if __name__ == "__main__":
    raise SystemExit(main())

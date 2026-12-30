#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


def format_grid(grid: List[List[int]]) -> str:
    return json.dumps(grid, separators=(",", ":"))


def build_arc_prompt(task_id: str, payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "Solve this ARC-AGI task.",
        "Infer the transformation from the training examples and apply it to every test input.",
        "Return ONLY a JSON array of output grids for the test inputs, in order.",
        'Each output grid must be a nested integer array. Example: [[[1,2],[3,4]],[[5,5]]]',
        "",
        f"Task ID: {task_id}",
        "",
        "Training examples:",
    ]
    for index, pair in enumerate(payload["train"], start=1):
        lines.extend(
            [
                f"Train {index} input: {format_grid(pair['input'])}",
                f"Train {index} output: {format_grid(pair['output'])}",
            ]
        )
    lines.append("")
    lines.append("Test inputs:")
    for index, pair in enumerate(payload["test"], start=1):
        lines.append(f"Test {index} input: {format_grid(pair['input'])}")
    lines.append("")
    lines.append("Return the output grids as a JSON array only. No explanation, no markdown.")
    return "\n".join(lines)


def build_arc_cases(task_dir: Path, split_name: str, limit: int) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for index, task_path in enumerate(sorted(task_dir.glob("*.json")), start=1):
        if limit and index > limit:
            break
        payload = json.loads(task_path.read_text(encoding="utf-8"))
        task_id = task_path.stem
        expected = [pair["output"] for pair in payload["test"]]
        cases.append(
            {
                "id": f"arc_agi2_{split_name}_{task_id}",
                "benchmark": f"arc_agi2_{split_name}",
                "source": str(task_path),
                "dataset": "ARC-AGI-2",
                "split": split_name,
                "task_id": task_id,
                "prompt": build_arc_prompt(task_id, payload),
                "expected": expected,
                "scoring": {"type": "arc_json"},
                "metadata": {
                    "train_examples": len(payload.get("train", [])),
                    "test_examples": len(payload.get("test", [])),
                },
            }
        )
    return cases


def is_lcb_instance(payload: Dict[str, Any]) -> bool:
    required = {
        "question_title",
        "question_content",
        "platform",
        "question_id",
        "contest_id",
        "contest_date",
        "starter_code",
        "difficulty",
        "public_test_cases",
        "private_test_cases",
        "metadata",
    }
    return required.issubset(payload.keys())


def is_swe_instance(payload: Dict[str, Any]) -> bool:
    required = {
        "instance_id",
        "repo",
        "base_commit",
        "problem_statement",
        "patch",
        "test_patch",
    }
    return required.issubset(payload.keys())


def scan_json_like_files(root: Path) -> List[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
    )


def classify_local_files(files: List[Path]) -> Dict[str, List[str]]:
    lcb_matches: List[str] = []
    swe_matches: List[str] = []
    ignored: List[str] = []
    for path in files:
        try:
            with path.open("r", encoding="utf-8") as handle:
                first_line = handle.readline().strip()
            if not first_line:
                ignored.append(str(path))
                continue
            payload = json.loads(first_line)
        except Exception:
            ignored.append(str(path))
            continue
        if isinstance(payload, dict) and is_lcb_instance(payload):
            lcb_matches.append(str(path))
        elif isinstance(payload, dict) and is_swe_instance(payload):
            swe_matches.append(str(path))
        else:
            ignored.append(str(path))
    return {
        "livecodebench_files": lcb_matches,
        "swebench_files": swe_matches,
        "ignored_files": ignored,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare runnable benchmark JSONL files from locally checked out benchmark repos."
    )
    parser.add_argument("--tests-root", default="TESTS", help="Root directory containing benchmark repos")
    parser.add_argument("--output-dir", default="prepared_benchmarks", help="Where prepared JSONL suites are written")
    parser.add_argument(
        "--arc-split",
        default="evaluation",
        choices=["evaluation", "training", "both"],
        help="Which ARC-AGI-2 split(s) to prepare",
    )
    parser.add_argument("--arc-limit", type=int, default=0, help="Optional cap on ARC tasks per split. 0 keeps all.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tests_root = Path(args.tests_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    manifest: Dict[str, Any] = {
        "tests_root": str(tests_root),
        "output_dir": str(output_dir),
        "generated_at": None,
        "arc_agi_2": {},
        "livecodebench": {},
        "swebench": {},
    }

    from datetime import datetime, timezone

    manifest["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    arc_root = tests_root / "ARC-AGI-2-main" / "data"
    prepared_files: List[str] = []
    if arc_root.exists():
        splits = ["evaluation", "training"] if args.arc_split == "both" else [args.arc_split]
        for split_name in splits:
            split_dir = arc_root / split_name
            if not split_dir.exists():
                manifest["arc_agi_2"][split_name] = {"status": "missing_split_directory"}
                continue
            cases = build_arc_cases(split_dir, split_name, args.arc_limit)
            output_path = output_dir / f"arc_agi_2_{split_name}.jsonl"
            count = write_jsonl(output_path, cases)
            prepared_files.append(str(output_path))
            manifest["arc_agi_2"][split_name] = {
                "status": "prepared",
                "task_count": count,
                "output_file": str(output_path),
            }
    else:
        manifest["arc_agi_2"]["status"] = "repo_missing"

    lcb_root = tests_root / "LiveCodeBench-main"
    if lcb_root.exists():
        classified = classify_local_files(scan_json_like_files(lcb_root))
        if classified["livecodebench_files"]:
            manifest["livecodebench"] = {
                "status": "local_instance_files_found",
                "files": classified["livecodebench_files"],
                "note": "Importer support can be added once you confirm which local release files you want to use.",
            }
        else:
            manifest["livecodebench"] = {
                "status": "no_local_benchmark_instances_found",
                "note": "The repo contains harness code and prompts, but no bundled benchmark release files.",
            }
    else:
        manifest["livecodebench"] = {"status": "repo_missing"}

    swe_root = tests_root / "SWE-bench-main"
    if swe_root.exists():
        classified = classify_local_files(scan_json_like_files(swe_root))
        if classified["swebench_files"]:
            manifest["swebench"] = {
                "status": "local_instance_files_found",
                "files": classified["swebench_files"],
                "note": "Importer support can be added once you confirm which local SWE-bench dataset file you want to use.",
            }
        else:
            manifest["swebench"] = {
                "status": "no_local_benchmark_instances_found",
                "note": "The repo contains harness code and docs, but no bundled SWE-bench dataset instances.",
            }
    else:
        manifest["swebench"] = {"status": "repo_missing"}

    manifest["prepared_suite_files"] = prepared_files
    manifest_path = output_dir / "manifest.json"
    write_json(manifest_path, manifest)
    print(f"Wrote benchmark preparation manifest to {manifest_path}")
    for path in prepared_files:
        print(f"Prepared suite: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

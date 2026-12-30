#!/usr/bin/env python3

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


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


def normalize_identifier(value: str) -> str:
    lowered = value.strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")


def infer_split_from_name(path: Path) -> str:
    lowered = path.stem.lower()
    for split in ["train", "dev", "test", "validation", "val"]:
        if lowered.endswith(f"_{split}") or f"-{split}" in lowered or lowered == split:
            return split
    return "unknown"


def discover_files(input_path: Path, extension: str) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(path for path in input_path.rglob(f"*{extension}") if path.is_file())


def apply_subset(rows: List[Dict[str, Any]], skip: int, limit: int, shuffle_rows: bool, seed: int) -> List[Dict[str, Any]]:
    working = list(rows)
    if shuffle_rows:
        random.Random(seed).shuffle(working)
    if skip > 0:
        working = working[skip:]
    if limit > 0:
        working = working[:limit]
    return working


def parse_mmlu_subject_and_split(path: Path) -> Tuple[str, str]:
    stem = path.stem
    for suffix in ["_train", "_dev", "_test", "_validation", "_val"]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)], suffix[1:]
    return stem, infer_split_from_name(path)


def build_mmlu_records(args: argparse.Namespace) -> List[Dict[str, Any]]:
    input_path = Path(args.input).expanduser().resolve()
    records: List[Dict[str, Any]] = []
    subject_filter = {normalize_identifier(value) for value in args.subject}
    subject_contains = [value.lower() for value in args.subject_contains]

    for csv_path in discover_files(input_path, ".csv"):
        subject_raw, split = parse_mmlu_subject_and_split(csv_path)
        subject = normalize_identifier(subject_raw)
        if args.split != "all" and split != args.split:
            continue
        if subject_filter and subject not in subject_filter:
            continue
        if subject_contains and not any(fragment in subject for fragment in subject_contains):
            continue

        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for index, row in enumerate(reader, start=1):
                question = row["question"].strip()
                prompt = (
                    f"Subject: {subject_raw.replace('_', ' ')}\n\n"
                    f"Question: {question}\n"
                    f"A. {row['A'].strip()}\n"
                    f"B. {row['B'].strip()}\n"
                    f"C. {row['C'].strip()}\n"
                    f"D. {row['D'].strip()}"
                )
                records.append(
                    {
                        "id": f"mmlu_{subject}_{split}_{index:05d}",
                        "benchmark": "mmlu",
                        "source": f"mmlu/{subject}/{split}",
                        "dataset": "mmlu",
                        "subject": subject,
                        "split": split,
                        "system_prompt": "Answer with the single best option letter only.",
                        "prompt": prompt,
                        "expected": row["answer"].strip().lower(),
                        "scoring": {"type": "exact"},
                    }
                )
    return apply_subset(records, args.skip, args.limit, args.shuffle, args.seed)


def extract_gsm8k_answer(answer_text: str) -> str:
    if "####" in answer_text:
        answer_text = answer_text.split("####", 1)[1]
    cleaned = answer_text.strip().replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not match:
        raise ValueError(f"Could not extract numeric GSM8K answer from: {answer_text!r}")
    return match.group(0)


def build_gsm8k_records(args: argparse.Namespace) -> List[Dict[str, Any]]:
    input_path = Path(args.input).expanduser().resolve()
    records: List[Dict[str, Any]] = []
    for jsonl_path in discover_files(input_path, ".jsonl"):
        split = args.split_label or infer_split_from_name(jsonl_path)
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for index, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                expected = extract_gsm8k_answer(row["answer"])
                records.append(
                    {
                        "id": f"gsm8k_{split}_{index:05d}",
                        "benchmark": "gsm8k",
                        "source": f"gsm8k/{split}",
                        "dataset": "gsm8k",
                        "split": split,
                        "prompt": f"{row['question'].strip()}\n\nReply with digits only.",
                        "expected": expected,
                        "scoring": {"type": "numeric", "tolerance": 0.0},
                    }
                )
    return apply_subset(records, args.skip, args.limit, args.shuffle, args.seed)


def extract_arc_choices(question_payload: Any) -> List[Tuple[str, str]]:
    choices = question_payload.get("choices") if isinstance(question_payload, dict) else None
    if isinstance(choices, dict):
        labels = choices.get("label", [])
        texts = choices.get("text", [])
        return [(str(label).strip(), str(text).strip()) for label, text in zip(labels, texts)]
    if isinstance(choices, list):
        extracted = []
        for entry in choices:
            extracted.append((str(entry["label"]).strip(), str(entry["text"]).strip()))
        return extracted
    return []


def build_arc_records(args: argparse.Namespace) -> List[Dict[str, Any]]:
    input_path = Path(args.input).expanduser().resolve()
    records: List[Dict[str, Any]] = []
    for jsonl_path in discover_files(input_path, ".jsonl"):
        lowered_name = jsonl_path.name.lower()
        difficulty = "challenge" if "challenge" in lowered_name else "easy" if "easy" in lowered_name else "unknown"
        if args.difficulty != "all" and difficulty != args.difficulty:
            continue
        split = infer_split_from_name(jsonl_path)
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for index, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                question_payload = row.get("question", {})
                stem = question_payload.get("stem", row.get("question", "")).strip()
                choices = extract_arc_choices(question_payload)
                option_lines = [f"{label}. {text}" for label, text in choices]
                benchmark = f"arc_{difficulty}" if difficulty != "unknown" else "arc"
                records.append(
                    {
                        "id": f"{benchmark}_{split}_{index:05d}",
                        "benchmark": benchmark,
                        "source": f"arc/{difficulty}/{split}",
                        "dataset": "arc",
                        "difficulty": difficulty,
                        "split": split,
                        "system_prompt": "Answer with the single best option label only.",
                        "prompt": f"Question: {stem}\n" + "\n".join(option_lines),
                        "expected": str(row["answerKey"]).strip().lower(),
                        "scoring": {"type": "exact"},
                    }
                )
    return apply_subset(records, args.skip, args.limit, args.shuffle, args.seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert local public benchmark files into the JSONL format used by the Ollama loop runner."
    )
    subparsers = parser.add_subparsers(dest="dataset", required=True)

    common_help = "Optional max record count after filtering and shuffling. 0 keeps all rows."

    mmlu_parser = subparsers.add_parser("mmlu_csv", help="Convert local MMLU-style CSV files.")
    mmlu_parser.add_argument("--input", required=True, help="CSV file or directory containing MMLU CSV files")
    mmlu_parser.add_argument("--output", required=True, help="Output JSONL path")
    mmlu_parser.add_argument("--split", default="all", choices=["all", "train", "dev", "test", "validation", "val"])
    mmlu_parser.add_argument("--subject", action="append", default=[], help="Exact normalized subject to keep")
    mmlu_parser.add_argument(
        "--subject-contains",
        action="append",
        default=[],
        help="Keep subjects containing this substring after normalization",
    )
    mmlu_parser.add_argument("--limit", type=int, default=0, help=common_help)
    mmlu_parser.add_argument("--skip", type=int, default=0, help="Skip this many rows after filtering")
    mmlu_parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before applying skip/limit")
    mmlu_parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    mmlu_parser.set_defaults(builder=build_mmlu_records)

    gsm8k_parser = subparsers.add_parser("gsm8k_jsonl", help="Convert local GSM8K JSONL files.")
    gsm8k_parser.add_argument("--input", required=True, help="JSONL file or directory containing GSM8K data")
    gsm8k_parser.add_argument("--output", required=True, help="Output JSONL path")
    gsm8k_parser.add_argument("--split-label", default="", help="Override the split label written into output rows")
    gsm8k_parser.add_argument("--limit", type=int, default=0, help=common_help)
    gsm8k_parser.add_argument("--skip", type=int, default=0, help="Skip this many rows after filtering")
    gsm8k_parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before applying skip/limit")
    gsm8k_parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    gsm8k_parser.set_defaults(builder=build_gsm8k_records)

    arc_parser = subparsers.add_parser("arc_jsonl", help="Convert local ARC JSONL files.")
    arc_parser.add_argument("--input", required=True, help="JSONL file or directory containing ARC data")
    arc_parser.add_argument("--output", required=True, help="Output JSONL path")
    arc_parser.add_argument("--difficulty", default="all", choices=["all", "challenge", "easy"])
    arc_parser.add_argument("--limit", type=int, default=0, help=common_help)
    arc_parser.add_argument("--skip", type=int, default=0, help="Skip this many rows after filtering")
    arc_parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before applying skip/limit")
    arc_parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    arc_parser.set_defaults(builder=build_arc_records)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = Path(args.output).expanduser().resolve()
    records = args.builder(args)
    written = write_jsonl(output_path, records)
    args_dict = {key: value for key, value in vars(args).items() if key != "builder"}

    metadata = {
        "dataset": args.dataset,
        "output": str(output_path),
        "record_count": written,
        "args": args_dict,
    }
    metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
    write_json(metadata_path, metadata)

    print(f"Wrote {written} benchmark rows to {output_path}")
    print(f"Metadata written to {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

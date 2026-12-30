#!/usr/bin/env python3
"""Re-score one run from its zip: undo Ollama's word wrap, then grade the full answer.

usage: rescore.py ZIP RUN_DIR_NAME OUT.csv      (no args = self-check)
Reads interactions.jsonl straight from the zip, writes one CSV row per attempt.
"""

import csv
import io
import json
import re
import sys
import unicodedata
import zipfile

ESC_K = "\x1b[K\n"


def w(ch):
    if ch < "\x7f":
        return 0 if ch < " " else 1
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def wrap(text, W=80):
    """Port of displayResponse() in ollama v0.20.7 cmd/cmd.go."""
    out, L, buf = [], 0, ""
    for ch in text:
        if L + 1 > W - 5:
            bw = sum(map(w, buf))
            if bw > W - 10:
                out.append(buf + ch)
                buf = ""
                L = 0
                continue
            out.append((f"\x1b[{bw}D" if bw else "") + ESC_K + buf + ch)
            L = bw + w(ch)
        else:
            out.append(ch)
            L += w(ch)
            if w(ch) >= 2 or ch in " \t":
                buf = ""
            elif ch in "\n\r":
                L = 0
                buf = ""
            else:
                buf += ch
    return "".join(out)


def unwrap(s, W=80):
    """Exact inverse of wrap(). Raises ValueError if s is not something wrap() could emit."""
    out, L, buf, i, n = [], 0, "", 0, len(s)
    while i < n:
        if L + 1 > W - 5:
            bw = sum(map(w, buf))
            long = bw > W - 10
            pre = buf if long else (f"\x1b[{bw}D" if bw else "") + ESC_K + buf
            if not s.startswith(pre, i) or i + len(pre) >= n:
                raise ValueError(i)
            i += len(pre)
            ch = s[i]
            i += 1
            out.append(ch)
            if long:
                buf = ""
                L = 0
            else:
                L = bw + w(ch)
        else:
            ch = s[i]
            i += 1
            out.append(ch)
            L += w(ch)
            if w(ch) >= 2 or ch in " \t":
                buf = ""
            elif ch in "\n\r":
                L = 0
                buf = ""
            else:
                buf += ch
    return "".join(out)


def is_grid(g):
    return (
        isinstance(g, list)
        and g
        and all(isinstance(r, list) and r and all(type(c) is int for c in r) for r in g)
    )


def parse_answer(text):
    """Last outermost JSON value that is a grid or a list of grids. Returns list of grids or None."""
    dec, i, found = json.JSONDecoder(), 0, None
    while m := re.compile(r"\[").search(text, i):
        try:
            v, end = dec.raw_decode(text, m.start())
        except (json.JSONDecodeError, RecursionError):
            i = m.start() + 1
            continue
        if is_grid(v):
            found = ("grid", [v])
        elif isinstance(v, list) and v and all(map(is_grid, v)):
            found = ("list", v)
        i = end
    return found or (None, None)


MARK = "...done thinking.\n\n"


def split(stdout):
    s = stdout[:-2] if stdout.endswith("\n\n") else stdout
    think, mark, ans = s.partition(MARK)
    if not mark:
        return (think, None) if s.startswith("Thinking...\n") else ("", s)
    return think, ans


def grade(rec):
    r = rec["result"]
    think, ans = split(r["stdout"])
    exp = rec["case"]["expected"]
    try:
        t = unwrap(think.removeprefix("Thinking...\n"))
        tbad = 0
    except ValueError:
        t = re.sub(r"(\x1b\[\d*D)?\x1b\[K\n", "", think)
        tbad = 1
    abad = 0
    a = ""
    if ans is not None:
        try:
            a = unwrap(ans)
        except ValueError:
            a = ans
            abad = 1
    kind, grids = parse_answer(a) if ans is not None else (None, None)
    raw_kind, raw_grids = parse_answer(ans) if ans is not None else (None, None)
    hits = sum(g == e for g, e in zip(grids or [], exp))
    shape = sum(
        [len(g), len(g[0])] == [len(e), len(e[0])] and len({len(x) for x in g}) == 1
        for g, e in zip(grids or [], exp)
    )
    return dict(
        loop=rec["loop_index"],
        case=rec["case_id"].rsplit("_", 1)[-1],
        started=r["started_at"],
        dur=r["duration_seconds"],
        ttft=r["ttft_seconds"],
        chars_logged=len(r["stdout"]),
        chars_think=len(t),
        chars_answer=len(a),
        think_unwrap_fail=tbad,
        answer_unwrap_fail=abad,
        finished=int(ans is not None and a.strip() != ""),
        parsed=kind or "",
        tests=len(exp),
        right_count=int(grids is not None and len(grids) == len(exp)),
        grids_correct=hits,
        grids_shape_ok=shape,
        solved=int(grids is not None and len(grids) == len(exp) == hits),
        solved_no_unwrap=int(raw_grids == exp),
        original_pass=int(bool(rec["evaluation"].get("passed"))),
    )


def main(zp, run, out):
    with zipfile.ZipFile(zp) as z, z.open(f"LLM Testing/runs/{run}/interactions.jsonl") as f, open(
        out, "w", newline=""
    ) as o:
        wr = None
        for line in io.TextIOWrapper(f, "utf-8"):
            rec = json.loads(line)
            if rec["case_id"] == "__warmup__":
                continue
            row = grade(rec)
            if wr is None:
                wr = csv.DictWriter(o, row.keys())
                wr.writeheader()
            wr.writerow(row)


def selfcheck():
    grid = json.dumps([[[i % 10 for i in range(30)]] * 30], separators=(",", ":"))
    for t in (
        grid,
        "words " * 60 + "\nend",
        "x" * 75,
        "x" * 76,
        "a" * 400 + " b\n" + grid,
        json.dumps([[[1] * 30] * 30], indent=2),
        "é漢字 " * 50,
    ):
        assert unwrap(wrap(t)) == t
    assert wrap(grid) != grid and parse_answer(unwrap(wrap(grid)))[1] == json.loads(grid)
    assert parse_answer("```json\n[[1,2],[3,4]]\n```") == ("grid", [[[1, 2], [3, 4]]])
    assert parse_answer("nope [1,2]") == (None, None)
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) == 4 else selfcheck()

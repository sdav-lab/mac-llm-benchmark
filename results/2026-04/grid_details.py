"""Write data/grids.csv: one row per expected test grid per attempt.

usage: grid_details.py FOLDER_WITH_THE_THREE_ZIPS
cell_acc is the share of cells right when the answer has the right size. copy_acc is the score
for returning the test input unchanged. hash identifies repeated answers.
"""

import os
import sys
import json
import re
import zipfile
import csv
import hashlib
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore import split, unwrap, parse_answer

P = sys.argv[1] + "/" if len(sys.argv) > 1 else ""
RUNS = {
    "mini_e2b": ("Mac_Mini_LLM Testing.zip", "20260415_110656_gemma4_e2b"),
    "studio1_e2b": ("Studio 1_LLM Testing.zip", "20260415_110553_gemma4_e2b"),
    "studio2_e2b": ("Studio 2_LLM Testing.zip", "20260415_110426_gemma4_e2b"),
    "studio2_26b": ("Studio 2_LLM Testing.zip", "20260416_200509_gemma4_26b"),
}


def acc(a, b):
    n = sum(map(len, b))
    return sum(x == y for r, s in zip(a, b) for x, y in zip(r, s)) / n


def sh(g):
    return [len(g), len(g[0])] if len({len(r) for r in g}) == 1 else None


def work(job):
    n, z, names = job
    out = []
    with zipfile.ZipFile(P + z) as zz:
        for nm in names:
            r = json.loads(zz.read(nm))
            c = r["case"]["task_id"]
            _, an = split(r["result"]["stdout"])
            _, g = parse_answer(unwrap(an)) if an is not None else (None, None)
            exp = r["case"]["expected"]
            ins = [json.loads(x) for x in re.findall(r"^Test \d+ input: (.*)$", r["prompt"], re.M)]
            for i, e in enumerate(exp):
                gi = g[i] if g and i < len(g) else None
                ok = gi is not None and sh(gi) == sh(e)
                out.append(
                    [
                        n,
                        r["loop_index"],
                        c,
                        i,
                        len(r["prompt"]),
                        int(gi is not None),
                        int(ok),
                        round(acc(gi, e), 5) if ok else "",
                        int(sh(ins[i]) == sh(e)),
                        round(acc(ins[i], e), 5) if sh(ins[i]) == sh(e) else "",
                        int(gi == ins[i]),
                        hashlib.md5(json.dumps(gi).encode()).hexdigest()[:10] if gi else "",
                    ]
                )
    return out


if __name__ == "__main__":
    jobs = []
    for n, (z, run) in RUNS.items():
        nm = [
            x
            for x in zipfile.ZipFile(P + z).namelist()
            if re.search(rf"^LLM Testing/runs/{run}/loop_\d+/\d+_arc_agi2_evaluation_\w+\.json$", x)
        ]
        jobs += [(n, z, nm[i : i + 500]) for i in range(0, len(nm), 500)]
    with mp.Pool(8) as p, open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/grids.csv"), "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            "run,loop,case,test,prompt_chars,parsed,shape_ok,cell_acc,same_shape_as_input,copy_acc,is_copy,hash".split(
                ","
            )
        )
        for o in p.imap(work, jobs):
            w.writerows(o)

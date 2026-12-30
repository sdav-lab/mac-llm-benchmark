# Local LLMs on a Mac mini and two Mac Studios

I ran two local models on three Macs loaned by Apple, for up to six weeks, and logged 28,883 attempts at ARC-AGI-2 puzzles. This repository holds the results, the charts and the benchmark script.

![Animation of each Mac working through the same 120 puzzles](results/2026-04/charts/race.gif)

## What I found

- **The Mac Studio (M4 Max) was about 3 times as fast as the Mac mini (M4)** on the same model.
- **gemma4:e2b solved none of the 120 puzzles** in 27,107 attempts. gemma4:26b solved one puzzle, in 6 of its 15 tries.
- **6% of gemma4:26b's attempts used half of its running time.** They kept generating until Ollama cut them off.
- **Answers that looked close were worse than doing nothing.** Copying the puzzle's input unchanged matched more cells than either model did on average.
- **My first scores were all 0% because my grader was broken.** It compared the last row of each grid with the whole answer. I rebuilt the answers from the logs and graded them again.

![How the broken grader scored a right answer as zero](results/2026-04/charts/grader.png)

## Results

| | Mac mini | Studio 1 | Studio 2 | Studio 2 |
|---|---|---|---|---|
| Chip and memory | M4, 32 GB | M4 Max, 36 GB | M4 Max, 36 GB | M4 Max, 36 GB |
| Model | gemma4:e2b | gemma4:e2b | gemma4:e2b | gemma4:26b |
| Tokens per second | 32 | 101 | 96 | 61 |
| Median time per task | 152 s | 50 s | 53 s | 313 s |
| Attempts | 1,421 | 23,769 | 1,917 | 1,776 |
| Attempts solved | 0 | 0 | 0 | 6 |

![Outcome of every attempt at every puzzle](results/2026-04/charts/outcomes.png)

The [full report](results/2026-04/REPORT.md) has the method, the limits and the other charts. Tokens per second is estimated from the attempts that reached the output limit, and only 2 of those were on the mini.

## Run it yourself

You need macOS, Python 3.9 or later and [Ollama](https://ollama.com). The script uses only the Python standard library.

The April 2026 runs used Ollama 0.20.7. A current Ollama is needed now to pull gemma4:e2b. A test on 30 December 2026 found Ollama 0.20.6 could not pull that model.

```bash
ollama pull gemma4:e2b
./scripts/run_gemma4_e2b_loop.sh --max-loops 1
```

That runs a few short example prompts. To run ARC-AGI-2, clone it and build the prompt file first:

```bash
git clone https://github.com/arcprize/ARC-AGI-2 TESTS/ARC-AGI-2-main
./scripts/prepare_repo_benchmarks.py
./scripts/run_gemma4_e2b_loop.sh --max-loops 1
```

The smoke suite case sorting_csv expects spaces after the commas. A correct sorted list written as 2,2,7,9,14 is graded wrong.

To run any other model, or every model in the batch script:

```bash
MODEL=qwen3.5:27b ./scripts/run_ollama_loop.sh --max-loops 1
MAX_LOOPS=3 ./scripts/run_all_loop.sh
```

Pull each model before you start. The script stops with a message if a model is missing. Press Ctrl+C to stop early. The logs up to that point are kept.

| Option | Default | Meaning |
|---|---|---|
| `--max-loops` | no limit | Passes through the prompts. `run_all_loop.sh` uses 3. |
| `--num-predict` | 32768 | Most tokens per answer, reasoning included |
| `--num-ctx` | 32768 | Context size in tokens |
| `--pause-seconds` | 60 | Wait between passes |
| `--host` | `127.0.0.1:11434` | Ollama address |

Each run writes a folder under `runs/`. `interactions.csv` has one row per prompt and `benchmark_summary.csv` has the totals.

## What is here

| Path | Contents |
|---|---|
| `scripts/` | The benchmark script, launchers and tests |
| `benchmarks/`, `examples/` | Short sample prompts |
| `results/2026-04/REPORT.md` | The full report |
| `results/2026-04/data/` | One row per attempt, one row per test grid, and the small files the charts need |
| `results/2026-04/rescore.py`, `grid_details.py` | The code that repaired and regraded the logs |
| `results/2026-04/make_charts.py` | Rebuilds every chart from `data/`. Needs matplotlib. |

The raw logs are not included. They are about 37 GB unpacked and contain serial numbers.

Run the tests with `python3 scripts/test_benchmark.py`.

## Credits

The puzzles come from [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2), licensed under Apache 2.0. Apple loaned the three Macs. AI helped with the analysis.

## License

The code is under the [MIT License](LICENSE). The ARC-AGI-2 puzzle data in `results/2026-04/data/` keeps its Apache 2.0 license.

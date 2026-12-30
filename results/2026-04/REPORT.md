# Local LLM runs on three loaned Macs, April to May 2026

All figures come from the logs of the three Macs. I regraded every answer because the original scores were wrong (see "The original scores are invalid").

## Summary

Three Macs ran the 120 public evaluation tasks of ARC-AGI-2 in a loop through Ollama 0.20.7. The logs hold 28,883 task attempts.

- The Mac Studios (M4 Max) generated text about 3 times as fast as the Mac mini (M4) on the same model, `gemma4:e2b`. The rates were about 101 and 96 tokens per second on the Studios and 32 on the mini.
- `gemma4:e2b` solved nothing in 27,107 attempts. `gemma4:26b` solved one task, `2ba387bc`, in 6 of its 15 tries. That is 6 correct attempts out of 1,776, or 0.3%.
- `gemma4:26b` got the output dimensions right on 49% of test grids. `gemma4:e2b` managed 12%.
- `gemma4:26b` often failed to stop. 113 attempts (6%) ran until Ollama cut them off, and they used 169 of the run's 328 hours.
- The Mac mini was asleep for about 94% of its six weeks. It completed 1,421 attempts in 43 days. Studio 1 completed 23,769 in 15 days.

## What ran where

| | Mac mini | Studio 1 | Studio 2, first run | Studio 2, second run |
|---|---|---|---|---|
| Chip | M4, 10 CPU cores | M4 Max, 14 CPU cores | M4 Max, 14 CPU cores | same machine |
| Memory | 32 GB | 36 GB | 36 GB | 36 GB |
| Model | gemma4:e2b (7.2 GB) | gemma4:e2b (7.2 GB) | gemma4:e2b (7.2 GB) | gemma4:26b (17 GB) |
| Dates (UTC) | Apr 15 to May 28 | Apr 15 to Apr 30 | Apr 15 to Apr 17 | Apr 17 to Apr 30 |
| Task attempts | 1,421 | 23,769 | 1,917 | 1,776 |
| Full passes through the 120 tasks | 11 | 198 | 15 | 14 |

All three Macs ran macOS 26.3.1. Ollama reported 100% GPU placement and a 32,768-token context wherever the logs caught a loaded model.

The logs also contain ten setup runs dated April 13, copied from a fourth machine. I left them out.

## Hardware comparison: same model, three machines

![Generation speed by machine and model](charts/speed.png)

| gemma4:e2b | Mac mini | Studio 1 | Studio 2 |
|---|---|---|---|
| Generation speed, tokens per second | 32 | 101 | 96 |
| Median time per task | 152 s | 50 s | 53 s |
| 90th percentile time per task | 226 s | 75 s | 79 s |
| Median time to first output | 7.5 s | 2.5 s | 2.6 s |
| Attempts per day of elapsed time | 33 | 1,579 | 1,394 |

**Mini against Studio.** Studio 1 was faster on all 120 tasks. The typical task took 3.0 times as long on the mini.

![Median seconds per task, mini against Studio 1](charts/per_task.png)

**Studio against Studio.** The two Studios have the same model number, but Studio 2 generated text about 6% slower across the tasks. Time to first output differed by only 1%. The logs do not explain the gap. The script recorded per-process CPU with `top -l 1`, which reports 0% for every process, so background load cannot be checked.

**Stability.** Studio 1 held its speed for 15 days. Single passes varied by about 5% either way, with no upward or downward trend. Averaged over blocks of 33 passes, the rate stayed within 0.3%.

![Studio 1 speed for each pass](charts/stability.png)

**Memory.** No run added any swap writes. With 26b loaded, macOS reported about 41% of memory free on the 36 GB Studio, against 74% with e2b.

## Model comparison: same machine, two models

![The one task gemma4:26b solved](charts/puzzle.png)

In this example, e2b's answer matches the output of the first training example on 124 of 128 cells. It mostly repeated the example and did not solve the test.

| Studio 2 | gemma4:e2b | gemma4:26b |
|---|---|---|
| Tasks solved at least once, of 120 | 0 | 1 |
| Attempts solved | 0 of 1,917 | 6 of 1,776 |
| Test grids correct | 0 of 2,668 | 10 of 2,472 |
| Test grids with the right dimensions | 12% | 49% |
| Attempts with the right number of grids | 62% | 68% |
| Generation speed, tokens per second | 96 | 61 |
| Median output length, characters | 10,916 | 43,052 |
| Median time per task | 53 s | 313 s |
| Mean time per task | 60 s | 665 s |
| Attempts that hit the output limit | 2 (0.1%) | 113 (6.4%) |

26b is slower for two reasons. It generates about a third fewer tokens per second, and it writes about four times as much text per task.

The 10 correct grids from 26b are 6 on `2ba387bc`, 3 on `f931b4a8` (one of its two tests) and 1 on `1ae2feb7` (one of its three tests). ARC-AGI-2 scores two guesses per test. These figures treat each pass as a single guess, so do not compare them directly with leaderboard scores.

The 113 capped attempts cover 57 different tasks. Task `981571dc` hit the limit in 11 passes. Ollama stops generation at 10 times the context size, which is 327,680 tokens here. Each capped 26b attempt took about 90 minutes.

![How long attempts took, by model](charts/durations.png)

### Longer reasoning did not help

26b's longest answers were its worst. In the fifth of attempts with the shortest reasoning, 61% had every grid the right size. In the longest fifth, 37% did. Attempts that hit the output limit are left out.

Part of that gap is harder puzzles taking longer. Within the same puzzle, the shorter half of the attempts got the size right 53% of the time and the longer half 47%.

![Right-sized answers by length of reasoning](charts/reasoning_length.png)

### The same question gets different answers

Asked the same puzzle again, both models often gave a different answer. On `2ba387bc`, e2b gave 71 different results in 198 tries on Studio 1. The picture shows 15 tries by each model on Studio 2.

![Fifteen tries at puzzle 2ba387bc by each model](charts/tries.png)

## Wrong answers that look close

An answer with the right size often matches most of the correct grid. That says little about whether the model found the rule, because many ARC puzzles change only a few cells of the input.

I compared right-sized answers with the score for handing back the test input unchanged. The comparison covers tests where the output is as big as the input.

| | gemma4:e2b, all machines | gemma4:26b |
|---|---|---|
| Right-sized answers compared | 4,078 | 1,113 |
| Average share of cells correct | 70% | 78% |
| Same, for the input copied unchanged | 84% | 81% |

On average both models did worse than copying. A cell-match score would have made these runs look much better than they were, so this report counts only exact answers as solved.

![Model answers against copying the input](charts/near_misses.png)

## The original scores are invalid

The original CSVs show a 0% pass rate for every run. The script could not have recorded a pass on this benchmark, for two reasons.

1. **The grader compared the wrong value.** `extract_json_value_from_text` in `ollama_mac_benchmark.py` keeps the last piece of JSON it can parse. For a grid, that is the last row. The grader then compared one row with the full answer.
2. **Ollama altered the saved text.** `ollama run` wrapped its output at 80 columns even though the script was capturing it. On long grid rows, the wrapping prints part of the row twice. None of the 6 correct 26b answers can be read correctly from the raw log.

I reversed the wrapping with the logic from the Ollama 0.20.7 source and regraded whole answers. The reversal succeeded on the final answer of all 28,883 attempts. As a second check, I searched every final answer for the expected grids as plain text and found the same 10 matches. The code is in `rescore.py` and the per-attempt results are in `data/`.

The duplicated text also inflates the character and word rates in the original CSVs. They are not published here.

## The Mac mini slept

![Attempts completed over time](charts/progress.png)

The mini's system log should have an entry every 5 seconds. It has 4,056 gaps longer than 30 seconds, and they add up to 976 of 1,039 hours. The typical gap is about 15 minutes. The task timers stopped during the gaps, which is what happens when a Mac sleeps.

Sleep cut the number of attempts, but it did not distort the speed figures. Attempts with no gap ran at 76 characters per second after first output, and attempts with a gap ran at 77. Use the mini's time per task. Do not use its attempts per day as a hardware result.

The mini woke for about 3 minutes in a typical hour, day and night.

![Minutes the Mac mini was awake in each hour](charts/sleep.png)

## Limits

- The script did not record token counts. The tokens-per-second figures come from attempts that hit the 327,680-token limit: 2 on the mini, 7 on Studio 1, 2 on Studio 2 with e2b and 113 with 26b. They describe very long outputs. The time-per-task figures use every attempt.
- Only two of the eight models in the script ran. `run_all_loop.sh` never got past a model on its own, because each loop runs until someone presses Ctrl+C. There are no April 15 or later results for gemma4:31b, qwen3.5, nemotron-cascade-2 or olmo-3.1.
- 26b ran only on Studio 2, so there is no hardware comparison for the larger model.
- LiveCodeBench and SWE-bench never ran. Their folders held code but no test data.
- The script did not record power, temperature or GPU use.

## Changes made to the script since these runs

The script in this repository is not the one that produced these results. It now:

1. Calls Ollama's HTTP API in place of `ollama run`. The API returns unwrapped text and exact token counts.
2. Grades the whole answer, and keeps the model's reasoning out of it.
3. Stops each answer at 32,768 tokens. That is about 9 minutes at 26b's speed on the Studio. The longest correct 26b attempt took 352 seconds.
4. Keeps the Mac awake with `caffeinate`.
5. Sets the context size on every request. Ollama's default depends on how much memory the Mac has.
6. Limits `run_all_loop.sh` to 3 passes per model, so it reaches every model.
7. Leaves serial numbers, hardware UUIDs and computer names out of `system_specs.json`.

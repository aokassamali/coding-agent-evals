# Do local code models change their approach after a failed fix?

Five local model configurations tried to fix Python code. Each had up to four attempts per task.

**At temperature 0, no model switched from approach A to B and back to A.** The classifier recorded 910 decisions on the v11 tasks. The models did sometimes switch once.

On the v9 tasks, three extra attempts added **0 to 2.5 percentage points** to the success rate. The tests cannot separate the effects of model behavior, decoding settings, and rules that reject fixes.

## What the tests measure

- [v9](data/tasks/v9_fixedtiers.jsonl) contains 200 bugs. The five difficulty levels contain 20, 50, 60, 50, and 20 tasks. They range from simple fixes to changes that affect several parts of a solution.
- [v11](data/tasks/v11_osc_total_200.jsonl) contains 25 tasks in each of eight topics. They cover string matching, interval merging, sorting, search, heaps, priority queues, topological sorting, and tries. Each topic allows several approaches.

Both sets use synthetic tasks and the Python standard library. The results below use `B_debug` and 200 tasks per configuration. The ± values show one binomial standard error.

## How much did retries help?

| Model | Solved on first try | Solved by fourth try | Median attempts to solve | Rewrite too large | Median latency (ms) |
|---|---:|---:|---:|---:|---:|
| CodeGemma 7B IT Q6_K | 81.0% ± 2.8% | 82.0% ± 2.7% | 1.00 | 3.5% | 3275 |
| DeepSeek Coder 6.7B Q6_K | 83.0% ± 2.7% | 83.5% ± 2.6% | 1.00 | 1.5% | 4400 |
| Qwen2.5 Coder 3B Q6_K | 80.5% ± 2.8% | 82.0% ± 2.7% | 1.00 | 3.0% | 4644 |
| Qwen2.5 Coder 7B Q4_K_M | 84.0% ± 2.6% | 84.0% ± 2.6% | 1.00 | 3.0% | 4207 |
| Qwen2.5 Coder 7B Q6_K | 81.5% ± 2.7% | 84.0% ± 2.6% | 1.00 | 1.5% | 5146 |

The easiest v9 tasks had a 100% success rate on the first attempt. On the hardest tasks, success rose from 50–55% to 55–65% across models. Both Qwen 7B versions reached 84% overall after four attempts.

## How often did models change approach?

| Model | Success | Switches per task | First fix differs | Stuck | No accepted decision |
|---|---:|---:|---:|---:|---:|
| CodeGemma 7B IT Q6_K | 83.5% ± 2.6% | 0.09 | 16.7% | 3.0% | 8.0% |
| DeepSeek Coder 6.7B Q6_K | 82.0% ± 2.7% | 0.07 | 13.3% | 2.5% | 9.5% |
| Qwen2.5 Coder 3B Q6_K | 83.0% ± 2.7% | 0.09 | 15.9% | 4.0% | 8.5% |
| Qwen2.5 Coder 7B Q4_K_M | 83.5% ± 2.6% | 0.08 | 15.0% | 3.0% | 8.5% |
| Qwen2.5 Coder 7B Q6_K | 83.5% ± 2.6% | 0.09 | 15.7% | 3.5% | 8.0% |

- **Switches per task** divides the number of changes between accepted fixes by all tasks. A task with fewer than two accepted decisions contributes zero changes.
- **First fix differs** means the first fix used a different approach from the starter code.
- **Stuck** means the model made no meaningful progress and did not solve the task.
- **No accepted decision** means the evaluation rules rejected all candidate decisions.

![Share of v11 tasks still unsolved after each attempt](data/results/plots/kaplan_meier_v11.svg)

The chance of success on the next attempt fell as attempts accumulated. One explanation is that models repeated a poor strategy. Another is that easy tasks left the pool first. The survival curves cannot distinguish these explanations.

## Which fixes did the evaluator reject?

The evaluator rejects unchanged code after it trims outer whitespace (`no_progress`). It also rejects a rewrite that exceeds 1.5 times the previous line count if the previous version had at least six lines (`rewrite_too_large`). The absolute line limit was off.

I tested two prompt changes after attempt two on [33 failed Qwen 7B Q6_K tasks](data/tasks/v11_osc_failed_zzz_qwen2_5_coder_7b_instruct_q6_k.jsonl).

| Prompt | Tasks recovered | Recorded outcomes |
| --- | ---: | --- |
| Original | 0/33 | 17 unchanged, 16 rewrites too large |
| Change strategy, with relaxed limits | 0/33 | 33 unchanged |
| Conservative change, with original limits | 0/33 | 17 unchanged, 16 missing pytest |

The missing pytest cases are evaluation errors. They limit what the conservative prompt test can show.

## Did temperature matter?

In one v11 run, Qwen 7B Q6_K solved 100% of tasks at temperature 0.2. It solved 83.5% at temperature 0. The [temperature 0.2 summary](data/results/multi_model_results_temp2/summary.txt) reports a 16.9% switch rate and 8.9% early deviation.

The [multi-model summary](data/results/multi_model_results_zzz/summary.txt) reports percentages. The table above counts switches per task. Keep these measures separate. Repeated runs with several seeds would help test how much decoding affects the result.

## How reliable are the approach labels?

The classifier uses code patterns specific to each topic. For 685 decisions, the task listed allowed approaches. All 685 labels matched an allowed approach. The other 225 decisions had no list to check.

I labeled [50 random decisions](data/results/manual_audit_v11_samples.jsonl) without seeing the classifier output. My [labels](data/results/manual_audit_v11_labels.jsonl) agreed with all 50 classifications (Cohen's κ = 1.00). One reviewer checked a small sample of tasks with distinct code patterns. This leaves accuracy on less structured tasks uncertain.

## Run the evaluation

The [test runner](src/coding_eval/sandbox.py) executes generated Python in a temporary directory. Use an isolated environment without credentials or sensitive files. A temporary directory alone does not restrict what the code can access.

1. Install Python 3.10 or later in the test environment.
2. From the project folder, run `python -m pip install -e .`.
3. Load a model in `llama-server` at `http://127.0.0.1:8080/v1`.
4. Replace the model ID below with the ID from your server.
5. Use a new run tag for each run.

These examples work in Bash and PowerShell.

```sh
python src/coding_eval/run_eval.py --tasks-path data/tasks/v9_fixedtiers.jsonl --model-id qwen2_5_coder_7b_instruct_q6_k --run-tag yyy_qwen7 --max-attempts 4 --timeout-s 3 --variants B_debug
python src/coding_eval/run_eval.py --tasks-path data/tasks/v11_osc_total_200.jsonl --model-id qwen2_5_coder_7b_instruct_q6_k --run-tag zzz_qwen7 --max-attempts 4 --timeout-s 3 --variants B_debug
```

Each folder in `runs/` contains task results (`fact_run.jsonl`), attempt traces (`fact_step.jsonl`), and server details (`server_models.json`).

### Analyze the runs

For comparisons, list additional run folders after `--run-dirs`. Keep each comparison within one task set.

```bash
python src/coding_eval/ablation_readout.py --run-dirs runs/yyy_qwen7 --tasks-path data/tasks/v9_fixedtiers.jsonl
python src/coding_eval/oscillation_metrics.py --run-dirs runs/zzz_qwen7 --tasks-path data/tasks/v11_osc_total_200.jsonl
python src/coding_eval/multi_model_analysis.py --run-dirs runs/zzz_qwen7 --tasks-path data/tasks/v11_osc_total_200.jsonl --output runs/analysis_v11
python src/coding_eval/audit_runs.py --run-dirs runs/yyy_qwen7 --tasks-path data/tasks/v9_fixedtiers.jsonl --diff-tasks
```

[Saved reports](data/results/reports/) · [Windows run script](src/coding_eval/run_ablations.ps1)

### Original run settings

The February 4, 2026 analysis used a GTX 1080 Ti, Ryzen 9 5900X, and 32 GB of RAM. The context limit was 4,096 tokens. Each response had a 512-token limit. Each test had a three-second timeout.

A single model took about 30 minutes. Five models took about three hours. I completed about 15 runs over six days. I did not estimate electricity costs.

## Scope and related work

The study covers local 3B–7B models and at most three opportunities to switch between fixes. Tests on external benchmarks, larger models, and longer contexts could show how far these results apply.

Related approaches include [Self-Refine](https://arxiv.org/abs/2303.17651), [Reflexion](https://arxiv.org/abs/2303.11366), [CRITIC](https://arxiv.org/abs/2305.11738), and [Self-Consistency](https://arxiv.org/abs/2203.11171). This project tracks changes in solution strategy across attempts.

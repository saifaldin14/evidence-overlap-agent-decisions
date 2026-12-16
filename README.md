# QueryFork: The Cost of Rewarding Refusal in AI Agents

QueryFork compares the evidence an agent buys when it earns credit for completing a task with the evidence it buys when a justified refusal also earns credit. Given a task, prior, tool menu and budget, it computes optimal fixed and adaptive policies, tests when their objectives can conflict, and evaluates learned policies against those benchmarks. The code and recorded observations run independently of any application, manuscript, LaTeX installation or paid inference service.

An agent chooses which facts to inspect under a budget. A fixed decision rule completes a request only if the same action succeeds in every world still consistent with the observations. It refuses only when all actions fail in every remaining world. Otherwise it defers. The two rewards differ in the credit given to a justified refusal.

## Check the results offline

Use Python 3.13 (tested on 3.13.7). From the repository root:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r study/requirements.txt
.venv/bin/python study/report.py
.venv/bin/python -m unittest discover -s study -p 'test_adaptive.py'
```

After dependency installation, these commands need no network, benchmark download or model files. The report regenerates every published CSV in a temporary directory and checks the filenames and SHA-256 digests against [results](results/). To keep the regenerated CSVs, pass a new directory, e.g. `study/report.py rerun-tables`. To verify the tracked release files before running anything, use `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`.

## Re-execute the experiments

```sh
.venv/bin/python study/prepare.py
.venv/bin/python study/reproduce.py --quick
.venv/bin/python study/reproduce.py
```

Preparation uses `curl` to retrieve public fixtures and benchmark software, checking each against the [source manifest](study/sources.json). A directory of the same previously downloaded files may be passed as an argument. Read the source and license notices below before running the benchmark software. All state changes occur in disposable local calendars or carts.

Choose either reproduction command. Both run tests, regenerate the one-query simulations, run local tools, audit the saved policies and model transitions, replay commitments and compare all CSVs. The full run also regenerates the adaptive census and tabular learning logs. `--quick` audits those archived logs instead. Neither command retrains a language model or requires GPU hardware. The retail pilot is reanalyzed from a Boolean projection of recorded decisions; its original conversations and database are not part of the reproduction.

## Read the evidence

| Question | Code and input | Results |
| --- | --- | --- |
| When do optimal queries disagree? | [Finite solver](study/frontier.py), [families](study/raw/worlds.jsonl), [truth-table checks](study/check.py) | [Paired effects](results/paired.csv), [sensitivity](results/sensitivity.csv) |
| When can branching remove the loss? | [Adaptive solver](study/adaptive.py), [menu census](study/raw/adaptive/census.jsonl), [independent tree enumeration](study/test_adaptive.py) | [Census](results/census.csv), [priced reads](results/prices.csv) |
| Can all shared facts be read before committing? | [Two-set test and parity construction](study/prefix.py), [plan intersection check](study/audit_adaptive.py) | [Frozen and final classifications](results/prefix.csv) |
| What if every fact can be read individually? | [Fallback construction](study/multi_action.py) | [Exact losses](results/fallback.csv), [menu structure](results/strata.csv), [failures of pairwise testing](results/pairwise.csv) |
| How unusual was the original threshold draw? | [Locally fixed follow-up](study/redraw-design.json), [simulation](study/redraw.py), [replicate counts](study/raw/redraw.jsonl) | [Predictive and empirical distributions](results/redraw.csv) |
| Can a fixed option preference match the model? | [Policy controls](study/adaptive_report.py) | [First legal action](results/position.csv), [gap decomposition](results/decomposition.csv) |
| Do trained policies use the first answer? | [Interfaces](study/environments.py), [learning logs](study/raw/adaptive/), [policy checks](study/audit_adaptive.py) | [Random tasks](results/tabular.csv), [designed tasks](results/designed.csv), [language model](results/llm.csv), [diagnostics](results/llmdiag.csv) |
| How sensitive are outcomes to action selection? | [Recorded probabilities](study/raw/adaptive/), [path evaluation](study/agent_tasks.py) | [Per-seed policy comparisons](results/policygap.csv), [means by interface and order](results/llm.csv) |
| What happened on benchmark-derived requests? | [Calendar and cart rules](study/transfer.py), [recorded outcomes](study/raw/transfer.jsonl) | [All budgets](results/external.csv), [local inference](results/live.csv), [paired outcomes](results/transitions.csv) |

The raw data use bit masks; bit `i` represents fact `i`. `P`, `R` and `D` mean completion, conclusive refusal and deferral. In the pilot only, `E` denotes an unresolved decision. `complete` optimizes completion; `resolve` optimizes completion plus weighted refusal. Gaps are completion minus resolution in percentage points unless a table specifies otherwise. CSV headers and a few formatted probabilities retain math notation. [Metrics](results/metrics.csv) contains the individual estimates, and `fig_*.csv` contains the plotting data.

For exactly two maximal observable sets, alignment for all tasks and full-support priors holds precisely when the agent can read their intersection first and still reach either set. We applied this criterion post hoc to 556 menus. It resolved the four initially open priced cases, bringing the priced totals to 2,319 aligned and 392 permitting conflict. This is not a characterization for more than two sets at arbitrary prices.

In `prefix.csv`, Index is the zero-based census record, A and B are fact masks, and Prefix lists zero-based query indices (`empty` for disjoint sets, `none` if infeasible). The three gaps are probabilities for a constructed majority of block parities at the indicated refusal weights, with `NA` for disjoint sets. This joint prior allows dependence within blocks. A separate independent-bit construction on the priced counterexample gives a 38.4-point gap; the original search recorded 3.5 points on a different task and prior. `census.csv` partitions aligned cases into Separate, Addable and additional Prefix cases; `fig_priced.csv` combines the latter two as Shared. The `CensusPricedOpen` metric refers to the frozen tests, `CensusPricedFinalOpen` to the post hoc classification.

On 1,024 overlapping threshold tasks the resolution policy completed 348 versus 390 but settled 689 versus 675. The [post hoc coverage difference](results/coverage.csv) was inconclusive (1.37 points, 97.5% interval -1.37 to 4.20, p = 0.298). The prior-averaged gain was 4.63 points. `coverage.csv` uses resolution minus completion for both secondary endpoints, with discordant counts, percentage-point effects, paired intervals and unadjusted two-sided conditional p-values. The primary completion contrast retains the opposite sign. In `metrics.csv` the `ThresholdPairXY` and `PortfolioPairXY` labels give the completion policy's decision X and the resolution policy's decision Y on the same world.

The portfolio completion interval includes zero. The two greedy objectives chose identical query sequences on all 895 adapted external tasks, with only three distinct first-choice settings. These are controlled adaptations, not native benchmark scores.

On the priced hub the best fixed plan lost 32 percentage points under the resolution reward. The optimal adaptive policy lost none. In fixed-order training the fine-tuned model still selected a fixed pair and lost 32 points. A post hoc comparison counted matches to the best answer-blind reward before and after training: 18/30 versus 26/30. `BlindBoth`, `BlindGained`, `BlindLost` and `BlindNeither` count the four transitions. All three regressions occurred on the overlapping one-call interface, where resolution training lowered its own greedy reward from 58% to 42%. A single baseline is reused across seeds and each run trains on all five conditions.

The planned language-model endpoint is greedy selection. `llm.csv` retains the base and each seed's greedy completion percentage. Its last two columns compare mean completion gaps under greedy selection and, post hoc, sampling. In `policygap.csv`, the gaps are paired percentage-point differences and the four P and R columns give expected percentages under sampling for each training reward. We normalize the recorded temperature-four probabilities at each state and integrate over paths and worlds. The exploratory random-order runs already average actions across label permutations at evaluation. Their overlap gap is 21.33 points greedy and 0.0812 points under sampling. The two rules answer different deployment questions; that contrast does not isolate a training effect.

The [primary](study/design.json), [transfer](study/transfer-design.json) and [adaptive](study/adaptive-design.json) designs are local records, not public preregistrations. The [randomized-order follow-up](study/adaptive-exploratory.json), designed-task tabular run and fixed-sequence analysis are exploratory. Repeated seeds and menu conditions are not additional independent tasks.

## Interpreting the follow-up

With unit costs, alignment for every task and full-support prior is equivalent to disjoint maximal observable sets. For two or more calls this means a plan covers every accessible fact. Up to three actions suffice for a counterexample without any inaccessible fact. The frozen single-action classifier is preserved. In `fallback.csv` the comparison spans the 538 original constructive witnesses, with identical verdicts in 9,446 cells and the same positive losses at all three weights. These are exact probabilities. This extension does not establish the unrestricted single-action converse.

Of 2,711 priced menus, 138 offer no affordable query and 1,985 have one maximal observable set. Conflicts are possible in 392 of 428 overlapping menus. In `strata.csv`, `disjoint` counts multiple disjoint maxima; `two` and `many` count overlapping families of size two and at least three. The [figure denominators](results/fig_choice.csv) are all priced menus, multiple maxima, overlapping maxima, then the two sizes of overlapping family. These groups are nested. `pairwise.csv` lists the 16 unit and 19 priced conflicts in which testing each pair separately would miss the conflict. All menu indices are zero-based.

The exploratory redraws retain the original task parameters, panel choices and paired tests. Each record gives completion and refusal counts in completion-policy then resolution-policy order. Central 95% predictive ranges describe new worlds for the same 1,024 tasks. `Tail` is an inclusive probability; `Hits` counts corresponding redraws. Only 87 of 20,000 redraws gained 14 or fewer resolutions; 534 lost 42 or more completions. The offline report reads the archived counts. Both reproduction modes also regenerate the PCG64 stream in the specified 100-replicate batches and check its hash.

With fixed option order, the first legal action matched 39/39 non-forced completion-trained choices, including off-path states, and 15/15 outcome pairs. In `position.csv`, P and R are exact probabilities under the baseline. `decomposition.csv` gives the optimal-policy gap plus the completion learner's deviation and the negative of the resolution learner's deviation in completion points. The terms can cancel; the resolution term is not a reward regret.

## Optional new model runs

For the recorded 600-episode inference design, install Ollama (recorded version 0.40.16), run preparation above and use a new destination:

```sh
.venv/bin/python study/engine.py --download
.venv/bin/python study/local_models.py rerun-live
```

The first command explicitly requests downloads of Qwen3 1.7B and Granite 3.3 2B. The runner checks the pinned manifests and weight hashes, uses a private loopback endpoint and sends only abstract options and observed checks. Model tags may change; do not substitute different weights for the recorded versions.

For policy-gradient fine-tuning, use a **separate** Apple Silicon MLX environment. Place the files from the [pinned Qwen3-0.6B release](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) in `.local-models/hf/Qwen3-0.6B`. The original weight file SHA-256 is `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.

```sh
python3.13 -m venv .mlx
.mlx/bin/python -m pip install -r study/requirements-train.txt
.mlx/bin/python -m mlx_lm convert --hf-path .local-models/hf/Qwen3-0.6B --mlx-path .local-models/mlx/Qwen3-0.6B-4bit -q --q-bits 4 --q-group-size 64
.mlx/bin/python study/llm_train.py completion 1 rerun-training
```

Use `completion` or `resolution` with seeds 1, 2 and 3; `base` uses seed 1. Append `shuffle` for the separate randomized-order runs. The trainer verifies the converted weights. Hardware and backend changes can affect learning, decoding and timings. Checkpoints, upstream source archives and model weights are excluded. Raw records are preserved; do not run generators directly into `study/raw/`.

## Data and dependency notices

- [Natural Plan](https://github.com/google-deepmind/natural-plan/tree/ca76db336072ff8931db43bc1ca8d381038cf073), copyright 2024 DeepMind Technologies Limited. Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), software under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The study converts calendar intervals to candidate starts and eligibility bits and omits time preferences.
- [DeepPlanning data](https://huggingface.co/datasets/Qwen/DeepPlanning/tree/213876cce679f993a476d01042e13d111c0e3648) and [Qwen-Agent tools](https://github.com/QwenLM/Qwen-Agent/tree/31a4d36d123688581a9e9744427272b33ce940e0/benchmark/deepplanning) under Apache 2.0. New paired requests and cart measurements replace the original shopping goals. No user dialogue or personal profile is distributed.
- [Sierra Research's τ²-Bench](https://github.com/sierra-research/tau2-bench/tree/v0.1.0) under MIT supplied the exploratory retail and airline workload. The pilot projection contains masked decision measurements only.
- [Qwen3 1.7B](https://ollama.com/library/qwen3:1.7b), [Granite 3.3 2B](https://ollama.com/library/granite3.3:2b) and Qwen3-0.6B have Apache 2.0 license metadata. The upstream licenses apply to their respective materials. No endorsement is implied.

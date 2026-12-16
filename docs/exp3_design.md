# Controlled generator exposure in Countdown

## EXP3-4 reciprocal pilot

Only **positive3bA** is enabled for a future launch by the lead after independent
review and spending approval. The 1.5B positive run and 3B positive3b (H) are
closed. Diluted stage two remains blocked with its $8 manifest unchanged.

H completed 125 updates in 4,605 seconds of training-loop time, with 64 effective
updates and 67/250 mixed groups. On 400 primary items H gained 4.75 percentage
points (paired 90% interval 1.0 to 8.5). The verdict was **hold**. H gained 13
points on three-number TinyZero and 2 on three-number Reasoning Gym. That
observation motivated A after seeing H. This comparison is exploratory.

Keep the thresholds fixed. The shared parent C already had 4/100 and 19/100
truncated on TinyZero, or 11.5% pooled across sizes. This exceeds the 10% gate.
**A cannot pass the numeric gate** even with a large gain. Its purpose is to
measure the reciprocal contrast. A budget stop short of 125 also changes dose.
Report both completed counts and interpret unequal doses with caution.

### Arm A inputs

Start a fresh adapter from the same pinned 3B parent. Substitute the Reasoning
Gym training pool for TinyZero. Keep the same seed namespace, t1 recipe, model,
optimizer, projections, stops and evaluation settings as H. Target 125 updates,
one puzzle of each size per update and four completions per puzzle at 512 tokens.
Use the same 400 locked IDs and both 1,024-token evaluation formats.

Skip C inference. Before model loading, verify the exact bytes of the read-only
`/positive3b/parent.csv` against the SHA256 in `exp3/positive3bA.json` and verify
one C row per ID and prompt. The 800 rows matched C in H's scores.csv offline.
Snapshot them in `/positive3bA/parent.csv`. Recheck the snapshot before evaluation.
A mismatch stops the run. Never write to the H folder or reset its clock.

Generate `exp3/away.jsonl` offline with `train_grpo.prepare(away=True)` in the WSL
environment using the same adapter pipeline as H. Keep the first 600 admissible
Reasoning Gym puzzles per size. The 1,200 distinct canonical hashes exclude
all 800 development items, 1,200 H candidates, existing evaluation files and
449,570 unique public training puzzles. The manifest pins both banks.

### Exploratory comparison

Run `python compare_exp3.py <H-directory> <A-directory>` on local copies of the
two stage directories. It reads report.json and, where present, scores.csv.
For each generator and size, report each arm's primary accuracy minus C in
percentage points. Within size, R_cell for each arm is its TinyZero gain minus
its Reasoning Gym gain. Keep TinyZero as home for both arms. Report both gaps,
H gap minus A gap, half this interaction and equally weighted means over sizes.
A negative A gap indicates relatively more gain on Reasoning Gym.

Use 20,000 paired bootstrap draws within each generator and size, carrying the
same sampled IDs across all available checkpoints. The 90% percentile intervals
describe item variation conditional on one seed per arm. The two generators
have distinct item sets. Report-only inputs supply estimates and null intervals
for contrasts lacking paired scores. Reject inconsistent IDs, parent outcomes
or cell rates. Keep canonical results separate. No confirmatory test or stage
advancement follows from this pilot.

## EXP3-2 design for the completed H run

Use [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
at aa8e72537993ba99e69dfaafa59ed015b17504d1 for both weights and tokenizer.
This is the parent family and size used for the public Countdown RL comparison.
The public 2024 release precedes the documented 2025 generator releases. Prior exposure
to similar tasks is unknown. Within-parent randomization addresses incremental exposure.
Confirm weight history and license suitability before use.

### Previous gate and timing evidence

The archived positive run on December 16 stopped at the parent gate. The local copy of
parent.csv gives 1/100 and 0/100 for TinyZero sizes 3 and 4 and 4/100 and 0/100 for
Reasoning Gym. All 400 parsed successfully. The model solved 5/400 and generated
7,661 tokens (19.15 per answer). No optimizer step ran. This is a baseline feasibility
failure under the canonical prompt. It gives no evidence about learning.

The local exp3_stage1.log file spans 14:39:49 to 14:42:14 UTC by filesystem timestamps,
about **145 seconds** end to end. The first vLLM log is at 14:40:46, 57 seconds after
file creation. The earlier estimate of a three-hour delay used an incorrect launch time.
Image builds reported 10.10, 9.42, 23.05 and 1.91 seconds. Package preparation and
installation for 61 packages reported 9.33 and 1.18 seconds. Output is interleaved.
These durations cannot be added to infer serial wall time. The exact build interval
and billed GPU duration are unknown. The stage clock starts in the local entrypoint
after image setup, before preflight and the parent call.

The parent process spanned about 79 seconds through the 14:42:05 shutdown message.
Weights downloaded in 15.39 seconds. Engine initialization took 37.80 seconds including
13.68 seconds of compilation. Generation alone took 5.9 seconds. No training rate was
measured. The much longer answers possible with 3B make 5.9 seconds a poor forecast.

### Prompt choice and estimand

Use **option B**, the public training recipe in [training_prompt.md](training_prompt.md).
Apply prompts.training_prompt, including its system message and assistant think prefill,
to all Countdown training draws and primary evaluations. Preserve the same format across
C, F, H and A for the planned reciprocal comparison. F uses the same frame and answer
convention with unrelated content. The prefill is context, excluded from generated-token
counts, reward text and loop detection. Keep the strict all-operands verifier even though
the recipe wording says each number can only be used once. Audit this ambiguity and
check for credit from draft answers before reasoning closes. As in the main harness,
reward and evaluation read the text after the last `</think>`. If reasoning never
closes, they read the whole completion. A valid `<answer>...</answer>` inside
unfinished reasoning therefore counts under the same rules in every arm.

In the separate 1,024-token canonical pilot the 3B parent averaged 15% on H and 19% on A
within B (accuracy_by_cell.csv). Its in-range truncation was 24% and 29% respectively
(parse_status.csv), above the 10% per-side limit. The separate 4,096-token training-format
diagnostic on the public RL model gave 4% and 1% in-range truncation and 52% and 73%
accuracy (diag_training). This motivates a format that explicitly prompts reasoning.
Different weights and budgets prevent attributing those reductions to the format alone.
The original H run therefore measured a fresh parent baseline under this format.

The causal target remains a comparison across arms within a fixed prompt. The prompt
can interact with training, so interpret the result as conditional on that prompt.
Evaluate the canonical wrapper second on every identical item and checkpoint, at the
same evaluation cap. Report this sensitivity separately without pooling, picking a
better format after seeing outcomes or letting canonical results override the gate.
Changes from the 1.5B attempt combine a new parent and format.

### H pilot sequence

1. Evaluate C on the 400 frozen items with both prompts. Apply the 5% gate only to
   the primary prompt, averaging over generators per size. Stop before training if
   both size accuracies are below 5%. Reuse no responses from positive.
2. Train one undiluted H adapter, at most 125 updates, two prompts per update (one
   each per size), four completions each. This uses up to 250 fresh puzzles and 1,000
   completions. No background instruction data enter this stage.
3. Evaluate H with both prompts on the same IDs. Never reuse pilot answers, training
   puzzles or checkpoints for confirmation.

## Frozen inputs and training

exp3/pilot.jsonl contains only numbers, target, source, split and seed. It was generated
offline with train_grpo.prepare using make_items.make_one and the local training parquet.
Each generator contributes 200 development items per size. For stage one, sort the
locked IDs lexicographically within each generator x size cell and take the first 100.
This rule is fixed before parent inference. Use the same IDs after training and on resume.
The inactive diluted manifest retains all 200 per cell. The 1,200 H training candidates
are balanced across sizes. SHA256 uses LF line endings. Reject canonical collisions across
training, development, existing Countdown files and public training rows using sorted numbers
with multiplicity and target. Reserve these hashes in future splits as well.

## Reserved seed ranges

The pilot deliberately leaves config.SEED_RANGES["train"] (1,000,000 to 2,000,000
exclusive at the top) available for the shared training generator and future controlled
draws. Dedicated pilot blocks prevent reusing its seed streams during confirmation.
Canonical hashes must still be excluded because different seeds can yield the same puzzle.

| Seed start, inclusive | Use |
|---|---|
| 4,000,000 and 5,000,000 | H development sizes 3 and 4 |
| 6,000,000 and 7,000,000 | A development sizes 3 and 4 |
| 8,000,000 and 9,000,000 | H training sizes 3 and 4 |
| 10,000,000 and 11,000,000 | A training sizes 3 and 4, last accepted seeds 10,000,987 and 11,000,601 |
| 13,000,001 through 13,000,005 | training and order, background shuffle, bootstrap, evaluation base, reward audit |

Each generation block spans one million seeds. Existing project ranges end at 3,000,000
exclusive. Per-item evaluation seeds use run_vllm.request_seed. Assign separate future blocks
for confirmation, clean matching, audit and gold before drawing any new pools.

## Training settings

Stage one uses AdamW at 1.5e-5, three times the initial proposal. This midpoint of the
review range gives sparse rewards more influence per update while retaining headroom
below 2e-5 for noisy two-prompt batches. LoRA covers q, k, v, o, gate, up and down
projections. A 512-token cap allows longer reasoning before scoring. The smaller batch
keeps both sizes represented on every update while bounding total decoding. This is a
positive control for these settings only. A failure cannot exclude learning at another
dose, seed or configuration.

The archived stage-two plan used four prompts per full update, 256 tokens, AdamW at 5e-6 and q/v
adapters. The stages differ in several settings, so comparing them cannot isolate the
effect of dilution. Use identical settings across confirmatory treatment arms.

Use the t1 reasoning wrapper with the pinned parent template for the primary task. Training uses a single
on-policy GRPO iteration per batch, temperature .8, no top-k or nucleus filtering,
rank-eight LoRA, alpha 16, no dropout and
gradient norm cap 1. Reward is the strict parser plus verify.check_countdown with all numbers.
A complete tagged answer can score at the length cap under the existing scorer. Boxed-only
credit is excluded. Subtract the group mean and divide by sample SD plus 1e-4. The
importance ratio uses detached current log probabilities for the old policy since there is
one update per draw. Clip limits are inactive at ratio one. Use .04 sampled KL penalty
against the adapter-disabled parent. Average over live tokens, then completions and prompts.
Training uses [TRL's log probability helper](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/utils.py)
in a custom loop with PEFT, allowing exact control of mixed updates.

The deferred stage-two proposal uses [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
(CC BY-SA 3.0, pinned in the manifest), pending data review. Exclude digits and puzzle terms,
require at least 16 answer tokens and at most 512 combined tokens. Shuffle and cycle eligible
examples, packing chat examples with prompt labels masked. Tail answers may be sliced at an
update boundary. Take one general step per up to 4,096 supervised tokens, sharing optimizer
state. Audit examples, repeat exposure and license suitability before enabling stage two.
This filter excludes literal numeric puzzles but cannot exclude all semantic overlap.

## Go or hold

Generate one answer per prompt, checkpoint and puzzle at temperature .6, top-p .95 and
1,024 new tokens. Score via run_vllm and score.score_rows in an isolated namespace.
Compute each trained arm minus frozen accuracy separately per prompt, averaging the four equal cells. Resample the
shared IDs within each cell 20,000 times, retaining both checkpoints per ID.

**Precision tradeoff.** Halving the item count increases standard errors by about 41%.
For illustration assume independent pairs, 30% discordant, a true 8-point gain and
comparable cells. The paired SE is sqrt((.30 - .08^2)/N), or 2.71 points at N=400 versus
1.92 at N=800. Using a normal approximation to the joint accuracy rule (estimated gain
above max(.05, 1.645 SE)), passage falls from 94% to 87%. This excludes other gates and
training variability. Keep the original thresholds and treat the pilot as feasibility only.

- Record completed_updates in report.json. Stage one below 100 updates cannot enable stage two.
  Label a short budget stop **inconclusive (budget)** and a stop without any mixed
  reward groups **hold (no mixed rewards)**. If zero updates ran, record that the
  policy is unchanged and skip both model export and the trained-model evaluation.
  This minimum does not apply to the diluted token-based stage.

- Require ≥5 percentage points gain and a positive lower endpoint of the paired 90% interval.
  Require positive lenient gain and inspect valid solutions to exclude a format-only gain.
- Require ≥10% mixed-reward groups and ≥10 nonzero-gradient updates with mixed rewards.
  Pause if the frozen parent is below 5% at both sizes. In stage one, stop updates and
  evaluate the current policy if no group is mixed by one quarter of the dose. Reject nonfinite gradients and any incomplete evaluation.
- Require 100/100 seeded rewards consistent with the scorer. The automated replay shares
  parsing and checking code. Inspect all 100 entries in report.json under manual_audit,
  also saved as manual_audit.json after replay. Each includes the operands, target, full
  completion, parsed expression, status, finish reason, reward, training step and sample.
  Independently check operand use and arithmetic. Hold on any disagreement or exploit.
  If fewer than 100 rollouts exist, list every available row and withhold passage.
  A provisional report with evaluation_complete false records incomplete attempts.
  Only a complete paired evaluation may have numeric_pass true.
- For each checkpoint, require ≤10% truncated on either side, ≤3 points absolute difference
  and ≤5% loops per side. Flag a loop if the final 32 re-tokenized tokens repeat three times.
  Do not change generation stops to improve this statistic.
- Numeric passage is necessary only. Confirm matching, throughput and projected full cost
  before authorizing confirmation. Report a failed gate as a feasibility failure.

## Confirmation

H = harness/gen_countdown.py TinyZero-style solvable draws, A = Reasoning Gym expression-derived draws. H is a reconstruction. Freeze adapter commits, verifier, numeric ranges, input ordering policy and identical primary reasoning wrapper. Train only sizes 3 and 4 (B), equally. For H training, new H/B is in distribution, A/B shifts generator, H/5–6 shifts range, A/5–6 shifts both. Reverse generator labels for A training. All test items are fresh. Format and clean arms have no assigned home.

| Arm | Purpose | Priority |
|---|---|---|
| Frozen parent C | no updates, same evaluation IDs | required once |
| F | Same general stream and GRPO schedule, unrelated symbol-copy/reordering task with same answer tags and length distribution, no arithmetic search. Tune difficulty on development to approximate reward density. | core |
| H | GRPO on H/B with verified exact correctness | core |
| A | GRPO on A/B with identical rewards and schedule | core reciprocal control |

C,F,H suffice for the effect of assigning H training versus format. Add A to distinguish source-specific gains from generic reasoning improvements interacting with difficulty. Use C plus F,H,A. No SFT, relocation, broad-screening or second-parent claim without its own run.

Use six independent blocks with distinct training draws, initialization/rollout streams and general-data order by block. Within each block start from the same frozen weights and adapter initialization, use the same general batches, randomly assign F,H,A to three exchangeable run slots with independent RNGs, randomize execution order. Freeze final checkpoint by dose, never select by final accuracy. Three seeds from idea.txt are fine for exploration but paired two-sided label swaps have minimum p=2/8=.25. Six give 2/64=.03125 conditioning on F assignment.

## Matching before confirmatory training

Use independent development draws to build strata within each size from target band, operand magnitudes, repeats, solution multiplicity and minimal operation structure, measured identically by an exact solver. No reference-expression metadata available to just one side. Fit a simple clean success table per stratum using frozen parents and screened independent clean comparators only. Pool sparse bins by a fixed hierarchy. On new draws pair H and A without replacement within size and overlapping strata, caliper 3 pp predicted accuracy. Require balance of structural features (absolute standardized differences ≤.10), ≥70% retention per side and clean mean gap ≤3 pp per size on an independent audit, with intervals. If noisy, expand audit or restrict claims, never tune on treated responses. Freeze matching rules and item hashes before training. Keep natural unmatched distribution as secondary since matching may remove genuine distribution differences. Match H/A training difficulty too, with separate draws. No difficulty claim if both models are at floor or no overlap. Switch to held-out clean calibration only after Gate B, before freezing a new experiment.

## Endpoint, inference and null

Let D(T) be mean over sizes 3,4 of matched primary-prompt accuracy on H minus A for arm T. Primary R = [D(H) − D(A)]/2 averaged across blocks. This is mean own-source preference in pp. Also report the unhalved interaction, both individual gaps, D(H)−D(F), D(F)−D(A), D(H)−D(C), levels and average task gains. A positive R can be driven by A alone or away deterioration. Require positive H-vs-F and H home increase to claim an H-specific gain. Do not infer both directions from R alone. Report beyond-B and canonical as secondary and apply Holm within confirmatory secondary families. No adaptive screening claim.

Test sharp H/A assignment null with all 64 within-block swaps (two-sided), conditional on fixed test bank. Report each block. For uncertainty over seeds and fresh puzzles independently resample blocks and matched pairs within size, retaining all arms, draws and prompts together, 20,000 replicates. Check against a small-sample t interval with crossed variance components and leave-one-block-out results. Six blocks give fragile tails. Simulate actual test operating characteristics before funding, including heterogeneous seeds, unequal rates at/outside margins, loops and matching. If coverage fails, add blocks or label exploratory. Never count puzzles as independent training runs.

Planning calculation, not measured power. At 1,500 matched pairs/size, two sizes and six blocks, assume SD of seed component .015 and SD of pair-averaged component .35, independent additive effects, negligible interaction. SE ≈ sqrt(.015²/6 + .35²/3000) = .00885. Normal 80% detectable R ≈ 2.80 SE = 2.48 pp. At R=0 approximate probability of a 90% interval inside ±3 pp is 2Φ(.03/SE−1.645)−1 ≈ 92%. Using t5 critical values 2.571 and 2.015 as sensitivity gives ~3.02 pp detectable and ~83% containment with fixed SE. At seed SD .03 SE=.0138, normal containment ~40% and t sensitivity ~13%. Include residual interaction variance divided by blocks × pairs in final sizing. With six swaps-based blocks a two-sided 5% rejection essentially requires unanimity. These normal estimates do not guarantee randomization power. A single pilot seed cannot estimate seed SD. Obtain blinded nuisance estimates or preplan the sensitivity range and revise before unblinding. EVAL-7's 1,000/cell for ~5 pp is a fixed-public-model benchmark only.

Report separate 95% exclusion and 90% strict containment flags. Equivalence requires a predeclared ±3 pp on R (±6 on raw interaction), demonstrated learning vs F, nonfloor common support, acceptable simulated coverage and sensitivity to missing outcomes. A narrow null rules out a meaningful **average** preference only for this parent, dose, training procedure and tested range. Opposing effects can cancel. If there is no learning, inadequate power, degenerate cells or truncation instability, report inconclusive. Do not call fresh evaluation universally valid.

Use the mixed dose in all updated arms. For each of 19 policies evaluate 1,500 matched pairs
per B size and 500 pairs per beyond-B size. Use a prespecified canonical sensitivity subset of
100 per B cell. Gold is separate. For sensitivity bound each cell between observed strict
accuracy with truncated rows assigned zero and that value plus truncation rate. Apply
lower endpoints to positive contrast terms and upper endpoints to negative terms for the
lower bound and reverse for the upper bound. Report completed-only selection sensitivity.
If interpretation flips, limit conclusions to fixed-budget performance.

## Budget and operations

### A cap of $6

Use stage `positive3bA`, acknowledgment `positive3bA-6USD`, clock `positive3bA-clock`
and directory `/positive3bA`. Only train and A evaluation run. At the assumed
$2.60 per L40S hour the stage clock is floor(6 x 3,600 / 2.60) - 180 = 8,127
seconds. Including both 30-second timeout cushions gives 8,187 seconds, at most
$5.92 rounded up at that rate. Image builds and external overhead are outside
this estimate. Verify pricing and spend controls before launch.

Using H's measured training time as an estimate for A gives 300 seconds loading
plus 1.10 x (4,605 training + 300 audit/export + 600 evaluation) = 6,355.5 seconds,
about $4.59. Generation lengths and throughput may differ. Retain H's next-update
rule and 660-second final reserve, leaving at most 7,467 seconds for training
including loading and export.

### Historical H budget

**Stage cap $10.** At the planning rate of $2.60 per L40S hour, the shared clock
is floor(10 x 3,600 / 2.60) - 180 = 13,666 seconds. The upper clock envelope
including three 30-second timeout cushions is 13,756 seconds ($9.94 at that rate).
Image builds are outside the clock. Confirm live pricing and external spend controls
before any paid action. These bounds are conditional on rate and overhead assumptions.

For planning, halve the earlier assumed 100 effective tokens/s to 50 at 3B. At full
length, 125 x 2 x 4 x 512 = 512,000 tokens, or 10,240 seconds including updates.
Allow 600 seconds for both parent formats, 300 for loading, 300 for audit/export and
600 for both H formats. The padded forecast is 600 + 300 + 1.10 x (10,240 + 300 + 600)
= 13,154 seconds ($9.50), leaving 512 seconds. The old 150 updates would require
15,406.8 seconds with these assumptions. Actual throughput is unmeasured.

Before every update retain 660 seconds (600 plus 10%) for final evaluation. Within
the training deadline require 1.10 x (next update + 300 seconds for audit/export).
Use 81.92 seconds before the first step and the measured running mean thereafter.
Log the full forecast for information only. Stop when the next step cannot fit.
A stall can still exhaust the allowance. A fallback report cannot establish passage.

### Reporting and recovery for A

The top-level report uses training, with canonical sensitivity under secondary.
A saves the paired primary scores and audited report
before generating canonical responses on the same engine. `evaluation_complete`
refers to the primary comparison. A timeout during the side check keeps that verdict.
Use `secondary` only when `secondary_status` is `complete`. A pending or interrupted
check gives no sensitivity result. Unexpected worker errors still surface for review.

In `report.json`, `phase_seconds` records elapsed worker subprocess time for train
(including loading and export) and A (trained evaluation).
These totals accumulate across attempts that return to the worker, including
timeouts. They exclude queueing and image builds. Within A, `A_primary` includes
engine setup and primary scoring, and `A_secondary` measures the completed side
check. Do not add these to A. `mean_update` divides measured training-loop time
by completed updates, including intervening checkpoint overhead. Missing timings
mean no measurement was available. These durations do not measure billed time.

No automatic progression. Training and evaluation use separate images. Only an allowlist
of clean Git-tracked inputs ships. Neither model weights nor general data are in the repo.
requirements-train.txt locks the resolved Linux x86_64 Python 3.11 packages. Reproduce
with the uv command and eight direct pins in its header. Resolution alone does not test
installation, CUDA compatibility or model execution.

Inspect the dygenerate-exp3-pilot Volume under the stage name. run.json pins code, plan and
absolute deadline. parent.csv, step logs, audit/A/sample.jsonl, adapter, exported policy,
responses, scores.csv and report.json remain isolated from Exp 1. Keep this Volume private.
Checkpoints include RNG, optimizer, adapter and stream cursors after every five positive
updates and every mixed update. Resume with the original commit and resume flag only while
the original clock is live. The clock includes time spent interrupted. No automatic retries.
Check termination before clearing a stale active lock. Never reset the clock or discard a
poor run. If restart integrity is uncertain, quarantine artifacts and ask the lead.
Use [Volume commits and reloads](https://modal.com/docs/guide/volumes) between workers and a
[conditional dictionary insert](https://modal.com/docs/sdk/py/latest/Dict) to protect the clock.
Review any interrupted write before continuing. Offline tests use stubs and do not validate
GPU speed, optimizer numerics, container builds or cloud persistence.

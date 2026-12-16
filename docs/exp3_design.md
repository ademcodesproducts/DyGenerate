# Controlled generator exposure in Countdown

Protocol for independent review. Only the two H feasibility stages have executable manifests.
Neither stage authorizes spending. Confirmation requires a separate decision and preregistration.
Futoshiki waits for reproduction of the SynLogic evaluation and evidence that the smaller
models can solve enough items. SFT exposure, disjoint-range training and broad exposure are deferred.

## Pilot sequence

1. **Positive control, $6 maximum.** Evaluate the frozen 1.5B parent, then train one undiluted
   TinyZero-style adapter for up to 150 updates. Each update uses two prompts, one each for sizes
   three and four, with four completions each. The maximum is 300 fresh puzzles and 1,200 rollouts.
   Evaluate the exported policy on exactly the parent's 400 fixed development items.
2. **Diluted feasibility, $8 maximum.** Only after stage one passes and its audit is reviewed,
   initialize a fresh copy of the same parent and seed. Use the same training order and
   full 800-item development bank. Interleave task updates with general instruction updates in proportion to
   cumulative task completion tokens. Target 65,536 task tokens and 6,488,064 general answer
   tokens. Finish on a whole rollout group, report actual counts including EOS and exclude
   padding and prompts. The sample count and effective updates depend on response length.
   This targets approximately 1% by tokens. The fraction of gradient signal can differ.
3. Do not pool pilot answers, puzzles or checkpoints with confirmatory data. Neither
   improvement on H alone nor a large pilot generator gap triggers confirmation.

Both stages use [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
at the immutable revision in exp3/positive.json and exp3/diluted.json. The 0.5B Instruct
sibling is reserved for a separately justified replication. September 2024 releases precede
the public January 2025 Countdown training dataset and documented 2025 Reasoning Gym releases.
This supports a provisional low-risk classification. Prior exposure to related tasks remains
unknown. Verify weight history and training disclosures before confirmation. Random assignment
from one fixed parent identifies the incremental effect.

## Frozen inputs and training

exp3/pilot.jsonl contains only numbers, target, source, split and seed. It was generated
offline with train_grpo.prepare using make_items.make_one and the local training parquet.
Each generator contributes 200 development items per size. For stage one, sort the
locked IDs lexicographically within each generator x size cell and take the first 100.
This rule is fixed before parent inference. Use the same IDs after training and on resume.
Stage two retains all 200 per cell. The 1,200 H training candidates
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

Stage two retains four prompts per full update, 256 tokens, AdamW at 5e-6 and q/v
adapters. The stages differ in several settings, so comparing them cannot isolate the
effect of dilution. Use identical settings across confirmatory treatment arms.

Use the canonical w1 wrapper and parent chat template throughout. Training uses a single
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

Stage two uses [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
(CC BY-SA 3.0, pinned in the manifest), pending data review. Exclude digits and puzzle terms,
require at least 16 answer tokens and at most 512 combined tokens. Shuffle and cycle eligible
examples, packing chat examples with prompt labels masked. Tail answers may be sliced at an
update boundary. Take one general step per up to 4,096 supervised tokens, sharing optimizer
state. Audit examples, repeat exposure and license suitability before enabling stage two.
This filter excludes literal numeric puzzles but cannot exclude all semantic overlap.

## Go or hold

Generate one canonical answer per checkpoint and puzzle at temperature .6, top-p .95 and
1,024 new tokens. Score via run_vllm and score.score_rows in an isolated namespace.
Compute H-trained minus frozen accuracy averaged over the four equal cells. Resample the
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

H = harness/gen_countdown.py TinyZero-style solvable draws, A = Reasoning Gym expression-derived draws. H is a reconstruction. Freeze adapter commits, verifier, numeric ranges, input ordering policy and identical canonical wrapper. Train only sizes 3 and 4 (B), equally. For H training, new H/B is in distribution, A/B shifts generator, H/5–6 shifts range, A/5–6 shifts both. Reverse generator labels for A training. All test items are fresh. Format and clean arms have no assigned home.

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

Let D(T) be mean over sizes 3,4 of matched canonical accuracy on H minus A for arm T. Primary R = [D(H) − D(A)]/2 averaged across blocks. This is mean own-source preference in pp. Also report the unhalved interaction, both individual gaps, D(H)−D(F), D(F)−D(A), D(H)−D(C), levels and average task gains. A positive R can be driven by A alone or away deterioration. Require positive H-vs-F and H home increase to claim an H-specific gain. Do not infer both directions from R alone. Report beyond-B and native as secondary and apply Holm within confirmatory secondary families. No adaptive screening claim.

Test sharp H/A assignment null with all 64 within-block swaps (two-sided), conditional on fixed test bank. Report each block. For uncertainty over seeds and fresh puzzles independently resample blocks and matched pairs within size, retaining all arms, draws and prompts together, 20,000 replicates. Check against a small-sample t interval with crossed variance components and leave-one-block-out results. Six blocks give fragile tails. Simulate actual test operating characteristics before funding, including heterogeneous seeds, unequal rates at/outside margins, loops and matching. If coverage fails, add blocks or label exploratory. Never count puzzles as independent training runs.

Planning calculation, not measured power. At 1,500 matched pairs/size, two sizes and six blocks, assume SD of seed component .015 and SD of pair-averaged component .35, independent additive effects, negligible interaction. SE ≈ sqrt(.015²/6 + .35²/3000) = .00885. Normal 80% detectable R ≈ 2.80 SE = 2.48 pp. At R=0 approximate probability of a 90% interval inside ±3 pp is 2Φ(.03/SE−1.645)−1 ≈ 92%. Using t5 critical values 2.571 and 2.015 as sensitivity gives ~3.02 pp detectable and ~83% containment with fixed SE. At seed SD .03 SE=.0138, normal containment ~40% and t sensitivity ~13%. Include residual interaction variance divided by blocks × pairs in final sizing. With six swaps-based blocks a two-sided 5% rejection essentially requires unanimity. These normal estimates do not guarantee randomization power. A single pilot seed cannot estimate seed SD. Obtain blinded nuisance estimates or preplan the sensitivity range and revise before unblinding. EVAL-7's 1,000/cell for ~5 pp is a fixed-public-model benchmark only.

Report separate 95% exclusion and 90% strict containment flags. Equivalence requires a predeclared ±3 pp on R (±6 on raw interaction), demonstrated learning vs F, nonfloor common support, acceptable simulated coverage and sensitivity to missing outcomes. A narrow null rules out a meaningful **average** preference only for this parent, dose, training procedure and tested range. Opposing effects can cancel. If there is no learning, inadequate power, degenerate cells or truncation instability, report inconclusive. Do not call fresh evaluation universally valid.

Use the mixed dose in all updated arms. For each of 19 policies evaluate 1,500 matched pairs
per B size and 500 pairs per beyond-B size. Use a prespecified native sensitivity subset of
100 per B cell. Gold is separate. For sensitivity bound each cell between observed strict
accuracy with truncated rows assigned zero and that value plus truncation rate. Apply
lower endpoints to positive contrast terms and upper endpoints to negative terms for the
lower bound and reverse for the upper bound. Report completed-only selection sensitivity.
If interpretation flips, limit conclusions to fixed-budget performance.

## Budget and operations

The planning rate is $2.60 per L40S hour including overhead versus the local $2.20 estimate.
A shared clock reserves 180 seconds per stage, leaving 8,127 and 10,896 seconds respectively.
Parent evaluation reserves 1,200 seconds for later work. Stage one protects 495 seconds
for H (450 plus 10%) at the worker deadline. Before **each** update the trainer also
requires 1.10 x (estimated time for the next update + 180 seconds for audit and export)
to fit before that deadline. The initial estimate uses the full token cap at 100 effective
tokens/s. Subsequent estimates use elapsed training time per completed update, carrying
timing across checkpoints. Log the full-dose forecast for information only. If the
next update cannot fit, stop, audit and evaluate the current adapter when at least
one update has run. With 45 s per update the rule permits 150 updates after 480 s of
setup, or 145 after 600 s of parent evaluation plus 300 s of loading. Stage two keeps its 900-second reserve.

At 150 x 2 x 4 x 512, the maximum 614,400 rollout tokens take 6,144 s at the assumed
rate. With 800 items the projection was 600 + 180 + 1.10 x (6,144 + 180 + 900) =
8,726.4 s, beyond budget. With 400 it is 300 s parent + 180 s loading + 1.10 x
(6,144 + 180 + 450) = 7,931.4 s ($5.73), leaving 195.6 s. These estimates assume
evaluation time scales with item count. Actual overhead and throughput remain unmeasured.
The full clock plus three 30-second timeout cushions is 8,217 s ($5.93). A slow individual
step, export or inference can still exceed its allowance. The worker persists a fallback
report before running each subprocess and updates it after a timeout. Missing evaluations
are never treated as measured failures. Image builds are outside the clock. Clock limits
cannot guarantee an invoice amount. Before launch verify the actual rate, image costs,
remaining credit and external spend guard. Stop on projected breach. Combined cap is $14.
At the proposed diluted dose the earlier planning scenario is about $68 for 18 training
runs and evaluation, conditional on measured pilot throughput. Hold if forecast exceeds $80.

Only the lead may launch after review and spending approval. Use the local entrypoint in
modal_train.py with stage positive and approval positive-6USD. A separate invocation for
diluted needs diluted-8USD and audit positive-reviewed-100of100 plus a persisted passing
report. These strings acknowledge a decision and confer no authority themselves.
No automatic progression. Training and evaluation use separate images. Only an allowlist
of clean Git-tracked inputs ships. Neither model weights nor general data are in the repo.
requirements-train.txt locks the resolved Linux x86_64 Python 3.11 packages. Reproduce
with the uv command and eight direct pins in its header. Resolution alone does not test
installation, CUDA compatibility or model execution.

Inspect the dygenerate-exp3-pilot Volume under the stage name. run.json pins code, plan and
absolute deadline. parent.csv, step logs, audit/H/sample.jsonl, adapter, exported policy,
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

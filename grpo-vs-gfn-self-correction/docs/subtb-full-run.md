# The full sub-trajectory balance run

This page records every setting of the full run of `QUEUE_SET=subtb`, each difference from Hu et al. (ICLR 2024, "Amortizing intractable inference in large language models") with its reason, and how the run is launched on SageMaker AI. Every run also writes its exact settings, library versions and GPU to `config.json`.

## The three conditions

| Run | Answers per training problem | Update |
|---|---|---|
| `SubTB-wait-shots3` | 2 own at temperature 1, 2 own at a temperature drawn per step from [0.5, 1.2], 4 that continue after " Wait" | modified sub-trajectory balance (Hu et al., Eq. 3) |
| `T4` | 4 own at temperature 1, 4 that continue after " Wait" | GRPO: reward 1 for the right final answer, advantage normalised within the 8 answers to one problem |
| `SubTB-own-shots3` | 4 own at temperature 1, 4 own at the drawn temperature | modified sub-trajectory balance |

All three runs train Qwen3-1.7B (chat model, thinking off) for 300 steps on the same sequence of training problems: 8 GSM8K training problems per step, alternately with a wrong and a correct step 2. Each condition runs twice, with random seeds 0 and 1. Run 0 of all three conditions goes first. The starts stay identical across methods for any `REWARD_SHOTS` up to 3, because every method leaves the same three reward examples out of training.

## Settings

| Setting | Value | Hu et al., integer arithmetic (Table E.2) | Reason for a difference |
|---|---|---|---|
| Model | Qwen3-1.7B, bfloat16 | instruction-tuned GPT-J 6B | fits one L4 GPU; same model as the earlier runs |
| Objective | modified sub-trajectory balance, λ = 1 | the same | |
| Log reward | log p_ref(Z \| X) + log p_ref(Y \| X Z), summed in log space | log p_LM(X Z Y) | |
| Y | " The answer is {right answer}." | ". The answer is {answer}." | |
| Reward model | the untuned model (adapter off) | the untuned model | |
| Worked examples in the reward prompt | 3 GSM8K training solutions, left out of the training problems | 3 dataset examples | |
| Reward temperature | 1.1 to 1.0, linear over 150 steps | 1.1 to 0.5 over 150 steps | at temperature T the residual carries (1 − 1/T) log p_ref(Z \| X); at T = 0.5 that term is tens to 150 nats on 300-token answers and swamps the answer term. The paper ends at 1.0 on its subjectivity task |
| Stopping points | the empty continuation, line and sentence ends, the end; at most 12 | every token, answers of at most 20 tokens | each stopping point costs one pass of the reward model over the whole prefix; answers here run to 320 tokens |
| Behaviour policy | temperature 1, a temperature drawn once per step from [0.5, 1.2], and the "Wait" answers | temperature 1, a temperature drawn per question from [0.5, 2], a replay buffer | at temperature 2 a 320-token answer turns to noise |
| Replay buffer | none | 50 answers per question, seeded with dataset rationales | the buffer is keyed by question, and no training problem repeats here |
| Answers per update | 8 problems × 8 answers | 32 questions × 16 answers | budget |
| Steps | 300 | 1,000 | budget |
| LoRA | rank 64, alpha 64, dropout 0.1, on q, k, v and o projections | rank 64, alpha 16, dropout 0.1, on attention projections | alpha: with Adam, the change of the adapter's output grows with steps × alpha / rank; 300 × 64/64 = 300 matches the paper's 1,000 × 16/64 = 250 to within 20% |
| Optimiser | AdamW, learning rate 1e-4, weight decay 0.01, 20-step linear warm-up | the same (AdamW's default weight decay) | |
| Gradient clipping | norm 1.0 | none | small batches; the same for GRPO |
| Answer length | up to 320 new tokens | 5 to 20 tokens | the task |
| Wrong training starts | misread (a number from the question replaced and the step recomputed) when the problem allows it, else bump (the result raised by one) | | misread errors keep the arithmetic right, like most GPT-4.1-planted errors in GSM8K-SC |

GRPO (T4) shares the LoRA, optimiser, warm-up, clipping, training problems and evaluation. Its other settings are those of the earlier runs: 8 answers per problem, binary reward on the parsed final answer, no anchor to the untuned model.

## Measures

Full evaluations run before training and every 25 steps. Greedy-only evaluations of the fix test (with the readout) add steps 5, 10, 15, 20, 30, 35, 40 and 45, so the early rise of each method has several points. Every evaluation before the last saves a checkpoint.

- **Fix test.** The 60 GSM8K-SC problems (Tsui, COLM 2026), each with the planted wrong step 2 and with the correct step 2; greedy decoding. Fix rate: share of wrong starts that end with the right answer. False alarm: a correct start whose continuation opens with doubt. Two detectors: the one used since 14 Nov, and a broad one that adds the correction markers of Self-Correction Bench and explicit error or re-check phrases.
- **Answer readout.** The untuned model writes the answer after the continuation and " The answer is", as Hu et al. read Y after Z. Sub-trajectory balance scores Y after every prefix, so a trained model may stop before stating an answer itself. The readout scores every method the same way.
- **Sampled answers.** 4 per start at temperature 1: pass@4, majority vote, and the share of distinct opening lines and final answers (diversity).
- **Location test.** 20 GSM8K test problems with a bump error at step 2, 3 or 4, before and after training.
- **All of GSM8K-SC.** Greedy answers on all 269 eligible GSM8K-SC problems, before and after training.
- **Training diagnostics.** Loss, gradient norm, drift from the untuned model on the policy's own prompt (log-probabilities in evaluation mode, without LoRA dropout, for both methods), answer length, stopping points per answer, whether the reward ranks right answers above wrong ones (pooled, and within one problem), log p_ref of the forced " Wait" token on wrong and correct starts, step time and peak GPU memory.

## Launch on SageMaker AI

`scripts/sagemaker/launch.sh` runs from your own computer with the AWS CLI. It uses a private S3 bucket for control files and results, and an IAM role that can only use that bucket and stop its own notebook instance.

1. `bash scripts/sagemaker/launch.sh setup` creates the bucket and the role.
2. Write a settings file. Example (`BUCKET` is printed by `setup`):

```bash
BUCKET=algoverse-subtb-<account id>-use2
REGION=us-east-2
REPO_URL=https://github.com/amitkov-sudo/grpo-vs-gfn-self-correction.git
COMMIT=<commit to run>
MAX_HOURS_TOTAL=100
INSPECT_HOURS=2
MARK_DONE=1
QUEUE_SET=subtb
SEEDS="0 1"
```

   Leave the other queue settings out to keep the defaults above. A rehearsal sets `MAX_HOURS_TOTAL=3`, `SEEDS=0`, `RUN_PREFIX=rehearsal-subtb-`, `STEPS=2`, `EVAL_EVERY=1`, `EXTRA_ARGS="--eval-n 4 --location-n 2 --eval-samples 2 --eval-all-sc-n 8"` and `MARK_DONE=0`: two steps of every run with small tests, under names the full queue does not count as finished.
3. `bash scripts/sagemaker/launch.sh upload <settings file>` copies it and `job.sh` to the bucket.
4. `bash scripts/sagemaker/launch.sh create` makes the notebook instance (ml.g6.xlarge, an L4 with 24 GB; 50 GB volume), which starts at once. At every start the lifecycle script arms a stop timer of `MAX_HOURS_TOTAL` hours and starts the job. The job installs the requirements, runs the tests and the smoke run (90 minutes at most), then the queue. It copies `outputs/` to the bucket every 10 minutes, checkpoints and adapters included. At the end it copies everything, writes a status (`done` when every run saved its adapter, `partial` or `failed` otherwise) and stops the instance. A queue with no new file for 3 hours counts as stuck and ends the same way, and every stop call repeats until AWS accepts it.
5. `bash scripts/sagemaker/launch.sh status` shows the instance state, the job status, the last log lines and each run's latest step and evaluation. After a stop, `start` runs the queue again, and the queue skips finished runs.
6. `bash scripts/sagemaker/launch.sh fetch` downloads the results. Delete the notebook instance in the console once you have them: a stopped instance still bills its volume.

A rehearsal on 29 Nov 2026 measured about 100 s per step for SubTB with "Wait" answers, 70 s for SubTB on own answers and 30 s for GRPO on this instance; two runs per condition then take about 41 hours. Each start bills at most `MAX_HOURS_TOTAL` hours of the instance ($1.127 an hour in US East, Ohio, on 29 Nov 2026). The run caps (18.5 hours per SubTB run, 11 per GRPO run) keep two runs per condition, 96 hours, under a 100-hour timer. On AWS's free plan, the account closes when its credit runs out, so keep `MAX_HOURS_TOTAL` times the price well under the credit left.

## Limits

One model, one domain, script-made training errors and LLM-planted test errors, two runs per condition, and 300 steps of 64 answers. The comparison with GRPO changes the update, the reward and the use of an anchor at once, so a difference cannot be credited to one of them alone. Planted errors are not the model's own; Wu et al. (2025) report that training on injected errors transfers poorly to a model's own errors.

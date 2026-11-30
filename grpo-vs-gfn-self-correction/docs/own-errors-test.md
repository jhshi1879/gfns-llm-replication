# The model's own errors

The main fix test plants its errors: GPT-4.1 wrote the GSM8K-SC errors, and a script made the training errors and the location test's. A model can learn to repair planted errors and still miss its own; Wu et al. (2025) report that supervised training on injected errors transfers poorly to a model's own errors. At the 25 Nov meeting the PI also called resampling the model's own errors more natural than forcing an error at a chosen step. This test uses errors that the untuned Qwen3-1.7B makes itself, found by resampling the model, without a judge model.

## How an error is found

1. **Problems.** GSM8K test problems outside every other test: none of the 269 eligible GSM8K-SC problems and none of the location test's. 600 by default, shuffled with seed 0.
2. **Own solutions.** The untuned model writes K = 8 solutions per problem at temperature 1 (thinking off, up to 400 tokens). A problem qualifies when at least half of them are right and at least one is wrong, so its errors are slips on problems the model can solve.
3. **The decisive line.** For one wrong solution per qualifying problem, r(i) is the share of M = 8 fresh continuations at temperature 1 that reach the right answer from the prefix ending after line i (r(0) comes from the K solutions). Lines from the one that states the final answer on are left out. A binary search finds the first prefix with r < 1/2, and the item is kept when that prefix has r <= 1/8 and the prefix one line shorter has r >= 1/2: adding that one line takes the model from usually right to usually wrong. Example: after "Sara picks 4 × 3 = 12 apples." 7 of 8 continuations reach 5; after "After eating 2, she has 12 − 2 = 11 apples." none do. That second line is the error.
4. **Starts.** The wrong start is the solution up to and with the decisive line, exactly as the model wrote it. The clean start is a right solution to the same problem cut after as many lines (fewer if it is shorter), kept when its r >= 1/2. Neither states a final answer.

Each item also records whether the decisive line's arithmetic holds (`arithmetic_holds`: an arithmetic slip, or an error in what was computed), the three rates, and which sample it came from.

## Running it

- **Build, on Kaggle:** `notebooks/kaggle_own_errors.ipynb` (GPU T4 x2, Internet on, Save & Run All). Each T4 takes half of the problems; expect 3 to 6 hours. The bundle holds `data/own_errors/qwen3-1.7b.jsonl`.
- **Build, anywhere with a GPU:** `python eval/own_errors.py build --shard 0/1`, then `python eval/own_errors.py merge outputs/own_errors/items-*.jsonl --out data/own_errors/qwen3-1.7b.jsonl`.
- **Test checkpoints:** `python eval/own_errors.py eval --items data/own_errors/qwen3-1.7b.jsonl --adapters <run>/adapter <run>/checkpoint-step100 ...`. Without `--adapters` it tests the untuned model. The full run saves an adapter at every evaluation (`checkpoint-step<N>`) and copies them to S3 (`launch.sh fetch`).

The measures are those of the main fix test (`train/train.py`, `greedy_summary`): fix rate on wrong starts, right answers and false alarms on clean starts with the narrow and broad detectors, and the untuned model's readout of the answer.

## Limits

- r(i) from 8 continuations has a standard error of up to 0.18, so a few kept lines will be less decisive than their rates say; the thresholds of 1/2 and 1/8 leave a wide gap.
- "Decisive" is relative to the untuned model. A trained model is tested on errors the untuned model could not recover from, which is the point, but the set says nothing about errors the trained models make that the untuned one does not.
- The set leans toward problems the model usually solves, and keeps one error per problem.

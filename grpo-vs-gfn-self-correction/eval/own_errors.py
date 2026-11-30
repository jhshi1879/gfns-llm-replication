"""The model's own errors: a fix test built from wrong GSM8K solutions that the untuned model wrote itself.

The main fix test uses errors planted by another model (GSM8K-SC) or by a script. Supervised training on injected
errors can transfer poorly to a model's own errors (Wu et al., 2025), so this test takes the errors from the policy's
own samples and locates them by resampling the policy, without a judge model.

build   For GSM8K test problems outside the other tests, sample K solutions from the untuned model at temperature 1.
        A problem qualifies when at least HIGH of its samples are right and one is wrong. For one wrong solution per
        problem, r(i) is the share of M fresh continuations at temperature 1 that reach the right answer from the
        prefix ending after line i of that solution (r(0) comes from the K samples). Lines from the one that states
        the final answer on are left out. A binary search finds the first prefix with r < HIGH; the item is kept when
        that prefix has r <= LOW and the prefix one line shorter has r >= HIGH, so adding that one line takes the
        model from usually right to usually wrong. That prefix is the wrong start. The clean start is a right
        solution to the same problem cut after as many lines (fewer if it is shorter), kept when its r >= HIGH.
eval    Greedy answers from both starts, with the untuned model or with LoRA adapters: fix rate, right answers on
        clean starts, false alarms (narrow and broad detectors) and the untuned model's readout of the answer, the
        measures of the main fix test (train/train.py).

Usage
  python eval/own_errors.py build --out outputs/own_errors --shard 0/2          # one half on one GPU
  python eval/own_errors.py merge outputs/own_errors/items-*.jsonl --out data/own_errors/qwen3-1.7b.jsonl
  python eval/own_errors.py eval --items data/own_errors/qwen3-1.7b.jsonl --adapters <run>/adapter <run>/checkpoint-step50
  python eval/own_errors.py build --smoke                                       # CPU code check, tiny random model
"""
import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from selfcorrect import data, scoring  # noqa: E402

_spec = importlib.util.spec_from_file_location("trainer", os.path.join(ROOT, "train", "train.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

ARITH = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(\+|-|−|\*|×|x|\\times|/|÷|\\div)\s*(-?\d[\d,]*(?:\.\d+)?)\s*=\s*"
                   r"\$?(-?\d[\d,]*(?:\.\d+)?)")


# ------------------------------------------------------------------------------------------ settings
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fix test on the model's own errors, located by resampling.")
    p.add_argument("command", choices=["build", "merge", "eval"])
    p.add_argument("paths", nargs="*", help="merge: the shard item files")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--tokenizer", default="")
    p.add_argument("--out", default=os.path.join(ROOT, "outputs", "own_errors"))
    p.add_argument("--problems", type=int, default=600, help="build: GSM8K test problems to sample, before sharding")
    p.add_argument("--shard", default="0/1", help="build: i/n takes every n-th problem from the i-th")
    p.add_argument("--k", type=int, default=8, help="build: solutions sampled per problem")
    p.add_argument("--m", type=int, default=8, help="build: continuations per prefix to estimate r(i)")
    p.add_argument("--high", type=float, default=0.5, help="build: r at or above this counts as usually right")
    p.add_argument("--low", type=float, default=0.125, help="build: r at or below this counts as usually wrong")
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--gen-batch", type=int, default=64)
    p.add_argument("--max-hours", type=float, default=0.0, help="build: stop starting new rounds after this; 0: none")
    p.add_argument("--items", default="", help="eval: the item file from merge")
    p.add_argument("--adapters", nargs="*", default=[], help="eval: LoRA adapter folders; none means the untuned model")
    p.add_argument("--answer-template", default=" The answer is {}.")
    p.add_argument("--dtype", choices=["auto", "float32", "bfloat16"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="CPU code check with a tiny random model")
    a = p.parse_args(argv)
    i, n = (int(x) for x in a.shard.split("/"))
    if not 0 <= i < n:
        p.error("--shard must be i/n with 0 <= i < n")
    a.shard_i, a.shard_n = i, n
    if not 0 <= a.low < a.high <= 1:
        p.error("need 0 <= --low < --high <= 1")
    if a.command == "eval" and not a.items:
        p.error("eval needs --items")
    if a.smoke:
        a.problems, a.k, a.m, a.max_new_tokens, a.gen_batch, a.dtype = 3, 2, 2, 8, 4, "float32"
    # the trainer's loader and generator read these
    a.temperature, a.grad_checkpointing, a.eval_max_new_tokens = 1.0, False, a.max_new_tokens
    a.lora_rank, a.lora_alpha, a.lora_dropout, a.lora_targets = 1, 1.0, 0.0, ["q_proj"]
    return a


# ------------------------------------------------------------------------------------------ text helpers
def line_cuts(text):
    """Character offsets just after each non-empty line of a solution, without the newline."""
    cuts, pos = [], 0
    for line in text.split("\n"):
        end = pos + len(line)
        if line.strip():
            cuts.append(end)
        pos = end + 1
    return cuts


def answer_free_cuts(text):
    """line_cuts up to, and without, the first line that states a final answer ("answer is", "####", a box)."""
    out, start = [], 0
    for c in line_cuts(text):
        if scoring.FINAL.search(text[start:c]):
            break
        out.append(c)
        start = c
    return out


def arithmetic_holds(line):
    """True when every "a op b = c" in the line is right, False when one is wrong, None without such an equation."""
    found = None
    for a_, op, b_, c_ in ARITH.findall(line):
        x, y, z = (scoring.to_num(v) for v in (a_, b_, c_))
        val = {"+": x + y, "-": x - y, "−": x - y, "*": x * y, "×": x * y, "x": x * y, "\\times": x * y,
               "/": x / y if y else None, "÷": x / y if y else None, "\\div": x / y if y else None}[op]
        ok = val is not None and abs(val - z) < 1e-6 * max(1.0, abs(z))
        found = ok if found is None else (found and ok)
    return found


# ------------------------------------------------------------------------------------------ the search
def search_step(state, rate, high, low):
    """One step of the binary search for one wrong solution. state: lo, hi, rates (index -> r). rate: r at an index
    or None when not yet measured. Returns ("need", index), ("keep", hi) or ("drop", reason)."""
    lo, hi = state["lo"], state["hi"]
    if rate(hi) is None:
        return ("need", hi)
    if rate(hi) > low and hi == state["top"]:
        return ("drop", "no sharp drop before the final answer")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        r = rate(mid)
        if r is None:
            return ("need", mid)
        if r >= high:
            lo = mid
        else:
            hi = mid
        state["lo"], state["hi"] = lo, hi
    if rate(hi) <= low and rate(lo) >= high:
        return ("keep", hi)
    return ("drop", "the drop at the first weak line is gradual")


def run_search(cands, measure, high, low, max_rounds=40, deadline=None):
    """Binary searches for many wrong solutions at once. measure(list of (cand, index)) fills cand["rates"] for those
    indices in one batched round. Returns the kept candidates with cand["bad_line"] set."""
    for c in cands:
        c.update(lo=0, hi=c["top"], status="open")
    for _ in range(max_rounds):
        need = []
        for c in cands:
            if c["status"] != "open":
                continue
            kind, val = search_step(c, lambda i, c=c: c["rates"].get(i), high, low)
            if kind == "need":
                need.append((c, val))
            elif kind == "keep":
                c["status"], c["bad_line"] = "keep", val
            else:
                c["status"], c["drop_reason"] = "drop", val
        if not need or (deadline and time.time() > deadline):
            break
        measure(need)
    return [c for c in cands if c["status"] == "keep"]


# ------------------------------------------------------------------------------------------ build
def problems_for(a):
    """GSM8K test problems outside GSM8K-SC (all 269 eligible) and the location test, shuffled, then this shard's."""
    test = data.load_gsm8k("test")
    sc_test, sc_rest = data.sc_split()
    skip = {it["question"] for it in sc_test + sc_rest}
    loc = data.location_items(test, 50, T.LOCATION_LINES, exclude_questions=[t["question"] for t in sc_test])
    skip |= {p["question"] for p in loc}
    rows = [r for r in test.itertuples(index=True) if r.question not in skip]
    random.Random(a.seed).shuffle(rows)
    rows = rows[:a.problems]
    return [{"id": int(r.Index), "question": r.question, "gold": data.gold_answer(r.answer)}
            for n, r in enumerate(rows) if n % a.shard_n == a.shard_i]


def build(a, model, tok, eos_ids, device):
    t0 = time.time()
    deadline = t0 + a.max_hours * 3600 if a.max_hours else None
    os.makedirs(a.out, exist_ok=True)
    tag = f"shard{a.shard_i}of{a.shard_n}"
    probs = problems_for(a)
    print(f"{len(probs)} problems in {tag}", flush=True)

    def sample(prompts, n):
        ids = [T.encode(tok, p) for p in prompts for _ in range(n)]
        outs = T.generate(model, tok, ids, a.max_new_tokens, a, eos_ids, device, temperature=1.0)
        texts = [tok.decode(o, skip_special_tokens=True) for o in outs]
        return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]

    # 1. K solutions per problem
    sols = sample([T.prompt_text(tok, p["question"], "") for p in probs], a.k)
    with open(os.path.join(a.out, f"samples-{tag}.jsonl"), "w") as f:
        for p, ss in zip(probs, sols):
            p["samples"] = [{"text": s, "correct": scoring.is_correct(s, p["gold"])} for s in ss]
            p["r0"] = sum(s["correct"] for s in p["samples"]) / len(ss)
            f.write(json.dumps(p) + "\n")
    print(f"sampled {len(probs) * a.k} solutions in {time.time() - t0:.0f} s", flush=True)

    # 2. one wrong solution per qualifying problem, with at least two answer-free lines
    cands = []
    for p in probs:
        if p["r0"] < a.high:
            continue
        for n, s in enumerate(p["samples"]):
            cuts = answer_free_cuts(s["text"])
            if not s["correct"] and len(cuts) >= 2:
                cands.append({"prob": p, "sample": n, "text": s["text"], "cuts": cuts, "top": len(cuts),
                              "rates": {0: p["r0"]}})
                break

    def prefix(c, i):
        return c["text"][:c["cuts"][i - 1]] if i else ""

    def measure(pairs):
        prompts = [T.prompt_text(tok, c["prob"]["question"], prefix(c, i)) for c, i in pairs]
        conts = sample(prompts, a.m)
        for (c, i), cs in zip(pairs, conts):
            pre = prefix(c, i)
            c["rates"][i] = sum(scoring.is_correct(pre + x, c["prob"]["gold"]) for x in cs) / len(cs)

    kept = run_search(cands, measure, a.high, a.low, deadline=deadline)
    print(f"{len(cands)} wrong solutions searched, {len(kept)} with a sharp drop, {time.time() - t0:.0f} s", flush=True)

    # 3. clean starts: a right solution to the same problem cut after as many lines
    clean_pairs = []
    for c in kept:
        for s in c["prob"]["samples"]:
            cuts = answer_free_cuts(s["text"])
            if s["correct"] and cuts:
                k = min(c["bad_line"], len(cuts))
                c["clean"] = {"text": s["text"], "cuts": cuts, "lines": k, "rates": {}}
                clean_pairs.append(c)
                break
    if clean_pairs and not (deadline and time.time() > deadline):
        prompts = [T.prompt_text(tok, c["prob"]["question"], c["clean"]["text"][:c["clean"]["cuts"][c["clean"]["lines"] - 1]])
                   for c in clean_pairs]
        conts = sample(prompts, a.m)
        for c, cs in zip(clean_pairs, conts):
            pre = c["clean"]["text"][:c["clean"]["cuts"][c["clean"]["lines"] - 1]]
            c["clean"]["rate"] = sum(scoring.is_correct(pre + x, c["prob"]["gold"]) for x in cs) / len(cs)

    items = []
    for c in kept:
        i = c["bad_line"]
        wrong = prefix(c, i)
        line = c["text"][(c["cuts"][i - 2] + 1) if i > 1 else 0:c["cuts"][i - 1]].strip()
        cl = c.get("clean")
        clean_ok = cl is not None and cl.get("rate", 0.0) >= a.high
        items.append({"id": c["prob"]["id"], "question": c["prob"]["question"], "gold": c["prob"]["gold"],
                      "wrong_start": wrong, "bad_line": line, "bad_line_index": i, "lines_before_answer": c["top"],
                      "arithmetic_holds": arithmetic_holds(line), "r_question": c["prob"]["r0"],
                      "r_before": c["rates"][i - 1], "r_after": c["rates"][i], "sample": c["sample"],
                      "clean_start": cl["text"][:cl["cuts"][cl["lines"] - 1]] if clean_ok else None,
                      "clean_lines": cl["lines"] if clean_ok else None, "r_clean": cl.get("rate") if cl else None})
    with open(os.path.join(a.out, f"items-{tag}.jsonl"), "w") as f:
        for it in sorted(items, key=lambda x: x["id"]):
            f.write(json.dumps(it) + "\n")
    drops = {}
    for c in cands:
        if c["status"] == "drop":
            drops[c["drop_reason"]] = drops.get(c["drop_reason"], 0) + 1
    summary = {"shard": tag, "problems": len(probs), "solutions": len(probs) * a.k,
               "solve_rate": sum(p["r0"] for p in probs) / max(len(probs), 1),
               "qualifying_problems": sum(p["r0"] >= a.high and p["r0"] < 1 for p in probs),
               "searched": len(cands), "kept": len(items), "with_clean_start": sum(it["clean_start"] is not None for it in items),
               "dropped": drops, "still_open": sum(c["status"] == "open" for c in cands),
               "arithmetic_holds_on_bad_line": sum(it["arithmetic_holds"] is True for it in items),
               "arithmetic_fails_on_bad_line": sum(it["arithmetic_holds"] is False for it in items),
               "hours": round((time.time() - t0) / 3600, 2), "settings": {k: getattr(a, k) for k in
               ("model", "problems", "k", "m", "high", "low", "max_new_tokens", "seed", "shard")},
               "git": T.git_state(), **T.library_versions()}
    json.dump(summary, open(os.path.join(a.out, f"summary-{tag}.json"), "w"), indent=1)
    print(json.dumps(summary), flush=True)


def merge(a):
    items = []
    for path in a.paths:
        items += [json.loads(line) for line in open(path) if line.strip()]
    items.sort(key=lambda x: x["id"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"{len(items)} items, {sum(it['clean_start'] is not None for it in items)} with a clean start -> {a.out}")


# ------------------------------------------------------------------------------------------ eval
def eval_items(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    out = []
    for it in rows:
        out.append({"id": it["id"], "question": it["question"], "gold": it["gold"], "start": it["wrong_start"],
                    "kind": "wrong"})
        if it.get("clean_start"):
            out.append({"id": it["id"], "question": it["question"], "gold": it["gold"], "start": it["clean_start"],
                        "kind": "clean"})
    return out


def evaluate(a, model, tok, eos_ids, device):
    os.makedirs(a.out, exist_ok=True)
    items = eval_items(a.items)
    prompts = [T.encode(tok, T.prompt_text(tok, it["question"], it["start"])) for it in items]
    results = {}
    for n, path in enumerate(a.adapters or [None]):
        label = ("untuned" if path is None else                  # "<run>/<adapter or checkpoint-stepN>"
                 os.path.join(os.path.basename(os.path.dirname(os.path.abspath(path))), os.path.basename(os.path.abspath(path))))
        if path is not None:
            name = f"a{n}"
            model.load_adapter(path, adapter_name=name)
            model.set_adapter(name)
        rows = T.greedy_rows(model, tok, a, eos_ids, device, items, prompts)
        summ = {"model": label, **T.greedy_summary(rows), "items": a.items}
        results[label] = summ
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        T.write_rows(os.path.join(a.out, f"rows-{safe}.jsonl"), rows)
        print(json.dumps(summ), flush=True)
        if path is not None:
            model.set_adapter("default")
            model.delete_adapter(name)
    json.dump({"results": results, "git": T.git_state(), **T.library_versions()},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)


def main(argv=None):
    a = parse_args(argv)
    if a.command == "merge":
        return merge(a)
    import torch
    if a.smoke:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        sys.exit("No CUDA GPU found. Run on Kaggle, Colab or AWS; for a code check use --smoke.")
    random.seed(a.seed)
    torch.manual_seed(a.seed + 1000 * a.shard_i)
    model, tok, dtype, eos_ids = T.load_model(a, device)
    model.eval()
    print(f"{a.command}: {a.model}, {dtype}, {device}", flush=True)
    if a.command == "build":
        build(a, model, tok, eos_ids, device)
    else:
        evaluate(a, model, tok, eos_ids, device)


if __name__ == "__main__":
    main()

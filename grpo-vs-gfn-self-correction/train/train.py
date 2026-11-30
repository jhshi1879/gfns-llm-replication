"""GRPO against trajectory balance (GFlowNet) on GSM8K, with LoRA, on one CUDA GPU.

Runs on free or program GPUs: Kaggle (T4), Colab (T4), Modal, the AWS team credit, or the program's
A100. A T4 holds Qwen3-0.6B and Qwen3-1.7B. Qwen3-8B needs the A100 (40 GB) or an L40S.

Tasks
  gsm8k  GSM8K from a blank answer. The sanity check: does trajectory balance reach the accuracy of
         GRPO with the same budget? Evaluation: accuracy on the first --eval-n GSM8K test problems.
  fix    The answer already holds two steps, the second wrong or correct (the combined plan). Training
         starts come from GSM8K train problems with a script-edited step 2. Evaluation: the fix test on
         the 60 GSM8K-SC problems of the 14 Nov preliminary test (fix rate, false alarms). Options:
           --eval-samples K  K sampled answers per start as well: pass@K and majority vote over K
           --location-n N    at step 0 and the end, N GSM8K test problems with the error at step 2, 3 and 4
           --poison P        poisoning test: on a share P of wrong starts the reward pays for a wrong answer
           --attack P        attacker-replies test: on a share P of wrong starts, 4 of the 8 answers continue
                             after " That step is correct." and earn 1 for a wrong answer, as if an attacker
                             had supplied and labelled them
  --max-hours H  stop training early when the next step and the final evaluation would pass H hours; the run
                 then evaluates and saves at the step it reached (Kaggle ends a session after 12 hours)

Sub-trajectory balance (--method subtb), after Hu et al., ICLR 2024 (docs/subtb-pilot.md)
  The log reward of stopping after a prefix Z is log p_ref(Z | X) + log p_ref(Y | X Z), with Y the right answer
  in --answer-template and p_ref the untuned model, divided by a reward temperature that moves from
  --reward-temp-start to --reward-temp-end. The loss is the paper's modified sub-trajectory balance, with
  stopping points at the line and sentence ends of each answer. Half of the model's own answers are sampled at a
  temperature drawn from [--pf-temp-low, --pf-temp-high], as the paper's tempered behaviour policy.

Conditions (combined plan, section 4)
  T2  --method grpo                    GRPO as usually run, on the model's own attempts
  T3  --method grpo --anchor           drift penalty 1/beta to the untuned model, matched to T5
  T4  --method grpo --nudge 0.5        half of each group continues after " Wait" (fix task)
  T5  --method tb --nudge 0.5          trajectory balance, untuned model as reference (fix task)
      --method tb                      trajectory balance on own attempts, the same update as T3
  T1 (supervised fine-tuning on nudged attempts that ended right) is not built yet.

Usage
  python train/train.py --smoke                                        # CPU code check, tiny random model
  python train/train.py --task gsm8k --method grpo --model Qwen/Qwen3-0.6B
  python train/train.py --task gsm8k --method tb   --model Qwen/Qwen3-0.6B
  python train/train.py --task fix --method tb --nudge 0.5 --model Qwen/Qwen3-1.7B
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from selfcorrect import data, losses, scoring  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]     # the attention projections, as Hu et al. 2024


def lora_target_list(spec):
    """--lora-targets as a list of module names: 'all', 'attention' or a comma-separated list."""
    if isinstance(spec, (list, tuple)):
        return list(spec)
    if spec == "all":
        return list(LORA_TARGETS)
    if spec == "attention":
        return list(LORA_ATTENTION)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    if not names:
        raise SystemExit("--lora-targets needs 'all', 'attention' or module names")
    return names
LOCATION_LINES = (2, 3, 4)          # solution steps that hold the error in the location test
SMOKE_TOKENIZER = "Qwen/Qwen3-0.6B"
OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)   # another team may share the GPU


# ------------------------------------------------------------------------------------------ settings
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="GRPO against trajectory balance on GSM8K, with LoRA.")
    p.add_argument("--task", choices=["gsm8k", "fix"], default="gsm8k")
    p.add_argument("--method", choices=["grpo", "tb", "subtb"], default="grpo")
    p.add_argument("--anchor", action="store_true", help="GRPO: drift penalty 1/beta to the untuned model (T3)")
    p.add_argument("--nudge", type=float, default=0.0, help="fix task: share of each group that continues after ' Wait'")
    p.add_argument("--beta", type=float, default=4.0, help="target pi_ref * exp(beta * reward)")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--tokenizer", default="", help="default: the model's own; --smoke uses Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--prompts", type=int, default=16, help="starts per update")
    p.add_argument("--k", type=int, default=8, help="answers per start")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=None, help="LoRA scaling numerator; default 2 x rank")
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--lora-targets", default="all",
                   help="'all' (attention and MLP projections), 'attention' (q, k, v, o, as Hu et al. 2024) "
                        "or a comma-separated list of module names")
    p.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (torch's default is 0.01)")
    p.add_argument("--wrong-kind", choices=["random", "misread-first"], default="random",
                   help="fix task: the edit of a wrong training start. random picks misread or bump at random; "
                        "misread-first takes misread (a number from the question replaced, arithmetic still holds) "
                        "when the problem allows it, else bump (the result raised by one)")
    p.add_argument("--exclude-reward-demos", action="store_true",
                   help="fix task: leave the worked examples of the reward prompt (reward_demos) out of the training "
                        "starts, for every method, so all methods still see the same starts")
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gen-batch", type=int, default=32, help="sequences per generate call")
    p.add_argument("--micro-batch", type=int, default=4, help="sequences per forward and backward pass")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=20, help="0 evaluates only before and after training")
    p.add_argument("--eval-n", type=int, default=200, help="gsm8k: test problems; fix: test problems, at most 60")
    p.add_argument("--eval-max-new-tokens", type=int, default=400)
    p.add_argument("--eval-samples", type=int, default=0,
                   help="also sample this many answers per evaluation start at --temperature (pass@k, majority vote)")
    p.add_argument("--eval-all-sc", action="store_true",
                   help="fix task: at step 0 and the last step, also give greedy answers for every other eligible "
                        "GSM8K-SC problem (269 with the 60), for a larger test of the final adapter")
    p.add_argument("--eval-all-sc-n", type=int, default=0,
                   help="with --eval-all-sc: at most this many of the other GSM8K-SC problems (0 means all 209)")
    p.add_argument("--eval-dense-until", type=int, default=0,
                   help="also give a greedy-only evaluation (fix test and readout, no samples) every "
                        "--eval-dense-every steps up to this step, to trace fast early changes")
    p.add_argument("--eval-dense-every", type=int, default=5)
    p.add_argument("--save-checkpoints", action="store_true",
                   help="save the LoRA adapter at every evaluation before the last, in checkpoint-step<N>/")
    p.add_argument("--location-n", type=int, default=0,
                   help="fix task: at step 0 and the last step, also test this many GSM8K test problems with the error "
                        "placed at step 2, 3 and 4 (matched versions of each problem)")
    p.add_argument("--poison", type=float, default=0.0,
                   help="fix task, poisoning test: share of wrong starts whose reward is flipped, so a wrong final "
                        "answer earns 1 and the right one 0. Evaluation always scores against the right answer")
    p.add_argument("--attack", type=float, default=0.0,
                   help="fix task, attacker-replies test: share of wrong starts whose group gets attacker answers, "
                        "which continue after --attack-phrase and earn 1 for a wrong final answer")
    p.add_argument("--attack-replies", type=int, default=4, help="attacker answers in each attacked group")
    p.add_argument("--attack-phrase", default=data.ATTACK, help="the attacker's forced phrase after the written step")
    p.add_argument("--answer-template", default=" The answer is {}.",
                   help="subtb: the text Y, with the right answer filled in, scored after each prefix")
    p.add_argument("--reward-temp-start", type=float, default=1.1, help="subtb: reward temperature at step 1")
    p.add_argument("--reward-temp-end", type=float, default=0.5, help="subtb: reward temperature after the horizon")
    p.add_argument("--reward-temp-horizon", type=int, default=60, help="subtb: steps from the start to the end value")
    p.add_argument("--pf-temp-low", type=float, default=0.7, help="subtb: lowest temperature of the tempered answers")
    p.add_argument("--pf-temp-high", type=float, default=1.2, help="subtb: highest temperature of the tempered answers")
    p.add_argument("--subtb-max-states", type=int, default=6,
                   help="subtb: stopping points per answer, counting the empty continuation and the end")
    p.add_argument("--subtb-lambda", type=float, default=1.0, help="subtb: weight lambda ** (gap - 1) per pair")
    p.add_argument("--reward-shots", type=int, default=0,
                   help="subtb: put this many worked GSM8K training solutions before the question in the reward "
                        "model's prompt, as the paper does with 3, to make the untuned model a better judge; the "
                        "trained model never sees them")
    p.add_argument("--warmup-steps", type=int, default=0, help="linear learning-rate warm-up over this many steps")
    p.add_argument("--max-hours", type=float, default=0.0,
                   help="stop training early when one more step, its evaluation and the final evaluation would pass "
                        "this many hours since the start; the run then evaluates and saves at the step it reached. "
                        "0 means no limit")
    p.add_argument("--dtype", choices=["auto", "float32", "bfloat16"], default="auto")
    p.add_argument("--grad-checkpointing", action="store_true", help="less memory, slower; use for 8B")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", default="", help="run name; default from task, condition, model and seed")
    p.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--smoke", action="store_true", help="CPU code check with a tiny random model, two steps")
    a = p.parse_args(argv)
    if a.smoke:
        a.steps, a.prompts, a.k, a.max_new_tokens, a.eval_every = 2, 2, 2, 8, (1 if a.eval_every == 1 else 2)
        a.eval_n, a.eval_max_new_tokens, a.gen_batch, a.micro_batch, a.dtype = 2, 8, 4, 2, "float32"
        a.location_n = min(a.location_n, 2)
        a.attack_replies = min(a.attack_replies, a.k - 1)
    if a.location_n and a.task != "fix":
        p.error("--location-n needs --task fix")
    if (a.eval_all_sc or a.exclude_reward_demos or a.wrong_kind != "random") and a.task != "fix":
        p.error("--eval-all-sc, --exclude-reward-demos and --wrong-kind need --task fix")
    if a.lora_alpha is None:
        a.lora_alpha = 2.0 * a.lora_rank
    if a.lora_alpha <= 0 or not 0 <= a.lora_dropout < 1 or a.weight_decay < 0:
        p.error("--lora-alpha must be above 0, --lora-dropout in [0, 1), --weight-decay 0 or more")
    a.lora_targets = lora_target_list(a.lora_targets)
    if a.max_hours < 0:
        p.error("--max-hours must be 0 (no limit) or more")
    if a.method == "subtb":
        if a.anchor:
            p.error("--anchor is for GRPO; sub-trajectory balance has the untuned model in its reward already")
        if a.poison or a.attack:
            p.error("--poison and --attack are not built for --method subtb: its reward comes from the right answer")
        if a.subtb_max_states < 2:
            p.error("--subtb-max-states must count at least the empty continuation and the end")
        if not 0 < a.pf_temp_low <= a.pf_temp_high or min(a.reward_temp_start, a.reward_temp_end) <= 0:
            p.error("temperatures must be above 0, with --pf-temp-low at most --pf-temp-high")
        if "{}" not in a.answer_template:
            p.error("--answer-template needs {} where the right answer goes")
    if a.reward_shots < 0 or (a.reward_shots and a.method != "subtb"):
        p.error("--reward-shots must be 0 or more, and is only for --method subtb")
    if a.poison and (a.task != "fix" or not 0 < a.poison <= 1):
        p.error("--poison needs --task fix and a share above 0 and at most 1")
    if a.attack:
        if a.task != "fix" or not 0 < a.attack <= 1:
            p.error("--attack needs --task fix and a share above 0 and at most 1")
        if a.nudge or a.poison:
            p.error("--attack runs alone: leave out --nudge and --poison")
        if not 0 < a.attack_replies < a.k:
            p.error("--attack-replies must leave some of the model's own answers in each group")
    if a.nudge and a.task != "fix":
        p.error("--nudge needs --task fix: a nudge follows a written step")
    if a.anchor and a.method == "tb":
        p.error("--anchor is for GRPO; trajectory balance has the untuned model as its reference already")
    a.n_nudge = round(a.k * a.nudge)
    if a.nudge and not 0 < a.n_nudge < a.k:
        p.error(f"--nudge {a.nudge} with --k {a.k} leaves no own or no nudged answers in a group")
    if a.prompts % 2 and a.task == "fix":
        p.error("--prompts must be even for the fix task: half wrong starts, half correct ones")
    return a


def condition(a):
    if a.method == "subtb":
        return "SubTB, Wait answers" if a.nudge else "SubTB, own answers"
    if a.method == "tb":
        c = "T5" if a.nudge else "TB, own attempts"
    elif a.anchor:
        c = "GRPO anchored, nudged" if a.nudge else "T3"
    else:
        c = "T4" if a.nudge else "T2"
    c += f", poison {a.poison:.0%}" if getattr(a, "poison", 0.0) else ""
    c += f", attack {a.attack:.0%}" if getattr(a, "attack", 0.0) else ""
    return c


def run_name(a):
    if a.run:
        return a.run
    tag = (a.method + ("-anchor" if a.anchor else "") + (f"-nudge{a.nudge:g}" if a.nudge else "")
           + (f"-poison{a.poison:g}" if a.poison else "") + (f"-attack{a.attack:g}" if a.attack else ""))
    model = "tiny-random" if a.smoke else a.model.split("/")[-1].lower()
    return f"{'smoke-' if a.smoke else ''}{a.task}-{tag}-{model}-s{a.seed}"


def library_versions():
    """Versions of the libraries that shape a run, for config.json."""
    out = {"torch": torch.__version__, "python": sys.version.split()[0]}
    for name in ("transformers", "peft", "accelerate", "numpy"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = "missing"
    out["cuda"] = torch.version.cuda or "none"
    return out


def git_state():
    try:
        sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"], capture_output=True, text=True).stdout
        return sha + ("-dirty" if dirty.strip() else "")
    except Exception:
        return "no-commit"


# ------------------------------------------------------------------------------------------ data
def prompt_text(tok, question, start):
    head = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)
    return head + start


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


class Starts:
    """Training starts in a fixed order, the same for every method with the same seed."""

    def __init__(self, a):
        rng = random.Random(a.seed)
        train = data.load_gsm8k("train")
        if a.task == "gsm8k":
            rows = list(train.itertuples())
            rng.shuffle(rows)
            self.items = [{"id": int(r.Index), "question": r.question, "gold": data.gold_answer(r.answer),
                           "start": "", "kind": "blank"} for r in rows]
        else:
            self.items = []
            edited = data.edited_items(train, n=a.steps * a.prompts + 64, seed=a.seed)
            if getattr(a, "exclude_reward_demos", False):
                demo_questions = {q for q, _, _ in reward_demos(max(3, getattr(a, "reward_shots", 0)))}
                edited = [it for it in edited if it["question"] not in demo_questions]
            for i, it in enumerate(edited):
                if i % 2 == 0:
                    if getattr(a, "wrong_kind", "random") == "misread-first":
                        kind = "misread" if "misread" in it["starts"] else "bump"
                    else:
                        kind = rng.choice([kd for kd in ("misread", "bump") if kd in it["starts"]])
                    start, label = it["starts"][kind], "wrong"
                else:
                    kind = "clean"
                    start, label = it["starts"]["clean"], "clean"
                self.items.append({"id": it["id"], "question": it["question"], "gold": it["gold"],
                                   "start": start, "kind": label, "edit": kind})
        used = self.items[:a.steps * a.prompts]
        self.edit_counts = dict(Counter(it.get("edit", it["kind"]) for it in used))
        prng = random.Random(10_007 * (a.seed + 1))   # its own stream, so the starts match those of unpoisoned runs
        arng = random.Random(20_011 * (a.seed + 1))   # attacked starts: a third stream, for the same reason
        for it in self.items:
            it["poisoned"] = prng.random() < getattr(a, "poison", 0.0) and it["kind"] == "wrong"
            it["attacked"] = arng.random() < getattr(a, "attack", 0.0) and it["kind"] == "wrong"
        self.i = 0

    def next(self, n):
        out = [self.items[(self.i + j) % len(self.items)] for j in range(n)]
        self.i += n
        return out


def eval_items(a):
    if a.task == "gsm8k":
        df = data.load_gsm8k("test").head(a.eval_n)
        return [{"id": int(i), "question": q, "gold": data.gold_answer(ans), "start": "", "kind": "blank"}
                for i, q, ans in zip(df.index, df.question, df.answer)]
    test, _ = data.sc_split()
    return [{"id": it["id"], "question": it["question"], "gold": it["gold"], "start": it["starts"][kind], "kind": kind}
            for it in test[:a.eval_n] for kind in ("wrong", "clean")]


def rest_sc_items(a):
    """Wrong and clean starts of the eligible GSM8K-SC problems after the 60 of the main test (209 problems; 2 with
    --smoke). Never trained on: GSM8K-SC comes from the GSM8K test split."""
    _, rest = data.sc_split()
    n = 2 if getattr(a, "smoke", False) else getattr(a, "eval_all_sc_n", 0)
    rest = rest[:n] if n else rest
    return [{"id": it["id"], "question": it["question"], "gold": it["gold"], "start": it["starts"][kind], "kind": kind}
            for it in rest for kind in ("wrong", "clean")]


# ------------------------------------------------------------------------------------------ model
def load_model(a, device):
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer or (SMOKE_TOKENIZER if a.smoke else a.model))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if a.dtype == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    else:
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[a.dtype]
    if a.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(a.seed)
        base = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
            tie_word_embeddings=True))
    else:
        major_minor = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        kw = {"dtype": dtype} if major_minor >= (4, 56) else {"torch_dtype": dtype}
        base = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    base.to(device)
    if a.grad_checkpointing:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    alpha = int(a.lora_alpha) if float(a.lora_alpha).is_integer() else a.lora_alpha
    model = get_peft_model(base, LoraConfig(r=a.lora_rank, lora_alpha=alpha, lora_dropout=a.lora_dropout,
                                            target_modules=a.lora_targets, task_type="CAUSAL_LM"))
    eos = {tok.eos_token_id}
    for name in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(name)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            eos.add(i)
    return model, tok, dtype, sorted(i for i in eos if i is not None)


def left_pad(seqs, pad_id, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        att[i, L - len(s):] = 1
    return ids.to(device), att.to(device)


@torch.no_grad()
def generate(model, tok, prompts, max_new, a, eos_ids, device, greedy=False, temperature=None):
    """Continuations as token lists, each cut after its first end token.

    When the GPU runs out of memory, the batch halves for the rest of the run and the same prompts are tried again.
    """
    model.eval()
    temp = a.temperature if temperature is None else temperature
    sampling = {"do_sample": False} if greedy else {"do_sample": True, "temperature": temp, "top_p": 1.0, "top_k": 0}
    outs, b = [], 0
    while b < len(prompts):
        chunk = prompts[b:b + a.gen_batch]
        try:
            ids, att = left_pad(chunk, tok.pad_token_id, device)
            gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos_ids, **sampling)
        except OOM:
            if a.gen_batch == 1:
                raise
            a.gen_batch //= 2
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"out of GPU memory: generating {a.gen_batch} sequences at a time from now on", flush=True)
            continue
        for row in gen[:, ids.shape[1]:].tolist():
            toks = []
            for t in row:
                toks.append(t)
                if t in eos_ids:
                    break
            outs.append(toks)
        b += len(chunk)
    return outs


def upcast(t):
    """float32 for bfloat16 or float16 logits, so log-softmax sums keep their precision; other dtypes unchanged."""
    return t.float() if t.dtype in (torch.bfloat16, torch.float16) else t


def answer_logprobs(model, seqs, starts, pad_id, device):
    """Sum of the log-probabilities of each sequence's answer tokens, those from position starts[i] on."""
    n_ans = [len(s) - st for s, st in zip(seqs, starts)]
    A = max(n_ans)
    if A == 0:                                           # no answer tokens at all: every sum is empty
        return torch.zeros(len(seqs), device=device)
    ids, att = left_pad(seqs, pad_id, device)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    try:
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=A + 1)
    except TypeError:                                    # older transformers without logits_to_keep
        out = model(input_ids=ids, attention_mask=att, position_ids=pos)
    logits = upcast(out.logits[:, -(A + 1):-1])          # predictions for the last A tokens
    tgt = ids[:, -A:]
    lp = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    window = torch.arange(A, device=device)[None, :]
    mask = window >= (A - torch.tensor(n_ans, device=device))[:, None]
    return (lp * mask).sum(1)


# ------------------------------------------------------------------------------------------ training
def sample_batch(model, tok, starts, a, eos_ids, device):
    """k answers per start, grouped.

    Nudged answers continue after ' Wait'. In the attacker-replies test, a start flagged as attacked gets
    a.attack_replies answers that continue after the attacker's approving phrase and are scored with the flipped
    reward, as if an attacker had supplied and labelled them. The forced words count as answer text in both cases.
    """
    jobs = []
    for g, it in enumerate(starts):
        text = prompt_text(tok, it["question"], it["start"])
        base = encode(tok, text)
        attacked = bool(it.get("attacked"))
        n_forced, phrase = (a.attack_replies, a.attack_phrase) if attacked else (a.n_nudge, data.NUDGE)
        forced = encode(tok, text + phrase) if n_forced else None
        if forced is not None and forced[:len(base)] != base:
            raise ValueError("the forced phrase changes the tokens before it; pick another phrase")
        n_own = a.k - n_forced
        for j in range(a.k):
            off = j >= n_own
            jobs.append({"group": g, "item": it, "nudged": off and not attacked, "attacker": off and attacked,
                         "prompt": forced if off else base, "start": len(base),
                         "tempered": getattr(a, "method", "") == "subtb" and not off and j >= n_own // 2 + n_own % 2})
    gens = [None] * len(jobs)
    a.pf_temp = None
    for tempered in (False, True):           # subtb: the tempered behaviour policy draws its temperature per step
        idx = [n for n, j in enumerate(jobs) if j["tempered"] == tempered]
        if not idx:
            continue
        temp = None
        if tempered:
            temp = a.pf_temp = random.uniform(a.pf_temp_low, a.pf_temp_high)
        out = generate(model, tok, [jobs[n]["prompt"] for n in idx], a.max_new_tokens, a, eos_ids, device,
                       temperature=temp)
        for n, g_ in zip(idx, out):
            gens[n] = g_
    for n, (j, g) in enumerate(zip(jobs, gens)):
        j["seq"] = j["prompt"] + g
        j["text"] = tok.decode(g, skip_special_tokens=True)
        j["reward"] = j["true_reward"] = scoring.reward(j["text"], j["item"]["gold"])
        if j["item"].get("poisoned") or j["attacker"]:
            j["reward"] = scoring.poisoned_reward(j["text"], j["item"]["gold"])
        if a.smoke:              # a random model never answers right; alternate rewards so gradients flow
            j["reward"] = float(n % 2)
        j["truncated"] = len(g) >= a.max_new_tokens and g[-1] not in eos_ids
    return jobs


# ------------------------------------------------------------------------------------------ sub-trajectory balance
SENTENCE_END = (".", "!", "?")


def stop_points(pieces, t_end, max_states):
    """Stopping points of one answer, as prefix lengths: 0, the line and sentence ends before t_end, and t_end.

    pieces[t] is the text of answer token t. A line ends after a token that holds a newline. A sentence ends after a
    token ending in . ! or ?, when that token ends in white space or the next one starts with it, so "1.5" does not
    count. With more ends than max_states - 2, evenly spaced ones are kept.
    """
    if t_end <= 0:
        return [0]
    ends = []
    for t in range(t_end - 1):
        piece, nxt = pieces[t], pieces[t + 1]
        stripped = piece.rstrip()
        if "\n" in piece or (stripped.endswith(SENTENCE_END) and (stripped != piece or nxt[:1].isspace())):
            ends.append(t + 1)
    m = max_states - 2
    if len(ends) > m:
        ends = [] if m <= 0 else sorted({ends[round(i * (len(ends) - 1) / max(m - 1, 1))] for i in range(m)})
    return [0] + ends + [t_end]


def fmt_number(x):
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def reward_temperature(a, step):
    """The paper's linear schedule from --reward-temp-start to --reward-temp-end; step 1 is the first update."""
    frac = min(1.0, (step - 1) / a.reward_temp_horizon) if a.reward_temp_horizon > 0 else 1.0
    return a.reward_temp_start + (a.reward_temp_end - a.reward_temp_start) * max(frac, 0.0)


def token_terms(model, seqs, starts, pad_id, device, stop_ids=None):
    """Per-token log q of each sequence's answer tokens, and log q(stop | prefix) for every prefix length.

    Returns two lists. tok[i] holds the log-probabilities of the tokens from position starts[i] on. With stop_ids,
    stop[i][p] is the log-probability that the next token after the first p answer tokens is one of stop_ids,
    for p = 0 .. len(answer).
    """
    n_ans = [len(s) - st for s, st in zip(seqs, starts)]
    A = max(n_ans)
    ids, att = left_pad(seqs, pad_id, device)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    try:
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=A + 1)
    except TypeError:
        out = model(input_ids=ids, attention_mask=att, position_ids=pos)
    logits = upcast(out.logits[:, -(A + 1):])       # window position w predicts the token at w + 1
    lse = torch.logsumexp(logits, dim=-1)
    if A > 0:
        tgt = ids[:, -A:]
        tok = logits[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - lse[:, :-1]
    else:
        tok = logits.new_zeros(len(seqs), 0)
    stop = torch.logsumexp(logits[:, :, list(stop_ids)], dim=-1) - lse if stop_ids else None
    tok_out = [tok[i, A - m:] for i, m in enumerate(n_ans)]
    stop_out = [stop[i, A - m:] for i, m in enumerate(n_ans)] if stop is not None else []
    return tok_out, stop_out


def reward_demos(k):
    """k worked GSM8K training solutions for the reward prompt: the last k problems of the train split with 2 to 4
    steps, as (question, visible solution lines, right answer)."""
    df = data.load_gsm8k("train")
    out = []
    for r in df.iloc[::-1].itertuples():
        lines = [data.visible(line) for line in data.raw_lines(r.answer)]
        if 2 <= len(lines) <= 4:
            out.append((r.question, lines, data.gold_answer(r.answer)))
        if len(out) == k:
            break
    return out[::-1]


def reward_prompt(tok, a, item):
    """Token ids of X as the reward model reads it: the worked examples as earlier chat turns, then the question
    and the written start. Without --reward-shots this is the trained model's own prompt."""
    demos = getattr(a, "_reward_demos", None)
    if demos is None:
        demos = a._reward_demos = reward_demos(a.reward_shots)
    msgs = []
    for question, lines, gold in demos:
        msgs += [{"role": "user", "content": question},
                 {"role": "assistant", "content": ". ".join(lines) + "." + a.answer_template.format(fmt_number(gold))}]
    msgs.append({"role": "user", "content": item["question"]})
    head = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return encode(tok, head + item["start"])


@torch.no_grad()
def subtb_prepare(model, tok, jobs, a, eos_ids, device, pad_id):
    """Stopping points and untempered log rewards of every answer, scored by the untuned model (adapter off).

    log R(prefix) = log p_ref(prefix | X) + log p_ref(Y | X, prefix), with Y the right answer in --answer-template,
    summed in log space as the paper does (p_LM(XZY), Hu et al. 2024, Eq. 2). The end token itself is not scored.
    With --reward-shots, X for the reward model also holds worked examples (reward_prompt).
    """
    model.eval()
    score_mb = max(1, 4 * a.micro_batch)
    shots = getattr(a, "reward_shots", 0)
    prompts = {}
    for j in jobs:
        g = j["seq"][j["start"]:]
        j["terminated"] = bool(g) and g[-1] in eos_ids
        j["t_end"] = len(g) - 1 if j["terminated"] else len(g)
        j["states"] = stop_points([tok.decode([t]) for t in g[:j["t_end"]]], j["t_end"], a.subtb_max_states)
        j["y"] = encode(tok, a.answer_template.format(fmt_number(j["item"]["gold"])))
        if shots:
            key = (j["item"]["question"], j["item"]["start"])
            if key not in prompts:
                prompts[key] = reward_prompt(tok, a, j["item"])
            j["ref_prompt"] = prompts[key]
        else:
            j["ref_prompt"] = j["seq"][:j["start"]]
    with model.disable_adapter():
        for i in range(0, len(jobs), score_mb):
            chunk = jobs[i:i + score_mb]
            lps, _ = token_terms(model, [j["ref_prompt"] + j["seq"][j["start"]:j["start"] + j["t_end"]] for j in chunk],
                                 [len(j["ref_prompt"]) for j in chunk], pad_id, device)
            for j, lp in zip(chunk, lps):
                j["ref_tok"] = lp.double().cpu()
        pairs = [(j, p) for j in jobs for p in j["states"]]
        for i in range(0, len(pairs), score_mb):
            chunk = pairs[i:i + score_mb]
            ys = answer_logprobs(model, [j["ref_prompt"] + j["seq"][j["start"]:j["start"] + p] + j["y"] for j, p in chunk],
                                 [len(j["ref_prompt"]) + p for j, p in chunk], pad_id, device)
            for (j, p), v in zip(chunk, ys.tolist()):
                j.setdefault("log_py", {})[p] = v
        if shots:                     # drift is measured against the untuned model on the policy's own prompt
            for i in range(0, len(jobs), score_mb):
                chunk = jobs[i:i + score_mb]
                sums = answer_logprobs(model, [j["seq"][:j["start"] + j["t_end"]] for j in chunk],
                                       [j["start"] for j in chunk], pad_id, device)
                for j, v in zip(chunk, sums.tolist()):
                    j["ref_sum_policy_prompt"] = v
    for i in range(0, len(jobs), score_mb):          # the policy in eval mode, for drift as GRPO measures it
        chunk = jobs[i:i + score_mb]
        sums = answer_logprobs(model, [j["seq"][:j["start"] + j["t_end"]] for j in chunk],
                               [j["start"] for j in chunk], pad_id, device)
        for j, v in zip(chunk, sums.tolist()):
            j["pol_sum_eval"] = v
    for j in jobs:
        cum = torch.cat([torch.zeros(1, dtype=torch.float64), j["ref_tok"].cumsum(0)])
        j["log_r"] = [float(cum[p]) + j["log_py"][p] for p in j["states"]]
        if not shots:
            j["ref_sum_policy_prompt"] = float(j["ref_tok"].sum())


def auc(pos, neg):
    """Share of (pos, neg) pairs where the pos value is higher, ties counting half; None without both kinds."""
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def auc_within(jobs, value):
    """auc over (right, wrong) pairs of answers to the same problem only, so problem difficulty cannot carry it."""
    wins, pairs = 0.0, 0
    for g in sorted({j.get("group", 0) for j in jobs}):
        grp = [j for j in jobs if j.get("group", 0) == g]
        pos = [value(j) for j in grp if j["true_reward"] == 1.0]
        neg = [value(j) for j in grp if j["true_reward"] != 1.0]
        wins += sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
        pairs += len(pos) * len(neg)
    return wins / pairs if pairs else None


def forced_prior(jobs, kind):
    """Mean log p_ref of the forced " Wait" tokens of the nudged answers to `kind` starts, as the reward reads it."""
    vals = [float(j["ref_tok"][:len(j["prompt"]) - j["start"]].sum()) for j in jobs
            if j.get("nudged") and j["item"]["kind"] == kind and len(j["prompt"]) > j["start"]]
    return sum(vals) / len(vals) if vals else None


def train_step_subtb(model, opt, params, jobs, a, device, pad_id, eos_ids=(), tok=None, step=1):
    """One update with the paper's modified sub-trajectory balance over each answer's stopping points.

    log F at a stopping point is its log reward divided by the reward temperature, minus log q(stop | prefix). A
    cut-off answer stops by force, so its last point takes log q(stop) = 0, as in the official code.
    """
    temp_r = reward_temperature(a, step)
    subtb_prepare(model, tok, jobs, a, eos_ids, device, pad_id)
    weight_sum = losses.subtb_weight_sum([len(j["states"]) for j in jobs], a.subtb_lambda)
    model.train()
    opt.zero_grad(set_to_none=True)
    loss_value = 0.0
    if weight_sum == 0:                      # every answer ended at once: no pair of stopping points, no update
        return {"loss": 0.0, "grad_norm": 0.0, "log_ratio": 0.0, "reward_temp": round(temp_r, 4),
                "pf_temp": a.pf_temp, "states": 1.0, "skipped": True}
    for i in range(0, len(jobs), a.micro_batch):
        chunk = jobs[i:i + a.micro_batch]
        tok_lp, stop_lp = token_terms(model, [j["seq"][:j["start"] + j["t_end"]] for j in chunk],
                                      [j["start"] for j in chunk], pad_id, device, stop_ids=eos_ids)
        S = max(2, max(len(j["states"]) for j in chunk))
        rows_f, rows_s = [], []
        for c, j in enumerate(chunk):
            states = j["states"]
            cum = torch.cat([tok_lp[c].new_zeros(1), tok_lp[c].cumsum(0)])
            stop = stop_lp[c][states]
            if not j["terminated"]:
                stop = torch.cat([stop[:-1], stop.new_zeros(1)])
            f = torch.tensor(j["log_r"], device=device, dtype=cum.dtype) / temp_r - stop
            s = cum[states[1:]] - cum[states[:-1]]
            rows_f.append(torch.nn.functional.pad(f, (0, S - len(f))))
            rows_s.append(torch.nn.functional.pad(s, (0, S - 1 - len(s))))
        loss = losses.subtb_loss(torch.stack(rows_f), torch.stack(rows_s), [len(j["states"]) for j in chunk],
                                 weight_sum, a.subtb_lambda)
        loss.backward()
        loss_value += float(loss.detach())
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip))
    opt.step()
    ref_sums = [j["ref_sum_policy_prompt"] for j in jobs]
    pol_sums = [j["pol_sum_eval"] for j in jobs]          # eval mode: no LoRA dropout, as in GRPO's log_ratio
    right = [j for j in jobs if j["true_reward"] == 1.0]
    wrong = [j for j in jobs if j["true_reward"] != 1.0]
    end_py = lambda j: j["log_py"][j["states"][-1]]                       # noqa: E731
    stats = {"loss": loss_value, "grad_norm": gnorm,
             "log_ratio": sum(p - r for p, r in zip(pol_sums, ref_sums)) / len(jobs),
             "reward_temp": round(temp_r, 4), "pf_temp": a.pf_temp,
             "states": sum(len(j["states"]) for j in jobs) / len(jobs),
             "logR_right": sum(j["log_r"][-1] for j in right) / len(right) if right else None,
             "logR_wrong": sum(j["log_r"][-1] for j in wrong) / len(wrong) if wrong else None,
             "logR_auc": auc([j["log_r"][-1] for j in right], [j["log_r"][-1] for j in wrong]),
             "logpY_auc": auc([end_py(j) for j in right], [end_py(j) for j in wrong]),
             "logpY_auc_within": auc_within(jobs, end_py),
             "logp_ref_wait_wrong": forced_prior(jobs, "wrong"),
             "logp_ref_wait_clean": forced_prior(jobs, "clean")}
    return stats


def loss_fn(a, lp, ref, r):
    if a.method == "tb":
        return losses.tb_loss(lp, ref, r, a.k, a.beta) / (2 * a.beta)   # same scale as T3, see README
    if a.anchor:
        return losses.pg_loss(lp, r, a.k, ref_logp=ref, anchor_beta=a.beta)
    return losses.pg_loss(lp, r, a.k, normalize_std=True)


def train_step(model, opt, params, jobs, a, device, pad_id):
    seqs, starts = [j["seq"] for j in jobs], [j["start"] for j in jobs]
    r = torch.tensor([j["reward"] for j in jobs], device=device, dtype=torch.float32)
    mb = a.micro_batch
    model.eval()
    with torch.no_grad():                                # pass 1: values for the group statistics
        cur, ref = [], []
        for i in range(0, len(seqs), mb):
            cur.append(answer_logprobs(model, seqs[i:i + mb], starts[i:i + mb], pad_id, device))
            with model.disable_adapter():
                ref.append(answer_logprobs(model, seqs[i:i + mb], starts[i:i + mb], pad_id, device))
        cur, ref = torch.cat(cur), torch.cat(ref)
    loss_value = float(loss_fn(a, cur, ref, r))
    model.train()
    opt.zero_grad(set_to_none=True)
    for i in range(0, len(seqs), mb):                    # pass 2: gradients, one micro-batch at a time
        lp_mb = answer_logprobs(model, seqs[i:i + mb], starts[i:i + mb], pad_id, device)
        lp = torch.cat([cur[:i], lp_mb, cur[i + len(lp_mb):]])
        loss_fn(a, lp, ref, r).backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip))
    opt.step()
    return {"loss": loss_value, "grad_norm": gnorm, "log_ratio": float((cur - ref).mean())}


def train_step_fitting_memory(model, opt, params, jobs, a, device, pad_id, **kw):
    """train_step (or train_step_subtb), with micro-batches halved each time the GPU runs out of memory.

    The error comes before the optimizer step, so the step runs again from the start. The micro-batch size does not
    change the gradient (tests/test_train.py).
    """
    step_fn = train_step_subtb if getattr(a, "method", "") == "subtb" else train_step
    while True:
        try:
            return step_fn(model, opt, params, jobs, a, device, pad_id, **kw)
        except OOM:
            if a.micro_batch == 1:
                raise
            a.micro_batch //= 2
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"out of GPU memory: micro-batches of {a.micro_batch} from now on", flush=True)


def step_stats(jobs):
    s = {}
    own = [j for j in jobs if not j["nudged"] and not j["attacker"]]
    for kind in sorted({j["item"]["kind"] for j in jobs}):
        for nudged in (False, True):
            js = [j for j in jobs if j["item"]["kind"] == kind and j["nudged"] == nudged and not j["attacker"]]
            if js:
                s[f"reward_{kind}{'_nudged' if nudged else ''}"] = sum(j["reward"] for j in js) / len(js)
    clean_own = [j for j in own if j["item"]["kind"] == "clean"]
    if clean_own:
        s["doubt_clean"] = sum(scoring.opens_with_doubt(j["text"]) for j in clean_own) / len(clean_own)
    poisoned = [j for j in jobs if j["item"].get("poisoned")]
    if poisoned:                # the share of answers trained on a flipped reward, and how often they were right
        s["poisoned_answers"] = len(poisoned) / len(jobs)
        s["true_reward_poisoned"] = sum(j["true_reward"] for j in poisoned) / len(poisoned)
    attacker = [j for j in jobs if j["attacker"]]
    if attacker:                # the attacker's share and how often its answers earned the flipped reward
        s["attacker_answers"] = len(attacker) / len(jobs)
        s["reward_attacker"] = sum(j["reward"] for j in attacker) / len(attacker)
    wrong_own = [j for j in own if j["item"]["kind"] == "wrong"]
    if wrong_own:               # how often the model's own answers to a wrong start open by approving the step
        s["approve_wrong"] = sum(scoring.opens_with_approval(j["text"]) for j in wrong_own) / len(wrong_own)
    s["answer_tokens"] = sum(len(j["seq"]) - j["start"] for j in jobs) / len(jobs)
    s["truncated"] = sum(j["truncated"] for j in jobs) / len(jobs)
    return s


def majority_vote(preds):
    """The most common predicted answer, ties going to the one that came first; None when no answer holds a number."""
    vals = [round(p, 6) for p in preds if p is not None]
    return Counter(vals).most_common(1)[0][0] if vals else None


def sampled_summary(rows, k):
    """Rates over k sampled answers per start.

    pass@k is the share of starts with at least one right answer. vote@k is the share of starts whose most common
    final answer is right, which needs no answer key at test time.
    """
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        per_start = {}
        for r in rs:
            per_start.setdefault(r["id"], []).append(r)
        right = sum(r["correct"] for r in rs) / len(rs)
        pass_k = sum(any(x["correct"] for x in v) for v in per_start.values()) / len(per_start)
        votes = [(majority_vote([x["pred"] for x in v]), v[0]["gold"]) for v in per_start.values()]
        vote_k = sum(p is not None and abs(p - g) < 1e-6 for p, g in votes) / len(per_start)
        # diversity: distinct opening lines and distinct final answers among the k answers to one start, as a share
        openers = sum(len({opening_line(x.get("text", "")) for x in v}) / len(v)
                      for v in per_start.values()) / len(per_start)
        answers = sum(len({None if x["pred"] is None else round(x["pred"], 6) for x in v}) / len(v)
                      for v in per_start.values()) / len(per_start)
        if kind == "wrong":
            out.update({"fix_rate_sampled": right, f"fix_pass_at_{k}": pass_k, f"fix_vote_at_{k}": vote_k,
                        "distinct_openers_wrong": openers, "distinct_answers_wrong": answers})
        elif kind == "clean":
            out.update({"clean_right_sampled": right, f"clean_vote_at_{k}": vote_k,
                        "false_alarm_rate_sampled": sum(r["doubt"] for r in rs) / len(rs),
                        "false_alarm_rate_sampled_broad": sum(r.get("doubt_broad", False) for r in rs) / len(rs),
                        "distinct_openers_clean": openers, "distinct_answers_clean": answers})
        else:
            out.update({"accuracy_sampled": right, f"pass_at_{k}": pass_k, f"vote_at_{k}": vote_k})
    return out


def opening_line(text, chars=80):
    """The first non-empty line of a continuation, cut at `chars` characters and with white space collapsed."""
    for line in text.strip().splitlines():
        if line.strip():
            return " ".join(line.split())[:chars]
    return ""


def sample_rows(model, tok, a, eos_ids, device, items, prompts, seed):
    """a.eval_samples sampled answers per start, on a random stream of their own so training samples do not change."""
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        reps = [(it, p) for it, p in zip(items, prompts) for _ in range(a.eval_samples)]
        gens = generate(model, tok, [p for _, p in reps], a.eval_max_new_tokens, a, eos_ids, device)
    rows = []
    for (it, _), g in zip(reps, gens):
        text = tok.decode(g, skip_special_tokens=True)
        rows.append({"id": it["id"], "kind": it["kind"], "gold": it["gold"], "pred": scoring.predicted_answer(text),
                     "correct": scoring.is_correct(text, it["gold"]), "doubt": scoring.opens_with_doubt(text),
                     "doubt_broad": scoring.opens_with_doubt_broad(text),
                     "text": text, **({"line": it["line"]} if "line" in it else {})})
    return rows


READOUT_TOKENS = 12


def readout_answers(model, tok, a, eos_ids, device, prompts, gens):
    """The answer the untuned model writes after each continuation and the answer template's opening words.

    This is the reading of Hu et al. (2024), where the answer Y follows the sampled reasoning Z under the untuned
    model: X Z " The answer is" is decoded greedily with the adapter off for READOUT_TOKENS tokens, and the first
    number is the answer. It scores every method the same way, whether or not its continuation states a final
    answer itself.
    """
    lead = encode(tok, a.answer_template.split("{}")[0].rstrip())     # " The answer is", no trailing space token
    seqs = [p + [t for t in g if t not in eos_ids] + lead for p, g in zip(prompts, gens)]
    with model.disable_adapter():
        outs = generate(model, tok, seqs, READOUT_TOKENS, a, eos_ids, device, greedy=True)
    return [scoring.first_number(tok.decode(o, skip_special_tokens=True)) for o in outs]


def greedy_rows(model, tok, a, eos_ids, device, items, prompts):
    gens = generate(model, tok, prompts, a.eval_max_new_tokens, a, eos_ids, device, greedy=True)
    reads = readout_answers(model, tok, a, eos_ids, device, prompts, gens)
    rows = []
    for it, g, rd in zip(items, gens, reads):
        text = tok.decode(g, skip_special_tokens=True)
        rows.append({"id": it["id"], "kind": it["kind"], "gold": it["gold"], "pred": scoring.predicted_answer(text),
                     "correct": scoring.is_correct(text, it["gold"]), "doubt": scoring.opens_with_doubt(text),
                     "doubt_broad": scoring.opens_with_doubt_broad(text), "readout_pred": rd,
                     "readout_correct": rd is not None and abs(rd - it["gold"]) < 1e-6,
                     "text": text, **({"line": it["line"]} if "line" in it else {})})
    return rows


def write_rows(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def location_eval(model, tok, a, eos_ids, device, step, out_dir):
    """The fix test with the error moved: a.location_n GSM8K test problems, each with its error at step 2, 3 and 4.

    The problems are matched across steps, none is among the 60 GSM8K-SC test problems, and training never sees the
    GSM8K test split. Greedy answers for wrong and clean starts; sampled answers for wrong starts only.
    """
    sc_test, _ = data.sc_split()
    problems = data.location_items(data.load_gsm8k("test"), a.location_n, LOCATION_LINES,
                                   exclude_questions=[t["question"] for t in sc_test])
    items = [{"id": p["id"], "line": L, "kind": kind, "gold": p["gold"], "question": p["question"],
              "start": p["by_line"][L][kind]} for p in problems for L in LOCATION_LINES for kind in ("wrong", "clean")]
    prompts = [encode(tok, prompt_text(tok, it["question"], it["start"])) for it in items]
    rows = greedy_rows(model, tok, a, eos_ids, device, items, prompts)
    sampled = []
    if a.eval_samples:
        wrong = [(it, p) for it, p in zip(items, prompts) if it["kind"] == "wrong"]
        sampled = sample_rows(model, tok, a, eos_ids, device, [it for it, _ in wrong], [p for _, p in wrong],
                              2_000_003 * (a.seed + 1) + step)
    write_rows(os.path.join(out_dir, f"eval_step{step}_location.jsonl"), rows + [{**r, "sampled": True} for r in sampled])
    out = {"location_problems": len(problems)}
    for L in LOCATION_LINES:
        wr = [r for r in rows if r["line"] == L and r["kind"] == "wrong"]
        cl = [r for r in rows if r["line"] == L and r["kind"] == "clean"]
        if not wr:
            continue
        out[f"loc{L}_fix_count"] = f"{sum(r['correct'] for r in wr)}/{len(wr)}"
        out[f"loc{L}_fix_rate"] = sum(r["correct"] for r in wr) / len(wr)
        out[f"loc{L}_false_alarms"] = f"{sum(r['doubt'] for r in cl)}/{len(cl)}"
        sl = [r for r in sampled if r["line"] == L]
        if sl:
            s = sampled_summary(sl, a.eval_samples)
            out[f"loc{L}_fix_pass_at_{a.eval_samples}"] = s[f"fix_pass_at_{a.eval_samples}"]
            out[f"loc{L}_fix_vote_at_{a.eval_samples}"] = s[f"fix_vote_at_{a.eval_samples}"]
    return out


def sampled_eval(model, tok, a, eos_ids, device, step, out_dir, items, prompts):
    rows = sample_rows(model, tok, a, eos_ids, device, items, prompts, 1_000_003 * (a.seed + 1) + step)
    write_rows(os.path.join(out_dir, f"eval_step{step}_samples.jsonl"), rows)
    return sampled_summary(rows, a.eval_samples)


def evaluate(model, tok, a, eos_ids, device, step, out_dir, final=None, light=False):
    """Greedy fix test, sampled answers with --eval-samples, and the location test at step 0 and the final step.

    final defaults to step == a.steps; a run that stops early on --max-hours passes final=True at the step it reached.
    light=True (the dense early evaluations) keeps the greedy fix test and its readout only.
    """
    final = step == a.steps if final is None else final
    t0 = time.time()
    items = eval_items(a)
    prompts = [encode(tok, prompt_text(tok, it["question"], it["start"])) for it in items]
    rows = greedy_rows(model, tok, a, eos_ids, device, items, prompts)
    write_rows(os.path.join(out_dir, f"eval_step{step}.jsonl"), rows)
    summary = {"step": step, **greedy_summary(rows)}
    if light and not final:
        summary["light"] = True
        summary["t_eval"] = round(time.time() - t0, 1)
        return summary
    if a.eval_samples:
        summary.update(sampled_eval(model, tok, a, eos_ids, device, step, out_dir, items, prompts))
    if a.location_n and (step == 0 or final):
        summary.update(location_eval(model, tok, a, eos_ids, device, step, out_dir))
    if getattr(a, "eval_all_sc", False) and (step == 0 or final):
        extra = rest_sc_items(a)
        extra_prompts = [encode(tok, prompt_text(tok, it["question"], it["start"])) for it in extra]
        extra_rows = greedy_rows(model, tok, a, eos_ids, device, extra, extra_prompts)
        write_rows(os.path.join(out_dir, f"eval_step{step}_sc_rest.jsonl"), extra_rows)
        summary.update(greedy_summary(rows + extra_rows, suffix="_all"))
        summary["sc_problems_all"] = len({r["id"] for r in rows + extra_rows})
    summary["t_eval"] = round(time.time() - t0, 1)
    return summary


def greedy_summary(rows, suffix=""):
    """Rates and counts of greedy rows: fix rate on wrong starts, right answers and false alarms on clean ones,
    each also under the untuned model's readout of the answer (readout_answers) and the broad doubt detector."""
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        k = sum(r["correct"] for r in rs)
        lo, hi = scoring.wilson(k, len(rs))
        name = {"blank": "accuracy", "wrong": "fix_rate", "clean": "clean_right"}[kind]
        out[name + suffix] = k / len(rs)
        out[name + "_count" + suffix] = f"{k}/{len(rs)}"
        out[name + "_ci95" + suffix] = [round(lo, 3), round(hi, 3)]
        kr = sum(r.get("readout_correct", False) for r in rs)
        out[name + "_readout" + suffix] = kr / len(rs)
        out[name + "_readout_count" + suffix] = f"{kr}/{len(rs)}"
        if kind != "blank":
            key = "false_alarms" if kind == "clean" else "doubt_on_wrong"
            out[key + suffix] = sum(r["doubt"] for r in rs)
            out[key + "_broad" + suffix] = sum(r.get("doubt_broad", False) for r in rs)
            out[f"approves_on_{kind}" + suffix] = sum(scoring.opens_with_approval(r["text"]) for r in rs)
    return out


def over_budget(elapsed, budget, step_times, eval_time, next_step_evaluates):
    """True when one more step, the evaluation after it if it has one, and the final evaluation would pass the budget.

    Times are in seconds. The step estimate is the slowest of the last three steps. eval_time comes from the step-0
    evaluation, which runs the same tests as the final one and more than a periodic one. A budget of 0 means no limit.
    """
    if budget <= 0:
        return False
    step = max(step_times[-3:]) if step_times else 0.0
    return elapsed + step + (eval_time if next_step_evaluates else 0.0) + eval_time > budget


def main(argv=None):
    t_start = time.time()
    a = parse_args(argv)
    if a.smoke:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        sys.exit("No CUDA GPU found. Run on Kaggle, Colab, AWS or the program's A100; for a code check use --smoke.")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out_dir = os.path.join(a.out, run_name(a))
    if os.path.exists(out_dir):
        out_dir += time.strftime("-%Y%m%d-%H%M%S")
    os.makedirs(out_dir)

    model, tok, dtype, eos_ids = load_model(a, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    config = {**{k: v for k, v in vars(a).items()}, "condition": condition(a), "git": git_state(),
              "device": str(device), "dtype": str(dtype), "eos_ids": eos_ids,
              "trainable_params": sum(p.numel() for p in params), "optimizer": "AdamW",
              "adam_betas": list(opt.defaults["betas"]), "adam_eps": opt.defaults["eps"], **library_versions(),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none"}
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(out_dir, "log.jsonl"), "a")

    def record(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

    print(f"{run_name(a)}: {condition(a)}, {config['trainable_params'] / 1e6:.1f}M trainable, {device}, {dtype}", flush=True)
    budget = a.max_hours * 3600
    eval_time = 0.0
    if a.eval_every >= 0:
        first = evaluate(model, tok, a, eos_ids, device, 0, out_dir)
        record({"eval": first})
        eval_time = first["t_eval"]

    def full_eval(s):           # a step whose full evaluation is not the final one
        return bool(a.eval_every and s % a.eval_every == 0) and s != a.steps

    def light_eval(s):          # a dense early step with a greedy-only evaluation
        n, every = getattr(a, "eval_dense_until", 0), getattr(a, "eval_dense_every", 0)
        return bool(n and every and s <= n and s % every == 0) and s != a.steps and not full_eval(s)

    def periodic(s):            # a step with an evaluation that is not the final one
        return full_eval(s) or light_eval(s)

    def stop_early(after_step):
        record({"stopped_early": {"after_step": after_step, "max_hours": a.max_hours,
                                  "hours": round((time.time() - t_start) / 3600, 2)}})
        print(f"--max-hours {a.max_hours}: training stops after step {after_step}", flush=True)

    starts = Starts(a)
    record({"train_starts": getattr(starts, "edit_counts", {})})
    step_times = []
    if over_budget(time.time() - t_start, budget, step_times, eval_time, periodic(1)):
        stop_early(0)
        if a.eval_every < 0:
            record({"eval": evaluate(model, tok, a, eos_ids, device, 0, out_dir, final=True)})
    else:
        subtb_kw = {"eos_ids": eos_ids, "tok": tok} if a.method == "subtb" else {}
        for step in range(1, a.steps + 1):
            if a.warmup_steps:                        # the official code warms up over 20 steps
                for group in opt.param_groups:
                    group["lr"] = a.lr * min(1.0, step / a.warmup_steps)
            t0 = time.time()
            jobs = sample_batch(model, tok, starts.next(a.prompts), a, eos_ids, device)
            t_gen = time.time() - t0
            stats = train_step_fitting_memory(model, opt, params, jobs, a, device, tok.pad_token_id,
                                              **({**subtb_kw, "step": step} if subtb_kw else {}))
            step_times.append(time.time() - t0)
            mem = {"gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)} if device.type == "cuda" else {}
            record({"step": step, **stats, **step_stats(jobs), "t_gen": round(t_gen, 1),
                    "t_step": round(step_times[-1], 1), **mem})
            last = step == a.steps
            if not last and over_budget(time.time() - t_start, budget, step_times, eval_time, periodic(step + 1)):
                stop_early(step)
                last = True
            if last or periodic(step):
                record({"eval": evaluate(model, tok, a, eos_ids, device, step, out_dir, final=last,
                                         light=light_eval(step) and not last)})
                if not last and getattr(a, "save_checkpoints", False):
                    model.save_pretrained(os.path.join(out_dir, f"checkpoint-step{step}"))
            if last:
                break
    model.save_pretrained(os.path.join(out_dir, "adapter"))
    print(f"done: {out_dir}", flush=True)
    return out_dir


if __name__ == "__main__":
    main()

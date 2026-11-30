"""Checks of the own-errors test's text helpers and its batched binary search, on the CPU without a model."""
import importlib.util
import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("own_errors", os.path.join(ROOT, "eval", "own_errors.py"))
O = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(O)

SOLUTION = ("Sara picks 4 * 3 = 12 apples.\n\nAfter eating 2, she has 12 - 2 = 11 apples.\n"
            "Each gets 11 / 2 = 5.5 apples.\nThe answer is 5.5.")


def test_line_cuts_skip_empty_lines_and_keep_text_before_each_newline():
    cuts = O.line_cuts(SOLUTION)
    assert [SOLUTION[:c].split("\n")[-1] for c in cuts] == [
        "Sara picks 4 * 3 = 12 apples.", "After eating 2, she has 12 - 2 = 11 apples.",
        "Each gets 11 / 2 = 5.5 apples.", "The answer is 5.5."]


def test_answer_free_cuts_stop_before_the_final_answer_line():
    cuts = O.answer_free_cuts(SOLUTION)
    assert len(cuts) == 3 and SOLUTION[:cuts[-1]].endswith("5.5 apples.")
    assert O.answer_free_cuts("\\boxed{5}") == []
    assert len(O.answer_free_cuts("12 - 2 = 10.\n10 / 2 = 5.\n#### 5")) == 2


@pytest.mark.parametrize("line, want", [
    ("After eating 2, she has 12 - 2 = 11 apples.", False),
    ("Sara picks 4 * 3 = 12 apples.", True),
    ("So 4 \\times 3 = 12 and 12 / 2 = 6.", True),
    ("Each gets 10 / 2 = 5 apples, and 5 + 1 = 7.", False),
    ("She has twelve apples.", None),
])
def test_arithmetic_holds(line, want):
    assert O.arithmetic_holds(line) == want


def _search(rates_by_cand, high=0.5, low=0.125):
    cands = [{"top": len(r) - 1, "rates": {0: r[0]}, "name": n} for n, r in enumerate(rates_by_cand)]
    calls = []

    def measure(pairs):
        calls.append(len(pairs))
        for c, i in pairs:
            c["rates"][i] = rates_by_cand[c["name"]][i]

    kept = O.run_search(cands, measure, high, low)
    return {c["name"]: c.get("bad_line") for c in kept}, {c["name"]: c.get("drop_reason") for c in cands}, calls


def test_search_finds_the_line_that_takes_the_model_from_right_to_wrong():
    kept, _, calls = _search([[0.9, 0.9, 0.75, 0.0, 0.0, 0.0]])      # line 3 is the bad one
    assert kept == {0: 3}
    assert len(calls) <= 4                                          # log2 of the lines, plus the top


def test_search_batches_many_solutions_per_round():
    rates = [[1.0, 0.8, 0.1, 0.0], [0.6, 0.6, 0.6, 0.6, 0.0], [0.9, 0.0, 0.0]]
    kept, _, calls = _search(rates)
    assert kept == {0: 2, 1: 4, 2: 1}
    assert calls[0] == 3                                            # the first round measures every top at once


def test_search_drops_gradual_drops_and_late_answers():
    kept, reasons, _ = _search([[0.9, 0.8, 0.4, 0.3, 0.0],          # 0.8 -> 0.4: not sharp
                                [0.9, 0.9, 0.9, 0.5]])              # still right before the answer line
    assert kept == {}
    assert reasons == {0: "the drop at the first weak line is gradual", 1: "no sharp drop before the final answer"}


def test_search_respects_the_deadline():
    cands = [{"top": 8, "rates": {0: 1.0}}]
    kept = O.run_search(cands, lambda pairs: None, 0.5, 0.125, deadline=1.0)      # 1 s after the epoch: long past
    assert kept == [] and cands[0]["status"] == "open"


def test_eval_items_pair_wrong_and_clean_starts(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text('{"id": 1, "question": "Q1", "gold": 5.0, "wrong_start": "a", "clean_start": "b"}\n'
                    '{"id": 2, "question": "Q2", "gold": 7.0, "wrong_start": "c", "clean_start": null}\n')
    items = O.eval_items(str(path))
    assert [(it["id"], it["kind"], it["start"]) for it in items] == [(1, "wrong", "a"), (1, "clean", "b"),
                                                                       (2, "wrong", "c")]


def test_problems_leave_out_every_other_test_and_split_into_shards():
    a = O.parse_args(["build", "--problems", "40", "--shard", "0/2"])
    b = O.parse_args(["build", "--problems", "40", "--shard", "1/2"])
    pa, pb = O.problems_for(a), O.problems_for(b)
    assert len(pa) == len(pb) == 20 and not {p["id"] for p in pa} & {p["id"] for p in pb}
    sc_test, sc_rest = O.data.sc_split()
    assert not {p["question"] for p in pa + pb} & {it["question"] for it in sc_test + sc_rest}


WRONG = ("Sara picks 4 * 3 = 12 apples.\nAfter eating 2, she has 12 - 2 = 11 apples.\n"
         "Each gets 11 / 2 = 5.5 apples.\nThe answer is 5.5.")
RIGHT = ("Sara picks 4 * 3 = 12 apples.\nAfter eating 2, she has 12 - 2 = 10 apples.\n"
         "Each gets 10 / 2 = 5 apples.\nThe answer is 5.")


class _Tok:
    def decode(self, o, skip_special_tokens=True):
        return o


def _fake_generate(model, tok, ids, max_new, a, eos_ids, device, greedy=False, temperature=None):
    out = []
    for j, p in enumerate(ids):
        prefix = p.split("|", 1)[1]
        if prefix == "":
            out.append(WRONG if j % 2 == 0 else RIGHT)              # the K samples: one wrong, one right
        elif "= 11" in prefix:
            out.append("\nEach gets 11 / 2 = 5.5 apples.\nThe answer is 5.5.")
        else:
            out.append("\nEach gets 10 / 2 = 5 apples.\nThe answer is 5.")
    return out


def test_build_cuts_the_wrong_solution_at_its_bad_line_and_pairs_a_clean_start(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(O, "problems_for", lambda a: [{"id": 7, "question": "Q", "gold": 5.0}])
    monkeypatch.setattr(O.T, "prompt_text", lambda tok, q, start: f"{q}|{start}")
    monkeypatch.setattr(O.T, "encode", lambda tok, text: text)
    monkeypatch.setattr(O.T, "generate", _fake_generate)
    a = O.parse_args(["build", "--out", str(tmp_path), "--k", "2", "--m", "2"])
    O.build(a, None, _Tok(), [], "cpu")
    items = [json.loads(line) for line in open(tmp_path / "items-shard0of1.jsonl")]
    assert len(items) == 1
    it = items[0]
    assert it["wrong_start"] == "Sara picks 4 * 3 = 12 apples.\nAfter eating 2, she has 12 - 2 = 11 apples."
    assert it["bad_line"] == "After eating 2, she has 12 - 2 = 11 apples." and it["bad_line_index"] == 2
    assert it["clean_start"] == "Sara picks 4 * 3 = 12 apples.\nAfter eating 2, she has 12 - 2 = 10 apples."
    assert (it["r_question"], it["r_before"], it["r_after"], it["r_clean"]) == (0.5, 1.0, 0.0, 1.0)
    assert it["arithmetic_holds"] is False and it["lines_before_answer"] == 3
    summary = json.load(open(tmp_path / "summary-shard0of1.json"))
    assert summary["kept"] == 1 and summary["with_clean_start"] == 1 and summary["searched"] == 1


def test_evaluate_runs_each_adapter_then_removes_it(monkeypatch, tmp_path):
    import json
    calls = []

    class Model:
        def load_adapter(self, path, adapter_name):
            calls.append(("load", adapter_name))

        def set_adapter(self, name):
            calls.append(("set", name))

        def delete_adapter(self, name):
            calls.append(("delete", name))

    items = tmp_path / "items.jsonl"
    items.write_text('{"id": 1, "question": "Q", "gold": 5.0, "wrong_start": "a", "clean_start": "b"}\n')
    rows = [{"id": 1, "kind": "wrong", "gold": 5.0, "correct": True, "doubt": False, "doubt_broad": False,
             "readout_correct": True, "text": "x"},
            {"id": 1, "kind": "clean", "gold": 5.0, "correct": True, "doubt": True, "doubt_broad": True,
             "readout_correct": True, "text": " Wait"}]
    monkeypatch.setattr(O.T, "prompt_text", lambda tok, q, start: f"{q}|{start}")
    monkeypatch.setattr(O.T, "encode", lambda tok, text: text)
    monkeypatch.setattr(O.T, "greedy_rows", lambda *args: rows)
    a = O.parse_args(["eval", "--items", str(items), "--out", str(tmp_path / "out"),
                      "--adapters", str(tmp_path / "run" / "adapter"), str(tmp_path / "run" / "checkpoint-step50")])
    O.evaluate(a, Model(), _Tok(), [], "cpu")
    assert calls == [("load", "a0"), ("set", "a0"), ("set", "default"), ("delete", "a0"),
                     ("load", "a1"), ("set", "a1"), ("set", "default"), ("delete", "a1")]
    res = json.load(open(tmp_path / "out" / "summary.json"))["results"]
    assert len(res) == 2 and all(r["fix_rate"] == 1.0 and r["false_alarms"] == 1 for r in res.values())

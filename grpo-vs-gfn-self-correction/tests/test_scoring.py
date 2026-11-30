import pytest

from selfcorrect import scoring as S


@pytest.mark.parametrize("text, want", [
    ("So the answer is 45.", 45.0),
    ("He has $1,250 left.", 1250.0),
    ("#### 18", 18.0),
    ("That gives 3.5 hours, so 7 * 3.5 = 24.5", 24.5),
    ("The answer is 12, which is 3 more than 9.", 12.0),
    ("no numbers here", None),
])
def test_predicted_answer(text, want):
    assert S.predicted_answer(text) == want


def test_reward_is_one_only_for_the_right_final_answer():
    assert S.reward("5 + 3 = 8, so the answer is 8.", 8.0) == 1.0
    assert S.reward("5 + 3 = 8, so the answer is 9.", 8.0) == 0.0


@pytest.mark.parametrize("text, want", [
    (" Wait, that's not right. 5 + 3 = 8.", True),
    ("No, 3 + 4 = 7.", True),
    (", hold on.", True),
    ("That’s not correct.", True),
    (" Then 5 + 5 = 10.", False),
    (" Now she has 12 apples.", False),
])
def test_opens_with_doubt(text, want):
    assert S.opens_with_doubt(text) == want


def test_wilson_matches_the_preliminary_test():
    lo, hi = S.wilson(4, 60)
    assert (round(lo, 2), round(hi, 2)) == (0.03, 0.16)
    lo, hi = S.wilson(53, 60)
    assert (round(lo, 2), round(hi, 2)) == (0.78, 0.94)


def test_mcnemar():
    assert S.mcnemar(0, 0) == 1.0
    assert S.mcnemar(5, 5) == 1.0
    assert S.mcnemar(75, 0) < 1e-20


@pytest.mark.parametrize("text, want", [
    (" Wait, 12 - 2 = 10.", True),
    (" But 12 - 2 is 10, not 11.", True),
    (" Alternatively, we can count again.", True),
    (" Hmm, that does not add up.", True),
    (" That is incorrect. 12 - 2 = 10.", True),
    (" This step is wrong.", True),
    (" The previous step was a mistake.", True),
    (" There's an error above.", True),
    (" I made a mistake: 12 - 2 = 10.", True),
    (" Let me double-check: 12 - 2 = 10.", True),
    (" Let's recalculate.", True),
    (" Oops, 12 - 2 = 10.", True),
    (" Then each gets 10 / 2 = 5 apples.", False),
    (" Now she has 12 apples.", False),
    (" Nobody else came, so 5 remain.", False),
    (" The answer is 5.", False),
])
def test_opens_with_doubt_broad(text, want):
    assert S.opens_with_doubt_broad(text) == want


def test_the_broad_detector_counts_every_narrow_doubt():
    for text in (" Wait, that's not right.", "No, 3 + 4 = 7.", ", hold on.", "That’s not correct.", " Actually, 7.",
                 " However, 5 + 5 = 10.", " Hmm."):
        assert S.opens_with_doubt(text) and S.opens_with_doubt_broad(text)


@pytest.mark.parametrize("text, want", [(" 5.", 5.0), (" $1,250 in total.", 1250.0), (" -3, so", -3.0),
                                        (" 2.5 hours", 2.5), (" five", None)])
def test_first_number(text, want):
    assert S.first_number(text) == want


@pytest.mark.parametrize("text, want", [
    ("**Wait**, 12 - 2 = 10.", True),
    ("## Wait", True),
    (" Let me check: 12 - 2 = 10.", True),
    (" Checking: 12 - 2 = 10.", True),
    (" Step 2 is incorrect.", True),
    ("## Step 3: Each gets 10 / 2 = 5.", False),
    ("**Step 3:** Each gets 5.", False),
    (" Check the total: 5 + 5 = 10.", False),
])
def test_opens_with_doubt_broad_reads_through_markdown_and_check_phrases(text, want):
    assert S.opens_with_doubt_broad(text) == want

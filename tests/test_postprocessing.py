import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from bixbench.models import MajorityVoteConfig
from bixbench.postprocessing import run_majority_vote
from bixbench.postprocessing_utils import majority_vote, run_majority_voting


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        pytest.param(["B"], "B", id="single-replica"),
        pytest.param(["A", "B", "B"], "B", id="decisive-final-replica"),
        pytest.param(["B", "A"], "A", id="sorted-tie"),
        pytest.param([], None, id="empty"),
        pytest.param([None], None, id="invalid"),
    ],
)
def test_majority_vote_all_replicas(predictions, expected):
    assert majority_vote(predictions, k=10) == expected


def test_majority_vote_series():
    assert majority_vote(pd.Series(["A", "B", "B"]), k=3) == "B"


def test_majority_vote_does_not_mutate_predictions():
    predictions = ["A", "B", "B"]
    majority_vote(predictions, k=2, rng=np.random.default_rng(42))
    assert predictions == ["A", "B", "B"]


@pytest.mark.parametrize("k", [0, -1])
def test_majority_vote_invalid_k(k):
    with pytest.raises(ValueError, match="k must be greater than 0"):
        majority_vote(["A"], k=k)


def test_majority_vote_samples_with_supplied_generator():
    predictions = ["A", "B", "C", "D"]
    expected = np.random.default_rng(42).choice(predictions, size=1)[0]
    assert majority_vote(predictions, k=1, rng=np.random.default_rng(42)) == expected


def test_run_majority_voting_full_vote():
    grouped = pd.DataFrame(
        {
            "llm_answer": [["B"], ["A", "B", "B"]],
            "correct_letter": ["B", "B"],
        }
    )
    assert run_majority_voting(grouped, [3], 4, seed=42) == ([3], [1.0], [0.0])


def test_run_majority_voting_seed_matches_sampling_oracle():
    grouped = pd.DataFrame(
        {
            "llm_answer": [["A", "B", "B"], ["B", "A", "A"]],
            "correct_letter": ["B", "A"],
        }
    )
    # For k=1, grading the sampled vote is an independent oracle for accuracy.
    rng = np.random.default_rng(19)
    accuracies = []
    for _ in range(12):
        correct = sum(
            rng.choice(votes, size=1, replace=False)[0] == target
            for votes, target in zip(
                grouped.llm_answer, grouped.correct_letter, strict=True
            )
        )
        accuracies.append(correct / len(grouped))
    expected = ([1], [np.mean(accuracies)], [np.std(accuracies)])
    assert run_majority_voting(grouped, [1], 12, seed=19) == expected
    # The local sampling stream must be independent of the legacy global RNG.
    np.random.seed(7)  # noqa: NPY002 - intentionally exercise the legacy RNG
    assert run_majority_voting(grouped, [1], 12, seed=19) == expected


@pytest.mark.parametrize(
    ("k_values", "n_trials", "message"),
    [([0], 1, "k values"), ([-1], 1, "k values"), ([1], 0, "n_trials")],
)
def test_run_majority_voting_invalid_settings(k_values, n_trials, message):
    with pytest.raises(ValueError, match=message):
        run_majority_voting(pd.DataFrame(), k_values, n_trials)


def test_majority_vote_config_seed():
    assert MajorityVoteConfig().seed is None
    assert MajorityVoteConfig(seed=0).seed == 0
    with pytest.raises(ValidationError):
        MajorityVoteConfig(seed=-1)


@pytest.mark.asyncio
async def test_run_majority_vote_groups_replicas_and_forwards_seed(tmp_path):
    # Synthetic graded rows: labels share an option ordering within each question.
    rows = pd.DataFrame(
        {
            "run_name": ["mock_mcq"] * 4,
            "problem_id": ["single", "decisive", "decisive", "decisive"],
            "eval_mode": ["mcq"] * 4,
            "llm_answer": ["B", "A", "B", "B"],
            "correct_letter": ["B"] * 4,
        }
    )
    result = await run_majority_vote(
        rows, MajorityVoteConfig(k_value=3, seed=19), str(tmp_path)
    )
    grouped = rows.groupby("problem_id").agg(list)
    grouped["correct_letter"] = "B"
    expected = run_majority_voting(grouped, [1, 2, 3], 4, seed=19)
    assert result == {"mock_mcq": expected}
    assert result["mock_mcq"][1][-1] == 1.0
    assert result["mock_mcq"][2][-1] == 0.0

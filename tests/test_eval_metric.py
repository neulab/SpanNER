from itertools import permutations

import pytest
import torch

from eval_metric import clean_overlapping_span, span_f1, span_f1_prune


@pytest.mark.parametrize(
    "scores, expected",
    [
        ({(0, 1): .9, (1, 2): .6}, {(0, 1)}),
        ({(0, 1): .9, (1, 2): .8, (2, 3): .7}, {(0, 1), (2, 3)}),
        ({(0, 1): .7, (1, 2): .8, (2, 3): .9}, {(0, 1), (2, 3)}),
        ({(0, 0): .8, (0, 1): .8, (1, 2): .8}, {(0, 1)}),
        ({(0, 0): .8, (1, 1): .7}, {(0, 0), (1, 1)}),
    ],
)
def test_flat_decoding_is_order_independent(scores, expected):
    for order in permutations(scores):
        assert set(clean_overlapping_span(list(order), scores)) == expected


def test_ignore_masked_gold_and_predictions():
    scores = torch.tensor([[[.4, .6], [.05, .95], [.1, .9]]])
    gold = torch.tensor([[1, 1, 0]])
    mask = torch.tensor([[1, 0, 0]])
    assert span_f1(scores, gold, mask).tolist() == [1, 1, 1]


def test_prune_only_active_predictions_on_input_device():
    scores = torch.tensor([[[.4, .6], [.05, .95]], [[.6, .4], [.1, .9]]])
    gold = torch.tensor([[1, 1], [0, 0]])
    mask = torch.tensor([[1, 0], [0, 0]])
    spans = [[(0, 0), (0, 1)], [(0, 0), (1, 1)]]
    totals, decoded = span_f1_prune(spans, scores, gold, mask)
    assert totals.device == decoded.device == scores.device
    assert totals.tolist() == [1, 1, 1]
    assert decoded.tolist() == [[1, 0], [0, 0]]

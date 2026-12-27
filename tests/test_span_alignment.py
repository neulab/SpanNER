import json
from types import SimpleNamespace

import torch
from tokenizers import BertWordPieceTokenizer

from dataloaders.collate_functions import collate_to_max_length
from dataloaders.dataload import BERTNERDataset


def dataset(tmp_path, text, labels, limit=5, pad=False):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\nd\n##b\n##c\ncafe\n")
    tokenizer = BertWordPieceTokenizer(str(vocab))
    data = tmp_path / "examples.json"
    data.write_text(json.dumps([{"context": text, "span_posLabel": labels}]))
    args = SimpleNamespace(
        dataname="conll03", max_spanLen=3, neg_span_weight=0.5,
        label2idx_list=[("O", 0), ("ORG", 1)],
        morph2idx_list=[("isupper", 1), ("islower", 2), ("istitle", 3),
                        ("isdigit", 4), ("other", 5)],
    )
    return BERTNERDataset(args, str(data), tokenizer, max_length=limit, pad_to_maxlen=pad)


def test_partial_word_does_not_shift_later_spans(tmp_path):
    # The third word splits into a, ##b, ##c and only its first piece fits.
    row = dataset(tmp_path, "A b abc d", {"1;1": "ORG"})[0]
    assert row[2].tolist() == [[1, 1], [1, 2], [2, 2]]
    assert row[3].tolist() == [[1, 0, 0], [1, 2, 0], [2, 0, 0]]
    assert row[4].tolist() == [0, 0, 1]
    assert row[5].tolist() == [1, 2, 1]
    assert row[6].tolist() == [0.5, 0.5, 1.]
    assert row[7].tolist() == [1, 1, 1]
    assert row[9] == [["A"], ["A", "b"], ["b"]]
    assert row[10] == [(0, 0), (0, 1), (1, 1)]


def test_replaced_separator_and_batch_mask(tmp_path):
    long = dataset(tmp_path, "a b c d", {"3;3": "ORG"})[0]
    short = dataset(tmp_path, "a", {})[0]
    batch = collate_to_max_length([long, short])
    assert batch[7].sum(dim=1).tolist() == [6, 1]
    assert batch[2][0, :, 1].max().item() == 3
    assert batch[4].sum().item() == 0


def test_normalized_words_keep_original_indices(tmp_path):
    row = dataset(tmp_path, "cafe\u0301   \u200b\tb", {"2;2": "ORG"})[0]
    assert row[10] == [(0, 0), (2, 2)]
    assert row[4].tolist() == [0, 1]
    assert row[2].tolist() == [[1, 1], [2, 2]]


def test_padding_uses_retained_span_count(tmp_path):
    ds = dataset(tmp_path, "a b abc", {}, pad=True)
    row = ds[0]
    assert row[3].shape == (ds.max_num_span, 3)
    assert row[7].tolist() == [1] * 3 + [0] * (ds.max_num_span - 3)
    assert all(len(field) == ds.max_num_span for field in row[2:8])


def test_no_complete_word(tmp_path):
    from trainer import BertNerTagger

    row = dataset(tmp_path, "abc", {}, limit=4)[0]
    batch = collate_to_max_length([row])
    assert batch[7].sum().item() == 0
    assert row[9] == row[10] == []
    model = SimpleNamespace(
        n_class=2, args=SimpleNamespace(use_span_weight=True),
        cross_entropy=torch.nn.CrossEntropyLoss(reduction="none"),
        classifier=torch.nn.Softmax(dim=-1),
    )
    scores = torch.randn(1, 1, 2, requires_grad=True)
    loss = BertNerTagger.compute_loss(model, batch, scores, batch[4], batch[7], "train")
    assert loss.item() == 0.
    loss.backward()
    assert torch.count_nonzero(scores.grad).item() == 0

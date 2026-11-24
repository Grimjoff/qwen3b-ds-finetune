"""P2.8: the response-only label-mask checker (pure id logic; no tokenizer needed)."""
import pytest

from modelquant.label_check import check_dataset_masks, check_label_mask, expected_supervised

START, END, NL = 1, 2, 3
HEADER = [START, 10, NL]          # "<|im_start|>assistant\n"
# system, user, assistant(content 20,21,22)
IDS = [START, 11, NL, 30, 31, END, NL, START, 12, NL, 32, END, NL, *HEADER, 20, 21, 22, END]


def _good_labels(ids=IDS):
    sup = expected_supervised(ids, HEADER, END)
    return [t if s else -100 for t, s in zip(ids, sup)]


def test_expected_supervised_covers_content_and_im_end_only():
    sup = expected_supervised(IDS, HEADER, END)
    assert [IDS[i] for i, s in enumerate(sup) if s] == [20, 21, 22, END]


def test_correct_mask_passes():
    assert check_label_mask(IDS, _good_labels(), HEADER, END) == []


def test_unmasked_prompt_token_is_caught():
    labs = _good_labels()
    labs[3] = IDS[3]
    assert "should be -100" in check_label_mask(IDS, labs, HEADER, END)[0]


def test_masked_im_end_is_caught():
    labs = _good_labels()
    labs[-1] = -100
    assert "should be supervised" in check_label_mask(IDS, labs, HEADER, END)[0]


def test_header_must_be_masked():
    labs = _good_labels()
    labs[-5] = IDS[-5]            # the "assistant" token of the header
    assert check_label_mask(IDS, labs, HEADER, END)


def test_truncated_sequence_without_im_end_ok():
    ids = IDS[:-2]
    assert check_label_mask(ids, _good_labels(ids), HEADER, END) == []


def test_no_header_is_an_error():
    assert "no assistant" in check_label_mask([5, 6, 7], [-100] * 3, HEADER, END)[0]


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": HEADER}

    def convert_tokens_to_ids(self, t):
        return END

    def decode(self, ids):
        return " ".join(map(str, ids))


def test_dataset_check_raises_and_reports():
    ok = [{"input_ids": IDS, "labels": _good_labels()}]
    rep = check_dataset_masks(ok, _Tok())
    assert rep["supervised_tokens"] == 4 and rep["example_supervised_text"] == "20 21 22 2"
    with pytest.raises(AssertionError):
        check_dataset_masks([{"input_ids": IDS, "labels": list(IDS)}], _Tok())

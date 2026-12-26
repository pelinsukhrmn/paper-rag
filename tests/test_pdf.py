from paper_rag.pdf import clean_text, is_reference_chunk


def test_clean_text_joins_hyphenated_words_and_ligatures():
    assert clean_text("the ﬁlter is bound-\ning boxes\nin videos") == (
        "the filter is bounding boxes in videos"
    )


def test_clean_text_keeps_real_hyphens():
    assert clean_text("state-of-the-art T-CSPLayer") == "state-of-the-art T-CSPLayer"


def test_reference_chunk_detection():
    refs = (
        "[1] A. Bewley. Simple online tracking. In ICCV, 2016. 2 [2] K. He. Mask R-CNN. "
        "In ICCV, 2017. 3 [3] T. Lin. Focal loss. arXiv preprint, 2017."
    )
    assert is_reference_chunk(refs)
    assert not is_reference_chunk("We use Kalman filter [29], proposed by He et al. in 2016.")

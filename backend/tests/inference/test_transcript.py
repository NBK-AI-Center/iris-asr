"""A record's pieces and the joined text."""

import numpy as np

from asr.inference.segmentation import Piece
from asr.inference.transcript import Record, Segment, assemble, whole


def test_a_record_shorter_than_one_window_has_no_pieces():
    record = whole(np.zeros(399, np.float32))

    assert record.pieces == []
    assert assemble(record, []).text == ""


def test_a_whole_record_is_one_piece():
    samples = np.zeros(30 * 16_000, np.float32)

    record = whole(samples)

    assert record.duration == 30.0
    assert [(p.start, p.end) for p in record.pieces] == [(0.0, 30.0)]
    assert record.pieces[0].samples is samples


def test_texts_are_joined_by_a_space_in_order():
    sound = np.zeros(1, np.float32)
    record = Record(10.0, [Piece(sound, 0.0, 4.0), Piece(sound, 5.0, 9.0)])

    transcript = assemble(record, ["Привет.", "Как дела?"])

    assert transcript.duration == 10.0
    assert transcript.text == "Привет. Как дела?"
    assert transcript.segments == [
        Segment(0.0, 4.0, "Привет."),
        Segment(5.0, 9.0, "Как дела?"),
    ]

"""A record's pieces, the joined text and the words' times."""

import numpy as np

from asr.inference.segmentation import Piece
from asr.inference.transcript import Record, Said, Segment, Word, assemble, whole


def test_a_record_shorter_than_one_window_has_no_pieces():
    record = whole(np.zeros(399, np.float32))

    assert record.pieces == []
    assert assemble(record, []).text == ""
    assert assemble(record, []).words == []


def test_a_whole_record_is_one_piece():
    samples = np.zeros(30 * 16_000, np.float32)

    record = whole(samples)

    assert record.duration == 30.0
    assert [(p.start, p.end) for p in record.pieces] == [(0.0, 30.0)]
    assert record.pieces[0].samples is samples


def test_texts_are_joined_by_a_space_in_order():
    sound = np.zeros(1, np.float32)
    record = Record(10.0, [Piece(sound, 0.0, 4.0), Piece(sound, 5.0, 9.0)])

    transcript = assemble(record, [Said("Привет.", ()), Said("Как дела?", ())])

    assert transcript.duration == 10.0
    assert transcript.text == "Привет. Как дела?"
    assert transcript.segments == [
        Segment(0.0, 4.0, "Привет."),
        Segment(5.0, 9.0, "Как дела?"),
    ]


def test_words_count_from_the_start_of_the_record_to_the_millisecond():
    """As transcribe_longform() shifts and rounds them."""
    sound = np.zeros(1, np.float32)
    record = Record(70.0, [Piece(sound, 0.0, 29.96), Piece(sound, 30.24, 58.0)])
    first = Said("Привет.", (Word("Привет.", 0.12000000000000001, 0.68),))
    second = Said("Как дела?", (Word("Как", 0.04, 0.32), Word("дела?", 0.36, 0.84)))

    transcript = assemble(record, [first, second])

    assert transcript.words == [
        Word("Привет.", 0.12, 0.68),
        Word("Как", 30.28, 30.56),
        Word("дела?", 30.6, 31.08),
    ]
    assert [len(segment.words) for segment in transcript.segments] == [1, 2]

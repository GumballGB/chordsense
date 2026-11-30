import numpy as np
import pytest

from ml.evaluation_tools import evaluate_chords


def test_exact_quality_root_and_rejection_cases_share_the_same_denominator():
    reference = ['A', 'Am', 'C#', 'D#7', 'G', 'Fmaj7']
    predicted = ['A', 'A', 'C', 'D#m7', '', None]

    scores = evaluate_chords(reference, predicted)

    assert scores['n_frames'] == 6
    assert scores['exact_matches'] == 1
    assert scores['root_matches'] == 3
    assert scores['unknown_predictions'] == 2
    assert scores['exact_accuracy'] == pytest.approx(1 / 6)
    assert scores['root_accuracy'] == 0.5


def test_identical_predictions_are_correct_on_both_metrics():
    labels = np.array(['C', 'Am', 'F#dim', 'D#mmaj7', 'Gsus4', 'B5'])
    scores = evaluate_chords(labels, labels)
    assert scores['exact_accuracy'] == scores['root_accuracy'] == 1
    assert scores['unknown_predictions'] == 0


def test_matching_roots_do_not_require_matching_qualities():
    scores = evaluate_chords(['Am', 'C#7', 'Bdim'], ['A', 'C#m7', 'Bm'])
    assert scores['exact_accuracy'] == 0
    assert scores['root_accuracy'] == 1


def test_accidentals_are_part_of_the_root():
    scores = evaluate_chords(['C#', 'C', 'D#m7'], ['C', 'C#', 'Dm7'])
    assert scores['exact_accuracy'] == scores['root_accuracy'] == 0


def test_all_rejected_predictions_still_count_as_incorrect_frames():
    scores = evaluate_chords(['C', 'Am'], ['', None])
    assert scores['n_frames'] == scores['unknown_predictions'] == 2
    assert scores['exact_accuracy'] == scores['root_accuracy'] == 0


@pytest.mark.parametrize(('reference', 'predicted'), [
    ([], []),
    (['C'], ['C', 'G']),
    ([['C']], [['C']]),
    ('Am', 'Am'),
])
def test_invalid_shapes_or_empty_inputs_are_rejected(reference, predicted):
    with pytest.raises(ValueError):
        evaluate_chords(reference, predicted)


@pytest.mark.parametrize(('reference', 'predicted', 'message'), [
    (['Bhdim7'], ['B'], 'reference'),
    (['C'], ['Cmajor'], 'predicted'),
    ([None], [None], 'reference'),
    ([''], [''], 'reference'),
])
def test_unknown_names_are_not_silently_scored(reference, predicted, message):
    with pytest.raises(ValueError, match=message):
        evaluate_chords(reference, predicted)

# Tests for guitarset_tools.py functions

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dsp.template_tools import build_templates
import ml.guitarset_tools as guitarset_tools
from ml.guitarset_tools import (
    QUALITY_NAMES, combine_track_rows, convert_label, labels_at_times,
    normalize_chroma_rows, track_to_rows,
)

# A very long list of test cases for convert_label, but it covers most cases
@pytest.mark.parametrize(('label', 'expected'), [
    ('A:maj', 'A'),
    ('D#:maj', 'D#'),
    ('E:min', 'Em'),
    ('G:7', 'G7'),
    ('C:maj7', 'Cmaj7'),
    ('D:min7', 'Dm7'),
    ('F#:dim', 'F#dim'),
    ('B:minmaj7', 'Bmmaj7'),
    ('E:5', 'E5'),
    ('A:sus4', 'Asus4'),
    ('G:maj/3', 'G'),
    ('D:min7/b3', 'Dm7'),
    ('Bb:maj', 'A#'),
    ('Eb:min7/5', 'D#m7'),
    ('Db:maj7', 'C#maj7'),
    ('Gb:7', 'F#7'),
    ('Ab:min', 'G#m'),
    ('Cb:maj', 'B'),
    ('Fb:maj', 'E'),
    ('B#:maj', 'C'),
    ('E#:dim', 'Fdim'),
    ('C', 'C'),
    ('Bb', 'A#'),
    ('G/3', 'G'),
    ('  E:min  ', 'Em'),
    ('N', None),
    ('X', None),
    ('B:hdim7', None),
    ('D#:maj6', None),
    ('C:aug', None),
    ('C:sus', None),
    ('C:sus2', None),
    ('C:maj(9)', None),
    ('C:maj(*3)', None),
    ('Q:weird', None),
    ('Q:maj', None),
    ('C:weird', None),
    ('C:', None),
    ('C:maj:min', None),
    ('', None),
    (None, None),
])
def test_convert_label(label, expected):
    assert convert_label(label) == expected

# Test that all roots and qualities are in templates
def test_every_supported_root_and_quality_is_in_the_template_vocabulary():
    templates = build_templates()
    for root in ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'):
        for quality in QUALITY_NAMES:
            converted = convert_label(f'{root}:{quality}')
            assert converted in templates


def test_all_local_comp_leadsheet_labels_are_supported_or_explicitly_skipped():
    
    # Local-data integration check: never download the dataset during tests.
    # Set GUITARSET_DATA_HOME if annotations live outside mirdata's default.
    data_home = Path(os.environ.get('GUITARSET_DATA_HOME', Path.home() / 'mir_datasets' / 'guitarset'))
    
    if not (data_home / 'annotation').is_dir():
        pytest.skip('Local GuitarSet annotations are not installed')
    mirdata = pytest.importorskip('mirdata')
    dataset = mirdata.initialize('guitarset', data_home=str(data_home))
    track_ids = [track_id for track_id in dataset.track_ids if track_id.endswith('_comp')]
   
    assert len(track_ids) == 180
    templates = build_templates()
    seen = set()
    converted_count = 0
    skipped_count = 0

    # Check each track's chords
    for track_id in track_ids:
        chords = dataset.track(track_id).leadsheet_chords
        assert chords is not None, f'{track_id}: missing leadsheet chords'
        for label in chords.labels:
            seen.add(label)
            converted = convert_label(label)
            assert converted is None or converted in templates, (track_id, label, converted)
            if converted is None:
                skipped_count += 1
            else:
                converted_count += 1

    # Summary of conversion
    assert seen
    assert converted_count > 0
    # Current vocabulary deliberately skips half-diminished seventh labels.
    assert any(':hdim7' in label for label in seen)
    assert skipped_count > 0


def test_labels_at_times_includes_starts_and_excludes_ends():
    intervals = np.array([[0.0, 1.0], [1.0, 2.0]])
    times = [-0.1, 0.0, np.nextafter(1.0, 0.0), 1.0, 1.5, 2.0]

    assert labels_at_times(times, intervals, ['C:maj', 'G:maj']) == [
        None, 'C', 'C', 'G', 'G', None,
    ]


def test_labels_at_times_preserves_query_order_and_duplicates():
    times = np.array([2.5, 0.25, 1.5, 0.25])
    intervals = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]

    assert labels_at_times(times, intervals, ['C:maj', 'G:maj', 'A:min']) == [
        'Am', 'C', 'G', 'C',
    ]


def test_labels_at_times_handles_gaps_and_times_outside_annotations():
    intervals = [[1.0, 2.0], [3.0, 4.0]]
    times = [0.0, 1.5, 2.0, 2.5, 3.5, 4.0, 5.0]

    assert labels_at_times(times, intervals, ['C:maj', 'G:maj']) == [
        None, 'C', None, None, 'G', None, None,
    ]


def test_labels_at_times_converts_labels_and_marks_unsupported_ones():
    intervals = [[0, 1], [1, 2], [2, 3], [3, 4]]
    labels = ['G:maj/3', 'B:hdim7', 'N', 'Bb:min7/5']

    assert labels_at_times([0.5, 1.5, 2.5, 3.5], intervals, labels) == [
        'G', None, None, 'A#m7',
    ]


def test_labels_at_times_handles_empty_queries_and_annotations():
    assert labels_at_times([], [[0, 1]], ['C:maj']) == []
    assert labels_at_times([0.25, 0.5], np.empty((0, 2)), []) == [None, None]


def make_track(samples, sample_rate, intervals, labels):
    """A small stand-in for a mirdata track; no downloads or microphone needed."""
    return SimpleNamespace(
        audio_mic=(samples, sample_rate),
        leadsheet_chords=SimpleNamespace(intervals=intervals, labels=labels),
        track_id='00_test_comp',
        player_id='00',
    )


def test_track_to_rows_keeps_all_columns_aligned_and_uses_ground_truth(monkeypatch):
    samples = np.zeros(6 * 48000, dtype=np.float32)
    track = make_track(
        samples, 48000,
        [[0, 1], [1, 2], [3, 4], [4, 5]],
        ['C:maj', 'B:hdim7', 'Bb:min7/5', 'N'],
    )
    times = [0.25, 0.75, 1.25, 2.25, 3.25, 4.25, 5.25]
    guesses = ['G', None, 'B', 'D', 'E', None, 'C']
    scores = [0.95, 0.4, 0.9, 0.85, 0.91, 0.2, 0.93]
    results = [
        {
            'time': time,
            'chroma': np.linspace(0.01, 0.12, 12) * (index + 1),
            'chord': guess,
            'score': score,
        }
        for index, (time, guess, score) in enumerate(zip(times, guesses, scores))
    ]

    def fake_chords_over_time(*, signal, sample_rate, frame_seconds, hop_seconds, min_score):
        assert signal is samples
        assert sample_rate == 48000
        assert (frame_seconds, hop_seconds, min_score) == (0.5, 0.1, 0.8)
        return results

    monkeypatch.setattr(guitarset_tools, 'chords_over_time', fake_chords_over_time)

    rows = track_to_rows(track)

    # Keep supported annotation labels even when the baseline is wrong or None.
    # Drop the unsupported, gap, no-chord, and out-of-range entries together.
    assert rows['time'] == [0.25, 0.75, 3.25]
    np.testing.assert_array_equal(rows['X'], np.stack([results[i]['chroma'] for i in [0, 1, 4]]))
    assert rows['y'] == ['C', 'C', 'A#m7']
    assert rows['template'] == ['G', None, 'E']
    assert rows['score'] == [0.95, 0.4, 0.91]
    assert rows['track_id'] == ['00_test_comp'] * 3
    assert rows['player_id'] == ['00'] * 3
    assert all(len(column) == 3 for column in rows.values())
    assert rows['X'].shape == (3, 12)


def test_track_to_rows_forwards_custom_extraction_settings(monkeypatch):
    track = make_track(np.zeros(8000), 8000, [[0, 1]], ['C:maj'])
    calls = []

    def fake_chords_over_time(**kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(guitarset_tools, 'chords_over_time', fake_chords_over_time)
    rows = track_to_rows(track, frame_seconds=0.25, hop_seconds=0.05, min_score=0.93)

    assert len(calls) == 1
    assert calls[0]['signal'] is track.audio_mic[0]
    assert calls[0]['sample_rate'] == 8000
    assert calls[0]['frame_seconds'] == 0.25
    assert calls[0]['hop_seconds'] == 0.05
    assert calls[0]['min_score'] == 0.93
    assert rows['X'].shape == (0, 12)


@pytest.mark.parametrize('intervals, labels', [
    ([[0, 1]], ['B:hdim7']),
    ([[0, 1]], ['N']),
    ([[1, 2]], ['C:maj']),
    ([], []),
])
def test_track_to_rows_handles_no_usable_labels(monkeypatch, intervals, labels):
    track = make_track(np.zeros(8000), 8000, intervals, labels)
    results = [{'time': 0.25, 'chroma': np.ones(12), 'chord': 'C', 'score': 0.99}]
    monkeypatch.setattr(guitarset_tools, 'chords_over_time', lambda **kwargs: results)

    rows = track_to_rows(track)

    assert rows['X'].shape == (0, 12)
    for key in ('time', 'y', 'template', 'score', 'track_id', 'player_id'):
        assert rows[key] == []


@pytest.mark.parametrize('sample_count', [0, 100])
def test_track_to_rows_handles_audio_shorter_than_a_frame(sample_count):
    track = make_track(np.zeros(sample_count), 8000, [[0, 1]], ['C:maj'])

    rows = track_to_rows(track)

    assert rows['X'].shape == (0, 12)
    assert all(len(column) == 0 for column in rows.values())


def test_track_to_rows_with_real_sliding_chroma_on_two_synthesized_chords():
    sample_rate = 8000
    times = np.arange(sample_rate) / sample_rate

    def chord(midi_notes):
        frequencies = [440 * 2 ** ((note - 69) / 12) for note in midi_notes]
        return sum(np.sin(2 * np.pi * frequency * times) for frequency in frequencies) / 3

    samples = np.concatenate([chord([60, 64, 67]), chord([57, 60, 64])])
    track = make_track(samples, sample_rate, [[0, 1], [1, 2]], ['C:maj', 'A:min'])

    rows = track_to_rows(track)

    # 2 seconds, 0.5-second windows, and 0.1-second hops give 16 examples.
    assert rows['X'].shape == (16, 12)
    np.testing.assert_allclose(rows['time'], 0.25 + 0.1 * np.arange(16))
    assert rows['y'] == ['C'] * 8 + ['Am'] * 8
    assert all(len(column) == 16 for column in rows.values())
    assert np.all(np.isfinite(rows['X']))
    assert np.all(rows['X'] >= 0)
    assert set(np.flatnonzero(rows['X'][0])) == {0, 4, 7}
    assert set(np.flatnonzero(rows['X'][-1])) == {0, 4, 9}
    assert rows['template'][0] == 'C'
    assert rows['template'][-1] == 'Am'


def test_chroma_normalization_removes_volume_and_preserves_relative_strengths():
    pattern = np.zeros(12)
    pattern[[0, 4, 7]] = [2.0, 1.0, 0.5]
    X = np.stack([pattern, pattern * 0.01, pattern * 1000])

    normalized = normalize_chroma_rows(X)

    expected = np.zeros(12)
    expected[[0, 4, 7]] = [1.0, 0.5, 0.25]
    for row in normalized:
        np.testing.assert_allclose(row, expected)
    assert normalized.shape == X.shape


def test_chroma_normalization_preserves_silent_rows_without_division_errors():
    X = np.zeros((3, 12))
    X[1, [0, 4, 7]] = [0.2, 0.1, 0.05]

    with np.errstate(divide='raise', invalid='raise'):
        normalized = normalize_chroma_rows(X)

    np.testing.assert_array_equal(normalized[[0, 2]], np.zeros((2, 12)))
    assert normalized[1].max() == 1.0
    assert np.all(np.isfinite(normalized))


@pytest.mark.parametrize('number_of_rows', [0, 1, 5])
def test_all_zero_or_empty_chroma_can_be_normalized(number_of_rows):
    X = np.zeros((number_of_rows, 12))
    with np.errstate(divide='raise', invalid='raise'):
        normalized = normalize_chroma_rows(X)
    np.testing.assert_array_equal(normalized, X)


def test_chroma_normalization_accepts_integers_without_modifying_raw_data():
    X = np.zeros((1, 12), dtype=int)
    X[0, [0, 4, 7]] = [4, 2, 1]
    original = X.copy()

    normalized = normalize_chroma_rows(X)

    np.testing.assert_array_equal(X, original)
    np.testing.assert_allclose(normalized[0, [0, 4, 7]], [1.0, 0.5, 0.25])
    normalized[0, 0] = 0
    assert X[0, 0] == 4


@pytest.mark.parametrize('X', [
    np.ones(12), np.ones((2, 11)), -np.ones((1, 12)),
    np.full((1, 12), np.nan), np.full((1, 12), np.inf),
])
def test_invalid_chroma_normalization_input(X):
    with pytest.raises(ValueError):
        normalize_chroma_rows(X)


def table_part(track_id, player_id, label, chroma, guesses):
    count = len(chroma)
    return {
        'X': np.asarray(chroma, dtype=float).reshape(count, 12),
        'time': [0.25 + 0.1 * index for index in range(count)],
        'y': [label] * count,
        'template': guesses,
        'score': [0.9] * count,
        'track_id': [track_id] * count,
        'player_id': [player_id] * count,
    }


def test_combine_track_rows_preserves_order_alignment_and_full_names():
    first = table_part('00_Rock1-130-A_comp', '00', 'A#m7', [np.arange(12), np.ones(12)], ['A#m7', None])
    second = table_part('05_Jazz1-130-D_comp', '05', 'Dmaj7', [np.full(12, 2)], ['Dm'])

    table = combine_track_rows([first, second])

    np.testing.assert_array_equal(table['X'], np.stack([np.arange(12), np.ones(12), np.full(12, 2)]))
    assert table['y'].tolist() == ['A#m7', 'A#m7', 'Dmaj7']
    assert table['track_id'].tolist() == [first['track_id'][0]] * 2 + [second['track_id'][0]]
    assert table['player_id'].tolist() == ['00', '00', '05']
    assert table['template'].tolist() == ['A#m7', '', 'Dm']
    np.testing.assert_allclose(table['time'], [0.25, 0.35, 0.25])
    assert all(len(column) == 3 for column in table.values())
    assert first['template'][1] is None


def test_combine_track_rows_handles_empty_inputs_and_empty_tracks():
    empty = table_part('00_empty_comp', '00', 'C', [], [])
    for parts in ([], [empty], [empty, empty]):
        table = combine_track_rows(parts)
        assert table['X'].shape == (0, 12)
        assert all(len(column) == 0 for column in table.values())
        assert all(column.dtype.kind != 'O' for column in table.values())

    usable = table_part('01_example_comp', '01', 'C', [np.ones(12)], ['C'])
    table = combine_track_rows([empty, usable, empty])
    assert table['X'].shape == (1, 12)
    assert table['track_id'].tolist() == ['01_example_comp']


def test_combine_track_rows_checks_alignment_before_concatenating():
    first = table_part('00_example_comp', '00', 'C', [np.ones(12)] * 2, ['C'])
    second = table_part('01_example_comp', '01', 'G', [np.ones(12)], ['G', None])
    # Total lengths match, but each track is individually misaligned.
    with pytest.raises(ValueError, match='template'):
        combine_track_rows([first, second])


@pytest.mark.parametrize('invalid', [np.zeros((1, 11)), np.zeros(12)])
def test_combine_track_rows_rejects_invalid_feature_shapes(invalid):
    part = table_part('00_example_comp', '00', 'C', [np.ones(12)], ['C'])
    part['X'] = invalid
    with pytest.raises(ValueError, match='12 chroma'):
        combine_track_rows([part])


@pytest.mark.parametrize('values', [-np.ones(12), np.full(12, np.nan), np.full(12, np.inf)])
def test_combine_track_rows_rejects_invalid_features(values):
    part = table_part('00_example_comp', '00', 'C', [values], ['C'])
    with pytest.raises(ValueError, match='Chroma features'):
        combine_track_rows([part])


def test_combine_track_rows_rejects_labels_outside_the_vocabulary():
    part = table_part('00_example_comp', '00', 'Bhdim7', [np.ones(12)], [None])
    with pytest.raises(ValueError, match='unsupported chord'):
        combine_track_rows([part])


def test_combined_table_can_round_trip_without_pickle(tmp_path):
    part = table_part('00_example_comp', '00', 'C', [np.ones(12)], [None])
    table = combine_track_rows([part])
    path = tmp_path / 'table.npz'
    np.savez_compressed(path, **table)
    with np.load(path, allow_pickle=False) as saved:
        for column in table:
            np.testing.assert_array_equal(saved[column], table[column])

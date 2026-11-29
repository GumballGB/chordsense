# Tests for guitarset_tools.py functions

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dsp.template_tools import build_templates
import ml.guitarset_tools as guitarset_tools
from ml.guitarset_tools import QUALITY_NAMES, convert_label, labels_at_times, track_to_row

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


def test_track_to_row_keeps_all_columns_aligned_and_uses_ground_truth(monkeypatch):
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

    def fake_chords_over_time(*, signal, sample_rate):
        assert signal is samples
        assert sample_rate == 48000
        return results

    monkeypatch.setattr(guitarset_tools, 'chords_over_time', fake_chords_over_time)

    rows = track_to_row(track)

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


@pytest.mark.parametrize('intervals, labels', [
    ([[0, 1]], ['B:hdim7']),
    ([[0, 1]], ['N']),
    ([[1, 2]], ['C:maj']),
    ([], []),
])
def test_track_to_row_handles_no_usable_labels(monkeypatch, intervals, labels):
    track = make_track(np.zeros(8000), 8000, intervals, labels)
    results = [{'time': 0.25, 'chroma': np.ones(12), 'chord': 'C', 'score': 0.99}]
    monkeypatch.setattr(guitarset_tools, 'chords_over_time', lambda **kwargs: results)

    rows = track_to_row(track)

    assert rows['X'].shape == (0, 12)
    for key in ('time', 'y', 'template', 'score', 'track_id', 'player_id'):
        assert rows[key] == []


@pytest.mark.parametrize('sample_count', [0, 100])
def test_track_to_row_handles_audio_shorter_than_a_frame(sample_count):
    track = make_track(np.zeros(sample_count), 8000, [[0, 1]], ['C:maj'])

    rows = track_to_row(track)

    assert rows['X'].shape == (0, 12)
    assert all(len(column) == 0 for column in rows.values())


def test_track_to_row_with_real_sliding_chroma_on_two_synthesized_chords():
    sample_rate = 8000
    times = np.arange(sample_rate) / sample_rate

    def chord(midi_notes):
        frequencies = [440 * 2 ** ((note - 69) / 12) for note in midi_notes]
        return sum(np.sin(2 * np.pi * frequency * times) for frequency in frequencies) / 3

    samples = np.concatenate([chord([60, 64, 67]), chord([57, 60, 64])])
    track = make_track(samples, sample_rate, [[0, 1], [1, 2]], ['C:maj', 'A:min'])

    rows = track_to_row(track)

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

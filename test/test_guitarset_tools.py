# Tests for guitarset_tools.py functions

import os
from pathlib import Path

import pytest

from dsp.template_tools import build_templates
from ml.guitarset_tools import QUALITY_NAMES, convert_label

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

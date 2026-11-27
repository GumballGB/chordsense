"""Convert GuitarSet chord labels into the DSP's supported chord vocabulary."""

from dsp.chord_tools import CHORDS_LOOKUP, TONES_LOOKUP


# Harte shorthand. The suffix used by CHORDS_LOOKUP/build_templates.
QUALITY_NAMES = {
    'maj': '',
    'min': 'm',
    'maj7': 'maj7',
    'min7': 'm7',
    '7': '7',
    'dim': 'dim',
    'minmaj7': 'mmaj7',
    '5': '5',
    'sus4': 'sus4',
}

# Our output vocabulary uses sharps. Include the less common enharmonic roots.
ROOT_ALIASES = {
    'Db': 'C#', 'Eb': 'D#', 'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#',
    'Cb': 'B', 'Fb': 'E', 'E#': 'F', 'B#': 'C',
}


def convert_label(chord):
    """Return a template-compatible name, or None when not supported.

    D#:maj -> D#
    E:min  -> Em
    G:7    -> G7
    G:maj/3 -> G
    Bb:min7 -> A#m7
    B:hdim7 -> None
    N -> None

    Bass suffixes are ignored because templates represent pitch classes,
    not inversions. A bare root implies major. Unsupported qualities (including
    hdim7, aug, sus2, and explicit degree alterations) return None. N, X, empty
    labels, and unrecognized roots also return None. Skip these examples when
    constructing training features and labels; do not turn them into strings.
    """

    # Check for valid string input first.
    if not isinstance(chord, str):
        return None

    # Strip whitespace and check for empty or special labels.
    chord = chord.strip()

    # Skip empty or special labels.
    if not chord or chord in ('N', 'X'):
        return None

    # G:maj/3 and G:maj have the same root/quality for our templates.
    root_quality = chord.split('/', 1)[0]

    # Split root and quality.
    root, separator, quality = root_quality.partition(':')

    # Default to major if no quality given.
    if not separator:
        quality = 'maj'

    # Map root aliases.
    root = ROOT_ALIASES.get(root, root)
    suffix = QUALITY_NAMES.get(quality)

    # Return None if root or quality is invalid.
    if root not in TONES_LOOKUP.values() or suffix is None:
        return None
    # Keep the converter aligned if the DSP vocabulary changes later.
    if suffix not in CHORDS_LOOKUP.values():
        return None

    # Combine root and quality.
    return root + suffix

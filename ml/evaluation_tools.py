"""Compare predicted chord names with annotation labels."""

import numpy as np

from dsp.chord_tools import CHORDS_LOOKUP, TONES_LOOKUP


def evaluate_chords(y_true, y_pred):
    """
    Return frame counts and exact-chord/root-note accuracies.

    Inputs are aligned 1D sequences of canonical DSP chord names. References
    must be supported labels. 
    
    Predictions may additionally be None or an empty
    string for rejection; these count as misses in both metrics. 
    
    Root accuracy
    ignores chord quality, not accidentals: Am/A share A, while C#/C differ.
    These are frame accuracies, not musical-key or duration-weighted scores.
    """

    # Convert inputs to arrays for easier handling
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError('Reference and predicted labels must be aligned 1D sequences')
    if y_true.size == 0:
        raise ValueError('At least one labeled frame is needed for evaluation')

    # Use the vocabulary to identify roots, avoiding mistakes such as treating
    # C# as C or confusing a chord suffix with part of the root.
    roots = {}

    # Build root lookup for all chords
    for root in TONES_LOOKUP.values():
        for suffix in CHORDS_LOOKUP.values():
            roots[root + suffix] = root

    exact_matches = 0
    root_matches = 0
    unknown_predictions = 0

    # Count matches and unknowns
    for reference, prediction in zip(y_true, y_pred):

        # Skip unknown predictions
        if reference not in roots:
            raise ValueError(f'Unsupported reference chord: {reference!r}')
        # Unrecognized predictions are counted as unknown
        if prediction is None or prediction == '':
            unknown_predictions += 1
            continue
        # Check if prediction is valid chord
        if prediction not in roots:
            raise ValueError(f'Unsupported predicted chord: {prediction!r}')

        # Count exact and root matches
        exact_matches += int(reference == prediction)
        root_matches += int(roots[reference] == roots[prediction])

    # Total frames
    number_of_frames = len(y_true)

    # Compute accuracies
    return {
        'n_frames': number_of_frames,
        'exact_matches': exact_matches,
        'root_matches': root_matches,
        'unknown_predictions': unknown_predictions,
        'exact_accuracy': exact_matches / number_of_frames,
        'root_accuracy': root_matches / number_of_frames,
    }

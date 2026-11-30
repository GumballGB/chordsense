"""Prepare GuitarSet labels and feature tables for DSP/ML experiments."""

from dsp.chord_tools import CHORDS_LOOKUP, TONES_LOOKUP
from dsp.template_tools import build_templates
from pipeline.sliding_frame import chords_over_time
import numpy as np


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


def normalize_chroma_rows(X):
    """
    Return a new (n, 12) array with each nonzero row's maximum set to 1.

    Keep zero rows as zeros. Normalize each frame independently so overall
    volume does not change its features, without modifying the raw table.
    """

    # Make a copy and ensure float type
    X = np.array(X, dtype=float, copy=True)

    # Check shape and values
    if X.ndim != 2 or X.shape[1] != 12:
        raise ValueError('X must have shape (number_of_frames, 12)')
    if not np.all(np.isfinite(X)) or np.any(X < 0):
        raise ValueError('Chroma values must be nonnegative and finite')

    row_maximum = X.max(axis=1, keepdims=True)

    # A silent row divided by 1 stays zero, without dividing by zero.
    row_maximum[row_maximum == 0] = 1

    return X / row_maximum


def convert_label(chord):
    """
    Return a template-compatible name, or None when not supported.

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

def labels_at_times(times, intervals, labels):
    """
    Return one chord per time, in the same order, this will
    always be a list of chords (labels). guitarset does provide
    the time, intervals, and labels. 

    - times: is the center frame of each interval.

    - intervals: start and end of each interval. It is
    expected that the interval format is [start, end]
    For example: [ [0.0, 2.0],    [2.0, 4.0] ]

    - labels: chord labels for each interval.
    For example: [ "C:maj",       "G:maj"    ]

    Note that interval and labels share the same index.
    It is how guitarset knows which label goes with which interval.

    Returns a list of labels aligned with times.
    """

    # Create the output list
    output = []

    # Go through the times (note that there are centre points)
    for t in times:

        # Check the start and end of intervals, as well as the label
        # zip is used since both intervals and labels use the same index
        for (start, end), label in zip(intervals, labels):

            # Check if time is in interval
            if start <= t < end:
                output.append(convert_label(label))
                break

            # If at this stage, time is not in this interval, continue
            
        # If a break has not occured, the else happens!
        else:
            output.append(None)

    return output


def track_to_rows(track, *, frame_seconds=0.5, hop_seconds=0.1, min_score=0.8):
    """
    Turn one GuitarSet recording into rows of 
    the training table, one row per frame.

    The input is a GuitarSet track plus explicit frame length, hop length,
    and baseline acceptance score. Pass the same settings for every track
    and save them alongside the combined table.

    The pipeline of this function:

    1. Acquire the samples and sample rate from the track.

    2. Compute chromas and times with DSP function "chroma_over_time".
       The function returns times, chromas, and scores.
       the times is a list of the center of the frame.

    3. Filter out frames with no label. This also filters out the results
       for which we have no label. From this point, we only use frames with labels.
       By using the zip() function, we can pair times with labels and filter easily.
       The kept_labels variable will store the filtered results and labels into a tuple:
       (result, label) ex: ( {"time": 0.25, "chroma": [...], "score": 0.97, "chord": "A5"},   "A" )

    4. Build the final dictionary with times, chromas, labels, and other info.
       the for loop used enumerate to get index, but also goes through each
       kept result and label.

    5. Get the track and player id from the track object. Each row will have the same values.

    6. Return the dictionary with all info. Reminder that it is one dictionary per track, but
       each key of the dictionary has a list of values for each frame.

    Note:
    GuitarSet tracks do give their labels and intervals. However, those intervals
    are probably not aligned with the frames that are computed and given by chords_over_time.
    To handle this mismatch, we use labels_at_times to align them.
    The function mentioned above aligns labels with times indirectly, by giving the truth label
    that is within our desire frame length.

    It returns one dictionary per track. The dictionary itself contains lists for each frame.
    "time"      -> frame time aligned with X and y.
    "X"         -> chromas, shape (n, 12) (the input)
    "y"         -> labels, shape (n,)     (the output)
    "templates" -> your DSP's guesses.    (for the baseline only)
    "score"     -> confidence of DSP.     (for the baseline only)
    "track_id"  -> which recording (same value on every row)
    "player_id" -> which player.   (same value on every row)

    An example:
    {
        "time":     [0.25, 0.35, 0.45],
        "X":        array of shape (3, 12),
        "y":        ["A", "A", "A"],
        "template": ["A", "A5", "A"],
        "score":    [0.9, 0.8, 0.85],
        "track_id": ["00_Rock1...", "00_Rock1...", "00_Rock1..."],
        "player_id":["00", "00", "00"],
    }
    """

    # We extract the samples and sample rate from the track
    samples, sample_rate = track.audio_mic

    # Get the time centre of a chroma, the chroma itself, and the score
    results = chords_over_time(
        signal=samples, sample_rate=sample_rate,
        frame_seconds=frame_seconds, hop_seconds=hop_seconds, min_score=min_score,
    )

    # Extract only the time centre of the chromas
    raw_times = []
    for r in results:
        raw_times.append(r["time"])

    # Extract the ground truth of our labels at these times
    result_labels = labels_at_times(raw_times, track.leadsheet_chords.intervals, track.leadsheet_chords.labels)

    # We need to filter out None labels out of our results and result_labels
    kept_labels = []

    for r, label in zip(results, result_labels):

        # This also filters the times and chroma with results
        if label is not None:
            kept_labels.append((r, label))

    # At this point, both the results (time, chroma, score) and labels are filtered

    # BUILD THE DICTIONARY PHASE #

    times = []      # the times of each frame
    X = np.zeros((len(kept_labels), 12)) # Our chroma array
    y = []                               # the ground truth
    template = []   # the chord template for each frame
    score = []      # the score for each frame

    # for every element in the kept labels list, as (dict_for_frame_0, "A"),
    for i, (result, label) in enumerate(kept_labels):
        times.append(result["time"])
        X[i] = result["chroma"] # enumeration was required
        y.append(label)
        template.append(result["chord"])
        score.append(result["score"])

    # Get the track and player id, this is repeated for each frame (fix)
    n = len(kept_labels)
    track_id = [track.track_id]*n
    player_id = [track.player_id]*n

    return {
        "time": times,
        "X": X,
        "y": y,
        "template": template,
        "score": score,
        "track_id": track_id,
        "player_id": player_id
    }


def combine_track_rows(track_rows):
    """
    Join per-track dictionaries into one aligned, NumPy-only training table.

    Preserve track order and raw chroma values. Every column must describe the
    same frames within each track. Encode rejected baseline guesses as empty
    strings so NPZ files can be loaded without pickle. 
    
    No normalization or train/test split happens here; 
    those are separate experiment steps.
    """

    track_rows = list(track_rows)

    # Check if the table is in the correct format
    table = {
        'time': np.empty(0),
        'X': np.empty((0, 12)),
        'y': np.array([], dtype=str),
        'score': np.empty(0),
        'track_id': np.array([], dtype=str),
        'player_id': np.array([], dtype=str),
        'template': np.array([], dtype=str),
    }
    if not track_rows:
        return table

    # Check each track before joining: total lengths alone can hide two
    # tracks whose columns are misaligned in opposite directions.
    for rows in track_rows:

        # Check row alignment within track
        number_of_rows = len(rows['y'])

        if np.asarray(rows['X']).shape != (number_of_rows, 12):
            raise ValueError('Each label must have one row of 12 chroma features')
        for column in ('time', 'y', 'score', 'track_id', 'player_id', 'template'):
            if np.asarray(rows[column]).shape != (number_of_rows,):
                raise ValueError(f'Column {column} is not aligned within a track')

    # Combine all tracks into one table
    for column in ('time', 'X', 'y', 'score', 'track_id', 'player_id'):

        parts = [rows[column] for rows in track_rows]

        dtype = str if column in ('y', 'track_id', 'player_id') else float

        table[column] = np.concatenate(parts, axis=0).astype(dtype)

    # Handle template column separately
    template_labels = []
    # Collect template labels
    for rows in track_rows:

        # Replace None with empty string
        for label in rows['template']:
            template_labels.append('' if label is None else label)

    table['template'] = np.asarray(template_labels, dtype=str)

    # Validate table contents
    if not np.all(np.isfinite(table['X'])) or np.any(table['X'] < 0):
        raise ValueError('Chroma features must be nonnegative and finite')
    if not np.all(np.isfinite(table['time'])) or not np.all(np.isfinite(table['score'])):
        raise ValueError('Times and scores must contain only finite values')
    if not set(table['y']).issubset(build_templates()):
        raise ValueError('Training labels include an unsupported chord name')

    # Done combining tracks
    return table

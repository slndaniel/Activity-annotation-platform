"""Fixed facts about the HARTH and HAR70+ datasets."""

TIMESTAMP_COLUMN = "timestamp"
SENSOR_COLUMNS = ("back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z")
LABEL_COLUMN = "label"
REQUIRED_COLUMNS = (TIMESTAMP_COLUMN, *SENSOR_COLUMNS)

# "%.f" accepts any number of fractional digits: milliseconds in most files, nanoseconds in HARTH S020.
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S%.f"

DATASETS = ("harth", "har70plus")
SUBJECT_COLUMN = "subject"
BLOCK_COLUMN = "block"
ACTIVITY_COLUMN = "activity"

SAMPLE_RATE_HZ = 50
# Two samples more than 100 ms apart are separated by a gap. In the data, no interval lies between 30 and 100 ms, so
# any threshold in that range gives the same blocks.
MAX_SAMPLE_INTERVAL_S = 0.1
# The measured sample rate may deviate this much (as a fraction of SAMPLE_RATE_HZ) from a whole multiple of it.
MAX_SAMPLE_RATE_DEVIATION = 0.1

ACTIVITIES = ("walking", "running", "stairs", "standing", "sitting", "lying", "cycling")
LABEL_TO_ACTIVITY = {
    1: "walking",
    2: "running",
    3: "standing",  # shuffling
    4: "stairs",  # ascending
    5: "stairs",  # descending
    6: "standing",
    7: "sitting",
    8: "lying",
    13: "cycling",  # sitting
    14: "cycling",  # standing
    130: "cycling",  # sitting, inactive
    140: "cycling",  # standing, inactive
}

# Zero-phase Butterworth low-pass filters (as in the HARTH paper): 20 Hz removes sensor noise, 1 Hz separates the slow
# gravity component from the fast movement component.
FILTER_ORDER = 4
NOISE_CUTOFF_HZ = 20
GRAVITY_CUTOFF_HZ = 1
# Near a block edge the filter output is unreliable, the error is below 0.01 g from 1.7 s away from the edge.
# Windows therefore start and end at least this far from a block edge.
FILTER_MARGIN_S = 2

# The magnitude of vector of each sensor
MAGNITUDE_COLUMNS = ("back_magnitude", "thigh_magnitude")
SIGNAL_COLUMNS = (*SENSOR_COLUMNS, *MAGNITUDE_COLUMNS)
GRAVITY_COLUMNS = tuple(f"{column}_gravity" for column in SIGNAL_COLUMNS)
CHANNELS = (*SIGNAL_COLUMNS, *GRAVITY_COLUMNS)

START_COLUMN = "start"
END_COLUMN = "end"
PURITY_COLUMN = "purity"

# The window lengths compared in the window experiment, model selection
WINDOW_LENGTHS_S = (1, 2, 5)
WINDOW_OVERLAP = 0.5


# The purity thresholds, a window is only used for training when at least this
# fraction of its samples has its activity
PURITY_THRESHOLDS = (0.0, 0.8, 1.0)
PREDICTED_COLUMN = "predicted"

# The name of the model in MLflow, and the alias of the version that is served.
MODEL_NAME = "activity-classifier"
CHAMPION_ALIAS = "champion"

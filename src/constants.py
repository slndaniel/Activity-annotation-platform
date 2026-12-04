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

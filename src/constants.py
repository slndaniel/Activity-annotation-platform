"""Fixed facts about the HARTH and HAR70+ datasets."""

TIMESTAMP_COLUMN = "timestamp"
SENSOR_COLUMNS = ("back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z")
LABEL_COLUMN = "label"
RAW_COLUMNS = (TIMESTAMP_COLUMN, *SENSOR_COLUMNS, LABEL_COLUMN)

# "%.f" accepts any number of digits after the decimal point, like milliseconds or nanoseconds
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S%.f"

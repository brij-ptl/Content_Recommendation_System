# Dataset Directory

The existing Netflix dataset (`Dataset.csv`) is preserved untouched in its original
project-root location (`../../Dataset.csv`).

`ml/config/ml_config.py` resolves `Dataset.csv` automatically from either this directory
or the project root without moving, copying, or overwriting the original file.

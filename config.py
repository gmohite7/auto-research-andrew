"""
config.py — edit this once after downloading your Kaggle dataset.
Never touched by the agent.
"""

# Path to the raw CSV you downloaded from Kaggle. Put the file in data/raw.csv
RAW_DATA_PATH = "data/raw.csv"

# The column you want to predict (must exactly match the CSV's header name)
TARGET_COLUMN = "charges"

# Fraction of rows held out as the locked test set
TEST_SIZE = 0.2

# Fixed seed -> same split every time, so every experiment is comparable
RANDOM_SEED = 42

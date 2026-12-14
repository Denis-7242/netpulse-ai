"""STEP 6 - TIME-BASED SPLIT. Oldest data trains, newest data tests. Never shuffle a time series."""


def time_split(df, train=0.70, val=0.15, gap=2):
    """
    `gap` rows are skipped between sets: because targets look `gap` steps ahead, the last training rows'
    targets would otherwise overlap the first validation rows (a subtle leak).
    """
    n = len(df)
    a, b = int(n * train), int(n * (train + val))
    return df.iloc[:a], df.iloc[a + gap:b], df.iloc[b + gap:]

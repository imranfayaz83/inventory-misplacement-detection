import numpy as np
import pandas as pd
from config import *


def generate_data(n=N_SAMPLES, seed=RANDOM_STATE):
	rng = np.random.default_rng(seed)
	n_bad = int(n * MISPLACEMENT_RATE)
	y = np.concatenate((np.ones(n_bad, dtype=int), np.zeros(n - n_bad, dtype=int)))
	rng.shuffle(y)
	bad = y == 1

	df = pd.DataFrame({
		"item_id": tuple(f"ITEM{i:05d}" for i in range(n)),
		"category_zone_mismatch": np.where(bad, rng.random(n) < 0.70, rng.random(n) < 0.05).astype(int),
		"weight_zone_mismatch": np.where(bad, rng.random(n) < 0.55, rng.random(n) < 0.06).astype(int),
		"velocity_encoded": rng.integers(0, 3, n),
		"scan_anomaly_score": np.clip(np.where(bad, rng.normal(0.65, 0.2, n), rng.normal(0.25, 0.15, n)), 0, 1),
		"bin_overcapacity": np.where(bad, rng.random(n) < 0.35, rng.random(n) < 0.08).astype(int),
		"stale_item": np.where(bad, rng.random(n) < 0.40, rng.random(n) < 0.10).astype(int),
		"days_since_last_scan": np.clip(np.where(bad, rng.normal(25, 12, n), rng.normal(8, 6, n)), 0, 90).round().astype(int),
		"pick_failure_rate": np.clip(np.where(bad, rng.normal(0.18, 0.08, n), rng.normal(0.04, 0.03, n)), 0, 1),
		"bin_utilization": np.clip(np.where(bad, rng.normal(0.88, 0.12, n), rng.normal(0.62, 0.18, n)), 0, 1.2),
		"scan_count_7d": np.where(bad, rng.poisson(1.5, n), rng.poisson(5, n)),
		"is_misplaced": y,
	})
	return df


if __name__ == "__main__":
	DATA_DIR.mkdir(exist_ok=True)
	df = generate_data()
	df.to_csv(DATA_PATH, index=False)
	print(f"Saved {len(df)} rows to {DATA_PATH}")
	print(f"Misplacement rate: {df['is_misplaced'].mean():.1%}")

import torch
import time
from datasets.jet_dataset import LabelledJetDataset, CachedLabelledDataset
from torch.utils.data import DataLoader
import os

def benchmark():
    data_dir = 'data/labelled'
    if not os.path.exists(data_dir):
        print(f"Data directory {data_dir} not found. Skipping benchmark.")
        return

    print("=== Benchmarking LabelledJetDataset (No Cache) ===")
    dataset_no_cache = LabelledJetDataset(data_dir, split='train', max_points=512)

    n_samples = min(500, len(dataset_no_cache))
    start_time = time.perf_counter()
    for i in range(n_samples):
        _ = dataset_no_cache[i]
    end_time = time.perf_counter()
    avg_time_no_cache = (end_time - start_time) / n_samples
    print(f"Average time per sample (no cache): {avg_time_no_cache:.6f}s")

    print("\n=== Benchmarking CachedLabelledDataset (With Cache) ===")

    start_init = time.perf_counter()
    dataset_cache = CachedLabelledDataset(data_dir, split='train', max_points=512)
    end_init = time.perf_counter()
    print(f"Initialization time: {end_init - start_init:.2f}s")

    n_samples = min(1000, len(dataset_cache))
    start_time = time.perf_counter()
    for i in range(n_samples):
        _ = dataset_cache[i]
    end_time = time.perf_counter()
    avg_time_cache = (end_time - start_time) / n_samples
    print(f"Average time per sample (cached): {avg_time_cache:.6f}s")

    speedup = avg_time_no_cache / avg_time_cache if avg_time_cache > 0 else float('inf')
    print(f"\nSpeedup: {speedup:.2f}x")

if __name__ == "__main__":
    benchmark()

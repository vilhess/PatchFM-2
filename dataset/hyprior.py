import torch
import numpy as np
import subprocess
from pathlib import Path

HYPRIOR_REPO_DIR = Path(__file__).resolve().parent / "hyprior"


class HyPriorDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, normalize=True, n_series=1_000_000, n_jobs=8):
        data_path = Path(data_path).resolve()

        if not data_path.exists():
            print(f"Dataset not found at {data_path}. Generating...")
            data_path.parent.mkdir(parents=True, exist_ok=True)

            subprocess.run(
                [
                    "python", "scripts/export_array.py",
                    "--n", str(n_series),
                    "--out", str(data_path),
                    "--jobs", str(n_jobs),
                    "--shuffle",
                    "--no-nan",
                ],
                cwd=HYPRIOR_REPO_DIR,
                check=True,
            )

        self.data = np.load(data_path, allow_pickle=True)["X"]
        self.normalize = normalize

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        series = self.data[idx]
        if self.normalize:
            series = (series - np.mean(series)) / np.std(series)
        return torch.tensor(series, dtype=torch.float32)

if __name__ == "__main__":
    dataset = HyPriorDataset(data_path=HYPRIOR_REPO_DIR / "data" / "hyprior_1m.npz", normalize=True)
    print(f"Dataset length: {len(dataset)}")
    sample = dataset[0]
    print(f"Sample shape: {sample.shape}, Sample mean: {sample.mean()}, Sample std: {sample.std()}")
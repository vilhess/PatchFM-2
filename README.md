# PatchFM: a Foundation Model for Univariate Time Series Forecasting

A concise, reproducible recipe for training a transformer-based, patch-to-patch forecasting model for univariate time series. The approach mirrors Large Language Model (LLM) practices (next-token → next-patch) while remaining lightweight and practical.

**PatchFM-2** is the current version. Compared with PatchFM-1, it is about 4× smaller, forecasts up to 160 steps in a single forward pass instead of 32, and handles missing values natively.

| | PatchFM-1 | PatchFM-2 |
|---|---:|---:|
| Weights | [`vilhess/PatchFM-1`](https://huggingface.co/vilhess/PatchFM-1) | [`vilhess/PatchFM-2`](https://huggingface.co/vilhess/PatchFM-2) |
| Parameters | ~285M | ~75.5M |
| Layers | 20 | 20 |
| Model dim | 1024 | 512 |
| Attention heads (head dim) | 16 (64) | 8 (64) |
| Patch size | 32 | 32 |
| Max context | 1024 steps | 1024 steps |
| Steps per forward pass | 32 | up to 160 |

Both models were trained without the evaluation data of GIFT-Eval. PatchFM-1's training data includes BOOM (see [Datasets](#datasets)).

PatchFM-2 is deployed on the [TS-Arena benchmark](https://ts-arena.live) under the name `LITIS/PatchFM-Large`. Earlier forecasts under this name come from PatchFM-1.

## Quick Start

### From the pip package

```bash
pip install "patchfm>=4.0.0"
```

```python
import torch
from patchfm import load_model

model = load_model()  # PatchFM-2; use load_model("v1") for PatchFM-1

seq = torch.randn(4, 1024)  # (batch, time)
pred_median, pred_quantiles = model(
    seq,
    forecast_horizon=64,
    quantiles=[0.1, 0.5, 0.9],
    flip_equivariance=True,
)
# pred_median: (4, 64), pred_quantiles: (4, 64, 3)
```

- The context can be a PyTorch tensor, a NumPy array or a list, with shape `(time,)` or `(batch, time)`.
- `quantiles` must be chosen among 0.1, 0.2, ..., 0.9. All nine are returned by default.
- Missing values can be passed as `NaN`.
- To load local PatchFM-2 weights: `load_model("v2", ckpt_path="path/to/PatchFM-2.pt")`.

> **Note:** since version 4.0.0, `from patchfm import Forecaster, PatchFMConfig` loads PatchFM-2. In earlier releases it loaded PatchFM-1, which is now available with `load_model("v1")` or `from patchfm.v1 import Forecaster, PatchFMConfig`.

### From source

```bash
git clone https://github.com/vilhess/PatchFM-2
cd PatchFM-2
pip install -r requirements.txt
```

```python
import torch

from configs import PatchFMConfig
from model import Forecaster

config = PatchFMConfig(load_from_hub=True, compile=False)
model = Forecaster(config)

seq = torch.randn(1, 1024)  # (batch, time)
pred_median, pred_quantiles = model(
    seq, forecast_horizon=64, quantiles=[0.1, 0.5, 0.9], flip_equivariance=True
)
```

The code in `model/` is PatchFM-2. A longer example with plots is available in [`tuto.ipynb`](tuto.ipynb).

If you don't have suitable hardware, you can also run a quick start in Google Colab:

<a target="_blank" href="https://colab.research.google.com/drive/17sdf-7luCkv5TaeLj3Z6kIaTDkwkz3VR?usp=share_link">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open Quick Start In Colab"/>
</a>

## Results on the FEV benchmark

Results of PatchFM-2 on the 100 tasks of [fev-bench](https://github.com/autogluon/fev), with a context of at most 1024 steps and flip-equivariance. The scores of the other models are the ones published in the fev repository. The win rate depends on the set of models compared; the skill score is relative to Seasonal Naive.

15 of the 100 tasks (`boomlet_*`) come from BOOM, which is part of the training data of PatchFM-2. Without them, PatchFM-2 has a win rate of 0.73 and a skill score of 0.37.

| Model | Win rate | Skill score |
|---|---:|---:|
| TimesFM-3 | 0.89 | 0.49 |
| Chronos-2 | 0.82 | 0.47 |
| TiRex-2 | 0.79 | 0.45 |
| **PatchFM-2** | **0.75** | **0.43** |
| TimesFM-2.5 | 0.73 | 0.47 |
| TiRex | 0.72 | 0.43 |
| TS-ICL | 0.64 | 0.43 |
| TabPFN-TS-3 | 0.63 | 0.43 |
| FlowState | 0.62 | 0.42 |
| Toto-1.0 | 0.61 | 0.41 |
| citras-fm | 0.60 | 0.41 |
| Moirai-2.0 | 0.56 | 0.40 |
| Chronos-Bolt | 0.52 | 0.39 |
| TFT | 0.40 | 0.32 |
| Sundial-Base | 0.35 | 0.34 |
| PatchTST | 0.34 | 0.30 |
| CatBoost | 0.25 | 0.23 |
| LightGBM | 0.23 | 0.21 |
| AutoTheta | 0.22 | 0.05 |
| Seasonal Naive | 0.15 | 0.00 |
| Naive | 0.10 | -0.45 |
| Drift | 0.08 | -0.46 |

## Highlights
- Multi-patch prediction objective
- Contiguous patch masking during training, introduced by [TiRex](https://arxiv.org/abs/2505.23719): the model learns to forecast several patches in one forward pass and to cope with missing patches
- Causal self-attention with RoPE, gated outputs and KV-cache
- QK-Norm with per-dimension adaptive scaling on queries, following [TimesFM-3](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)
- Causal RevIN with $\sinh^{-1}$ transform for normalization
- SwiGLU feed-forward networks
- Quantiles that cannot cross, by construction
- Autoregressive multi-quantile decoding, following [Moirai 2.0](https://arxiv.org/pdf/2511.11698)
- Optional flip-equivariance during inference, following [Reverso](https://arxiv.org/pdf/2602.17634v1)
- [Muon](https://kellerjordan.github.io/posts/muon/) optimizer for the 2D weights of the Transformer and AdamW for the rest, as in Toto 2.0 ([Muon for LLM training](https://arxiv.org/abs/2502.16982))

## Method

The rest of this document describes PatchFM-2.

### Problem formulation
A context of length $w$ is split into patches of length $P_{len} = 32$. Given the patches $x_{p_1}, \ldots, x_{p_i}$, the model predicts the next patch $x_{p_{i+1}}$ at each position $i$, using only past patches. It outputs the quantiles $\{\hat{x}_{p_{i+1}}^{(q)}: q \in \mathcal{Q}\}$ with $\mathcal{Q} = \{0.1, 0.2, \ldots, 0.9\}$. The median ($q=0.5$) is the point forecast.

### Architecture
- **Causal RevIN**: each patch is normalized with the mean and standard deviation of the values up to and including that patch, then passed through $\sinh^{-1}$. Forecasts are mapped back to the original scale with the same statistics.
- **Input projection**: residual MLP (SiLU), $\mathbb{R}^{P_{len}} \to \mathbb{R}^{dim}$
- **Transformer blocks**: pre-RMSNorm, causal multi-head attention (RoPE, QK-Norm, per-dimension query scaling, sigmoid gate) and SwiGLU feed-forward network, with residual connections
- **Output projection**: residual MLP, $\mathbb{R}^{dim} \to \mathbb{R}^{P_{len} \times |\mathcal{Q}|}$
- **Monotone quantiles**: the network predicts the median and positive increments on each side of it, so the quantiles are always ordered.

### Contiguous patch masking
PatchFM-2 is trained with contiguous patch masking, introduced by [TiRex](https://arxiv.org/abs/2505.23719). In each training window, a random span of 1 to 4 consecutive patches is replaced by a learned mask token and excluded from the normalization statistics. The first 3 patches are never masked. The model still predicts the next patch at every position, so it has to forecast patches while the ones just before them are hidden.

At inference, appending up to 4 mask tokens after the context gives up to 5 patches (160 steps) in one forward pass. The same token is used for patches that are entirely missing (see [Inference](#inference)).

### Loss
Multi-quantile (pinball) loss, computed in the normalized space and averaged over positions, patch elements and quantiles. For a residual $u = x - \hat{x}^{(q)}$:
$$\rho_q(u) = \begin{cases} q\,u, & u \ge 0,\\ (q-1)\,u, & u < 0. \end{cases}$$

## Inference

- **Context**: longer contexts are truncated to the last 1024 steps. Short contexts are left-padded to at least 3 patches. The window of 32 patches is shared by the context and the patches being predicted, so the oldest patches are dropped when needed.
- **Missing values**: gaps are filled by linear interpolation, then fully missing patches are replaced by the mask token, except among the first 3 patches. Unlike the patches masked during training, interpolated values are included in the normalization statistics. If the context ends with missing values, the forecast starts from the last observed value and the steps in between are skipped.
- **KV-cache**: keys and values are cached between steps as long as the window does not slide.
- **Flip-equivariance** ([Reverso](https://arxiv.org/pdf/2602.17634v1)): optionally average the forecasts of the series and of its negation, at the cost of doubling the batch size:
$$y = \frac{1}{2} \left( f(x) - f(-x) \right)$$

### Autoregressive multi-quantile decoding
Horizons beyond 160 steps are forecast block by block, each forecast being fed back as context for the next one. The model outputs several quantiles but expects a single value per time step as input. Feeding back only the median is simple, but it discards the uncertainty carried by the other quantiles.

PatchFM uses **autoregressive multi-quantile decoding**, as proposed in [Moirai 2.0](https://arxiv.org/pdf/2511.11698v1), which propagates all the quantiles. It is more expensive, since the context is duplicated for each quantile.

<div style="display: flex; gap: 10px; align-items: flex-start;">
  <div>
    <img src="assets/classic_forecast_animation.gif" alt="Classic Autoregressive Inference" width="450">
    <p style="text-align:center;">Classic Autoregressive Inference</p>
  </div>
  <div>
    <img src="assets/quantile_forecast_animation.gif" alt="Autoregressive Multi-Quantile Decoding" width="450">
    <p style="text-align:center;">Autoregressive Multi-Quantile Decoding</p>
  </div>
</div>

With `BS` the batch size, `Q` the number of quantiles and `S` the number of steps in the block (up to 160):

1. **First forward pass**: predict the quantiles of the first block from the context. Output shape: `(BS × S × Q)`.
2. **Context duplication**: create `Q` copies of the context and append one predicted quantile path to each. Number of contexts: `BS × Q`.
3. **Next forward pass**: predict the quantiles of the next block for each copy. Output shape: `(BS × Q × S × Q)`.
4. **Quantile collapse**: for each time step, pool the `Q²` predictions and compute their `Q` quantiles. Output shape: `(BS × S × Q)`.
5. **Iteration**: append each quantile path to its copy of the context and repeat steps 3 and 4 until the horizon is reached.

⚠️ Beyond the first block, the median forecast does **not necessarily** match the one obtained by feeding back only the median, because it is computed from all the quantile paths.

## Training

1. Set the dataset paths in `dataset/get_data.py`. The Chronos datasets can be downloaded and converted with `download_chronos_datasets_and_process()` from `dataset/chronosdata.py`. The HyPrior and Gaussian process series are generated on the first run if their files are missing, which can take a long time.
2. Adjust `configs/model_config.py` and `configs/train_config.py` if needed.
3. Run `python training.py`.

After each epoch, the model weights are saved to `ckpts/patchfm.pt`, next to the full Lightning checkpoints. To forecast with them, use `PatchFMConfig(ckpt_path="ckpts/patchfm.pt")`.

Training uses `torch.optim.Muon`, which requires PyTorch 2.9 or later. Random sign flips and time reversals are applied as data augmentation.

### Datasets
`get_dataset` in `dataset/get_data.py` combines the following sources:

- **GIFT-Eval pretraining dataset**: real series from various domains and frequencies, aligned with GIFT-Eval but without overlap with its evaluation data.
- **BOOM**: series sampled from the BOOM dataset. BOOM is also an evaluation benchmark, so **PatchFM cannot be fairly evaluated on it**.
- **Chronos synthetic datasets**: about 10 million series generated with TSMixup and 1 million with KernelSynth.
- **HyPrior**: 1 million synthetic series generated from a hybrid causal-dynamical prior.
- **Artificial and synthetic signals**: trends, seasonal patterns, waveforms, stochastic and dynamical processes, intermittent series, and more.
- **Mixup**: random combinations of series within and across these sources.

`get_dataset_leakage` also adds the GIFT-Eval evaluation datasets. It was not used for PatchFM-1 or PatchFM-2, and models trained with it should not be compared with others on GIFT-Eval.

## Repository Layout

- `configs/`: model and training configurations
- `model/inference/`: PatchFM-2 for inference
  - `forecaster.py`: forecasting model and decoding
  - `modules.py`: modules with caching, missing-value handling
  - `utils.py`: plotting
- `model/training/`: PatchFM-2 for training
  - `modules.py`: model and contiguous patch masking
  - `revin.py`: causal RevIN
  - `loss.py`: multi-quantile loss
  - `muon.py`: combined Muon and AdamW optimizer
  - `trainer.py`: PyTorch Lightning module
- `model/V1/`: source code of PatchFM-1, kept for reference. To run PatchFM-1, use the pip package.
- `dataset/`: data loading and generation
  - `get_data.py`: training mixture
  - `real.py`: real datasets (GIFT-Eval pretraining, BOOM)
  - `chronosdata.py`: Chronos synthetic datasets, with download functions
  - `hyprior.py`: HyPrior dataset, generated with the code in `hyprior/`
  - `artificial.py`, `synthetic.py`: artificial and synthetic signals
  - `mixup.py`: mixup within and across datasets
- `assets/`: figures used in this README
- `training.py`: training script
- `tuto.ipynb`: inference tutorial

## Acknowledgements
This work builds on ideas, model designs, and code from the following projects:
- [TiRex](https://github.com/NX-AI/tirex)
- [Toto](https://github.com/datadog/toto)
- [TimesFM](https://github.com/google-research/timesfm)
- [Chronos](https://github.com/amazon-science/chronos-forecasting)
- [Timestral](https://github.com/mistralai/timestral)

We are grateful to their authors.

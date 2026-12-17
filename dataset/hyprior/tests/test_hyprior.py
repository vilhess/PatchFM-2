import numpy as np
import pytest

from hyprior import GeneratorConfig, HybridGenerator
from hyprior.context import Context
from hyprior.gp import circulant_sample, periodic_sample
from hyprior.scm import SCMConfig, sample_scm_batch


def test_circulant_matches_kernel_covariance():
    rng = np.random.default_rng(0)
    ell, n = 5.0, 40
    S = np.stack([circulant_sample(lambda r: np.exp(-0.5 * (r / ell) ** 2), n, rng) for _ in range(6000)])
    emp = np.cov(S.T)
    true = np.exp(-0.5 * (np.subtract.outer(np.arange(n), np.arange(n)) / ell) ** 2)
    assert np.abs(emp - true).max() < 0.12


def test_periodic_is_periodic_and_unit_variance():
    rng = np.random.default_rng(1)
    S = np.stack([periodic_sample(24.0, 1.0, 96, rng) for _ in range(3000)])
    assert np.allclose(S[:, :24], S[:, 24:48], atol=1e-8)
    assert abs(S.var(0).mean() - 1.0) < 0.1


def test_scm_stable_and_persistent():
    rng = np.random.default_rng(2)
    out = sample_scm_batch([Context(512, "H", [24.0, 168.0]) for _ in range(64)], rng)
    X = np.array([o[0] for o in out])
    assert np.isfinite(X).all()
    assert not any(o[1]["saturated"] for o in out)
    ac1 = [np.corrcoef(x[1:], x[:-1])[0, 1] for x in X]
    assert np.median(ac1) > 0.5


@pytest.mark.parametrize("flag", ["use_drivers", "use_regimes", "use_interventions", "use_hetero",
                                  "use_nonlinear", "use_instantaneous", "use_seasonal_ar"])
def test_scm_ablations_run(flag):
    cfg = SCMConfig(**{flag: False})
    out = sample_scm_batch([Context(256, "D", [7.0]) for _ in range(16)], np.random.default_rng(3), cfg)
    assert all(np.isfinite(o[0]).all() for o in out)


def test_reproducible_and_job_independent():
    cfg = GeneratorConfig(length=256)
    a = HybridGenerator(cfg, seed=7).generate(150)
    b = HybridGenerator(cfg, seed=7).generate(150, n_jobs=2)
    assert len(a) == len(b) == 150
    for x, y in zip(a, b):
        assert x["family"] == y["family"]
        np.testing.assert_array_equal(x["target"], y["target"])


def test_every_family_and_finite_output():
    for fam in ["temporal_scm", "gp", "cauker_static", "ode", "symbolic", "primitive",
                "intermittent", "mixup", "kernelsynth", "cauker"]:
        recs = HybridGenerator(GeneratorConfig(length=200, family_weights={fam: 1.0}), seed=0).generate(5)
        assert len(recs) == 5, fam
        for r in recs:
            assert len(r["target"]) == 200 and np.isfinite(r["target"]).all(), fam


def test_config_from_dict():
    cfg = GeneratorConfig.from_dict({"family_weights": {"temporal_scm": 1.0}, "replace_family_weights": True, "scm": {"use_regimes": False},
                                     "length": [128, 256]})
    assert "gp" not in cfg.family_weights and cfg.scm.use_regimes is False and cfg.length == (128, 256)


def test_config_update_semantics():
    cfg = GeneratorConfig.from_dict({"family_weights": {"ode": 0.0}})
    assert cfg.family_weights["ode"] == 0.0 and cfg.family_weights["temporal_scm"] > 0

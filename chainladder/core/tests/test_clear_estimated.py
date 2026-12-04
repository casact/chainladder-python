import numpy as np
import pytest

import chainladder as cl

PROCESS_SETTINGS = ["random_state", "process_dist", "scale_"]


@pytest.fixture
def sims():
    tri = cl.load_sample("genins")
    return cl.BootstrapODPSample(n_sims=20, random_state=42).fit_transform(tri)


@pytest.mark.parametrize(
    "derive",
    [
        lambda t: t * 1000,
        lambda t: t + t,
        lambda t: t - 1,
        lambda t: t / 2,
        lambda t: -t,
        lambda t: abs(t),
        lambda t: t**1,
        lambda t: round(t, 0),
        lambda t: 1 / t,
        lambda t: t.sum(),
        lambda t: t.mean(),
        lambda t: t.quantile(0.5),
    ],
    ids=[
        "mul",
        "add",
        "sub",
        "truediv",
        "neg",
        "abs",
        "pow",
        "round",
        "rtruediv",
        "sum",
        "mean",
        "quantile",
    ],
)
def test_derived_bootstrap_triangle_drops_process_settings(sims, derive):
    out = derive(sims)
    assert not any(name in vars(out) for name in PROCESS_SETTINGS)
    assert all(name in vars(sims) for name in PROCESS_SETTINGS)


def test_scaled_and_summed_sims_fit_without_process_variance(sims):
    assert cl.Chainladder().fit(sims).process_variance_ is not None
    assert cl.Chainladder().fit(sims * 1000).process_variance_ is None
    model = cl.Chainladder().fit(sims.sum())
    assert model.process_variance_ is None
    assert model.ultimate_.shape == (1, 1, 10, 1)


def test_groupby_sum_drops_estimates():
    clrd = cl.load_sample("clrd")["CumPaidLoss"]
    dev = cl.Development().fit_transform(clrd)
    assert "ldf_" not in dev.groupby("LOB").sum()


def test_development_arithmetic_drops_estimates_and_keeps_properties():
    dev = cl.Development().fit_transform(cl.load_sample("raa"))
    stored = ["ldf_", "sigma_", "std_err_", "average_", "w_", "group_index"]
    doubled = dev + dev
    assert not any(name in vars(doubled) for name in stored)
    assert all(name in vars(dev) for name in stored)
    assert np.allclose(dev.cdf_.values, cl.Development().fit(dev).cdf_.values)
    with pytest.raises(AttributeError):
        _ = doubled.cdf_


def test_copy_keeps_estimates():
    dev = cl.Development().fit_transform(cl.load_sample("raa"))
    assert "ldf_" in dev.copy()


def test_clear_estimated_attributes_skips_missing_names():
    raa = cl.load_sample("raa")
    before = dict(vars(raa))
    out = raa.copy().clear_estimated_attributes()
    assert set(vars(out)) == set(before)


def test_disposal_rate_output_drops_disposal_estimates():
    raa = cl.load_sample("raa")
    ult = cl.Chainladder().fit(raa).ultimate_
    out = cl.DisposalRate().fit_transform(raa, sample_weight=ult)
    assert "_disposal_rate_" in vars(out)
    doubled = out * 2
    assert "_disposal_rate_" not in vars(doubled)
    assert "disposal_w_" not in vars(doubled)
    assert "_disposal_rate_" in vars(out)


@pytest.mark.parametrize(
    "method, needs_weight",
    [
        (cl.Chainladder(), False),
        (cl.BornhuetterFerguson(apriori=0.9), True),
        (cl.Benktander(n_iters=2), True),
        (cl.CapeCod(), True),
    ],
    ids=["Chainladder", "BornhuetterFerguson", "Benktander", "CapeCod"],
)
def test_predict_keeps_process_variance_on_sims(sims, method, needs_weight):
    kw = {"sample_weight": sims.latest_diagonal * 0 + 8_000_000} if needs_weight else {}
    fit = method.fit(sims, **kw)
    pred = fit.predict(sims, **kw)
    assert pred.process_variance_ is not None
    assert np.allclose(
        np.nan_to_num(pred.ultimate_.values), np.nan_to_num(fit.ultimate_.values)
    )

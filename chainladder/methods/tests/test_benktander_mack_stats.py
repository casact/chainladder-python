"""
Tests for ``mack_stats`` on Benktander and BornhuetterFerguson.

The reference values come from Mack (2008), "The Prediction Error of
Bornhuetter/Ferguson", ASTIN Bulletin 38(1), Section 6, Tables 1 and 2. The
triangle is the incremental paid triangle of Exhibit A in Mack (2006),
"Parameter Estimation for Bornhuetter/Ferguson", CAS Forum Fall 2006.
"""

import numpy as np
import pandas as pd
import pytest

import chainladder as cl


PAID = [
    [234, 4643, 6249, 3530, 6539, 2737, 2546, 1815, 335, 110, 18, 26, -1],
    [1994, 4936, 4825, 6180, 7659, 1951, 5110, 611, 776, 409, 48, 1327],
    [-75, 3208, 7853, 7127, 5360, 3876, 3426, 1440, 1283, 67, 1616],
    [236, 2202, 4125, 5003, 4189, 9064, 2202, 2064, 3244, 1179],
    [976, 4719, 9397, 13253, 6106, 4975, 3049, 4719, 2715],
    [-730, 3353, 12904, 10642, 16491, 8886, 7228, 8512],
    [539, 5238, 14901, 24865, 20274, 17769, 32934],
    [725, 14900, 34676, 43595, 52621, 27480],
    [312, 6442, 43596, 88702, 38812],
    [2988, 9921, 20357, 34585],
    [260, 7181, 22202],
    [994, 3049],
    [2411],
]
PRIOR = np.array([
    32299.9,
    40279.1,
    40634.6,
    39604.3,
    58440.6,
    81346.9,
    163258.7,
    268150.6,
    331893.1,
    193519.8,
    169559.7,
    157381.6,
    156150.7,
])
# Table 1, first block
Y_SELECTED = [
    0.006,
    0.045,
    0.127,
    0.190,
    0.150,
    0.106,
    0.124,
    0.080,
    0.050,
    0.037,
    0.021,
    0.015,
    0.014,
    0.035,
]
S2_SELECTED = [
    12.6,
    97.4,
    80.3,
    359.7,
    204.6,
    111.6,
    284.0,
    69.7,
    35.9,
    39.4,
    30.0,
    25.0,
    20.0,
    35.0,
]
S2_RAW = [12.6, 97.4, 80.3, 359.7, 204.6, 111.6, 284.0, 69.7, 35.9, 39.4, 21.8, 19.5]
# Table 2, block Bornh/Ferg 1
RESERVE = [
    1130,
    1974,
    2601,
    3366,
    7130,
    13992,
    41141,
    100825,
    159972,
    122305,
    139378,
    149355,
    155214,
]
PRED_ERR = [
    1175,
    1907,
    2302,
    2602,
    3892,
    5280,
    9789,
    17364,
    23225,
    18186,
    20097,
    20703,
    21413,
]
ESTIM_ERR = [
    500,
    1193,
    1432,
    1554,
    2532,
    3578,
    7362,
    12528,
    17985,
    12854,
    14068,
    14993,
    15527,
]
PROC_ERR = [
    1063,
    1488,
    1803,
    2087,
    2955,
    3883,
    6453,
    12023,
    14695,
    12865,
    14353,
    14277,
    14746,
]


@pytest.fixture
def exhibit_a():
    rows = [
        {"origin": 1992 + i, "development": 1992 + i + k, "paid": v}
        for i, row in enumerate(PAID)
        for k, v in enumerate(row)
    ]
    tri = cl.Triangle(
        pd.DataFrame(rows),
        origin="origin",
        development="development",
        columns="paid",
        cumulative=False,
    ).incr_to_cum()
    z = np.cumsum(Y_SELECTED)
    dev = cl.DevelopmentConstant(
        patterns={12 * (k + 1): 1 / z[k] for k in range(13)}, style="cdf"
    ).fit_transform(tri)
    prior = tri.latest_diagonal * 0 + PRIOR[:, None]
    return dev, prior


def test_formulas_reproduce_table_2_from_the_table_1_selections():
    y = np.array(Y_SELECTED)
    s2 = np.array(S2_SELECTED)
    weight = np.array([PRIOR[: 13 - k].sum() for k in range(13)])
    var_y = np.append(s2[:13] / weight, 0.015**2)
    latest = np.arange(12, -1, -1)
    proc, est, _, _ = cl.Benktander._mack_bf_msep(PRIOR, latest, y, s2, var_y, 0.10)
    reserve = PRIOR * (1 - np.cumsum(y)[latest])
    np.testing.assert_allclose(reserve, RESERVE, atol=1)
    np.testing.assert_allclose(np.sqrt(proc), PROC_ERR, atol=1)
    np.testing.assert_allclose(np.sqrt(est), ESTIM_ERR, atol=1)
    np.testing.assert_allclose(np.sqrt(proc + est), PRED_ERR, atol=1)


def test_fit_estimates_the_raw_variance_parameters(exhibit_a):
    dev, prior = exhibit_a
    model = cl.BornhuetterFerguson(
        mack_stats=True, apriori_cv=0.10, tail_cv=0.015 / 0.035
    )
    model.fit(dev, sample_weight=prior)
    np.testing.assert_allclose(model.ibnr_.values[0, 0, :, 0], RESERVE, atol=1)
    np.testing.assert_allclose(model.bf_sigma2_.values[0, 0, 0, :12], S2_RAW, atol=0.05)
    # Mack replaced s2 for ages 11 to 14 by judgment. The estimation error of
    # 1992 and of 1997 onward does not depend on those ages.
    keep = [0, 5, 6, 7, 8, 9, 10, 11, 12]
    est = model.parameter_risk_.values[0, 0, keep, 0]
    np.testing.assert_allclose(est, np.array(ESTIM_ERR)[keep], atol=1)
    total = model.total_mack_std_err_.values[0, 0] ** 2
    parts = model.total_process_risk_.values[0, 0, 0, 0] ** 2
    parts += model.total_parameter_risk_.values[0, 0, 0, 0] ** 2
    assert total == pytest.approx(parts)
    assert model.total_process_risk_.values[0, 0, 0, 0] ** 2 == pytest.approx(
        (model.process_risk_.values[0, 0, :, 0] ** 2).sum()
    )


def test_bornhuetter_ferguson_and_benktander_agree(exhibit_a):
    dev, prior = exhibit_a
    kw = dict(mack_stats=True, apriori_cv=0.1)
    bf = cl.BornhuetterFerguson(**kw).fit(dev, sample_weight=prior)
    bk = cl.Benktander(n_iters=1, **kw).fit(dev, sample_weight=prior)
    np.testing.assert_allclose(bf.mack_std_err_.values, bk.mack_std_err_.values)
    np.testing.assert_allclose(
        bf.total_mack_std_err_.values, bk.total_mack_std_err_.values
    )


def test_default_leaves_the_results_alone(raa):
    prior = raa.latest_diagonal * 0 + 40_000
    plain = cl.BornhuetterFerguson(apriori=0.7).fit(raa, sample_weight=prior)
    flagged = cl.BornhuetterFerguson(apriori=0.7, mack_stats=True).fit(
        raa, sample_weight=prior
    )
    assert not hasattr(plain, "mack_std_err_")
    assert not hasattr(plain, "bf_sigma2_")
    np.testing.assert_array_equal(plain.ultimate_.values, flagged.ultimate_.values)


def test_mack_stats_needs_one_iteration(raa):
    prior = raa.latest_diagonal * 0 + 40_000
    with pytest.raises(ValueError, match="n_iters=1"):
        cl.Benktander(n_iters=2, mack_stats=True).fit(raa, sample_weight=prior)


@pytest.mark.parametrize("name", ["apriori_cv", "tail_cv"])
def test_negative_cv_is_rejected(raa, name):
    prior = raa.latest_diagonal * 0 + 40_000
    with pytest.raises(ValueError, match=name):
        cl.BornhuetterFerguson(mack_stats=True, **{name: -0.1}).fit(
            raa, sample_weight=prior
        )


def test_apriori_cv_raises_only_the_parameter_risk(raa):
    prior = raa.latest_diagonal * 0 + 40_000
    low = cl.BornhuetterFerguson(mack_stats=True).fit(raa, sample_weight=prior)
    high = cl.BornhuetterFerguson(mack_stats=True, apriori_cv=0.2).fit(
        raa, sample_weight=prior
    )
    np.testing.assert_allclose(low.process_risk_.values, high.process_risk_.values)
    lo = low.parameter_risk_.values[0, 0, 1:, 0]
    hi = high.parameter_risk_.values[0, 0, 1:, 0]
    ibnr = low.ibnr_.values[0, 0, 1:, 0]
    # With apriori_cv=0 the parameter risk comes from the pattern alone.
    assert (lo > 0).all()
    # est = (U**2 + se**2) * var_z + se**2 * (1 - z)**2 with se = cv * U and
    # ibnr = U * (1 - z), so the apriori_cv=0 fit fixes the apriori_cv=0.2 one.
    np.testing.assert_allclose(hi**2, (1 + 0.2**2) * lo**2 + (0.2 * ibnr) ** 2)


def test_late_origins_with_no_losses_keep_their_age(raa):
    tri = raa.copy()
    tri.values = np.where(np.arange(10)[:, None] >= 8, np.nan, raa.values)
    prior = raa.latest_diagonal * 0 + 40_000
    model = cl.BornhuetterFerguson(mack_stats=True).fit(tri, sample_weight=prior)
    s2 = model.bf_sigma2_.values[0, 0, 0]
    process = model.process_risk_.values[0, 0, -2:, 0]
    expected = np.sqrt(40_000 * np.array([s2[2:].sum(), s2[1:].sum()]))
    np.testing.assert_allclose(process, expected)


def test_multi_index_fit_matches_each_lob_alone(clrd):
    lob = clrd.groupby("LOB").sum()
    tri, prem = lob["CumPaidLoss"], lob["EarnedPremDIR"].latest_diagonal
    kwargs = dict(apriori=0.7, mack_stats=True, apriori_cv=0.1)
    model = cl.BornhuetterFerguson(**kwargs).fit(tri, sample_weight=prem)
    assert model.total_mack_std_err_.shape == (6, 1)
    assert np.isfinite(model.total_mack_std_err_.values).all()
    for i in range(tri.shape[0]):
        alone = cl.BornhuetterFerguson(**kwargs).fit(
            tri.iloc[i], sample_weight=prem.iloc[i]
        )
        for name in (
            "process_risk_",
            "parameter_risk_",
            "mack_std_err_",
            "bf_sigma2_",
        ):
            np.testing.assert_allclose(
                getattr(model, name).values[i : i + 1],
                getattr(alone, name).values,
                err_msg=name,
            )
        np.testing.assert_allclose(
            model.total_mack_std_err_.values[i],
            alone.total_mack_std_err_.values[0],
        )


def test_total_is_nan_when_an_origin_has_no_estimate(clrd):
    tri = clrd["CumPaidLoss"].iloc[:1]
    prior = clrd["EarnedPremDIR"].iloc[:1].latest_diagonal
    model = cl.BornhuetterFerguson(apriori=0.7, mack_stats=True).fit(
        tri, sample_weight=prior
    )
    assert np.isnan(model.total_mack_std_err_.values).all()

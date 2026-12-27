import warnings

import numpy as np
import chainladder as cl
import pytest

abc = cl.load_sample("abc")


def test_basic_bz():
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(origin)+C(development)")
            .fit(abc)
            .coef_.T.values,
            3,
        ).flatten()
        == np.array([
            11.837,
            0.179,
            0.345,
            0.378,
            0.405,
            0.427,
            0.431,
            0.66,
            0.963,
            1.157,
            1.278,
            0.251,
            -0.056,
            -0.449,
            -0.829,
            -1.169,
            -1.508,
            -1.798,
            -2.023,
            -2.238,
            -2.428,
        ])
    )


def test_multiple_triangle_exception():
    d = cl.load_sample("usauto")
    with pytest.raises(ValueError):
        cl.BarnettZehnwirth(formula="C(origin)+C(development)").fit(d)


def test_drops():
    """
    this function tests the passing in a basic drop_valuation
    """
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(development)", drop_valuation="1979")
            .fit_transform(abc)
            .ldf_.values,
            3,
        )
        == np.around(
            cl
            .BarnettZehnwirth(
                formula="C(development)",
                drop=[("1977", 36), ("1978", 24), ("1979", 12)],
            )
            .fit_transform(abc)
            .ldf_.values,
            3,
        )
    )
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(development)", drop_valuation="1979")
            .fit(abc)
            .triangle_ml_.values,
            3,
        )
        == np.around(
            cl
            .BarnettZehnwirth(
                formula="C(development)",
                drop=[("1977", 36), ("1978", 24), ("1979", 12)],
            )
            .fit(abc)
            .triangle_ml_.values,
            3,
        )
    )
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(development)", drop_valuation="1979")
            .fit(abc)
            .ldf_.values,
            3,
        )
        == np.around(
            cl
            .BarnettZehnwirth(
                formula="C(development)",
                drop=[("1977", 36), ("1978", 24), ("1979", 12)],
            )
            .fit(abc)
            .ldf_.values,
            3,
        )
    )


def test_bz_2008():
    """
    this function tests the drop parameter by recreating the example in the 2008 BZ paper, section 4.1
    """
    exposure = np.array([
        [2.2],
        [2.4],
        [2.2],
        [2.0],
        [1.9],
        [1.6],
        [1.6],
        [1.8],
        [2.2],
        [2.5],
        [2.6],
    ])
    abc_adj = abc / exposure

    origin_buckets = [0, 2, 3, 5]
    dev_buckets = [0, 1, 2, 5, 7, 10]
    val_buckets = [0, 7, 8, 11]

    model = cl.BarnettZehnwirth(
        drop=("1982", 72), alpha=origin_buckets, gamma=dev_buckets, iota=val_buckets
    ).fit(abc_adj)
    assert np.all(
        np.around(model.coef_.values, 4).flatten()
        == np.array([
            11.1579,
            0.1989,
            0.0703,
            0.0919,
            0.1871,
            -0.3771,
            -0.4465,
            -0.3727,
            -0.3154,
            0.0432,
            0.0858,
            0.1464,
        ])
    )


def _with_incrementals(tri, inc):
    out = tri.copy()
    out.values = np.cumsum(inc, axis=1)[None, None] * tri.nan_triangle[None, None]
    return out


def test_nonpositive_incrementals_excluded():
    """
    Negative and zero incrementals must be excluded with a warning instead of
    being filled with 0.0 (log 1) and given weight 1.0 (#1765).
    """
    raa = cl.load_sample("raa")
    formula = "C(origin)+C(development)"

    with pytest.warns(UserWarning, match="excluded 1 non-positive"):
        bz_neg = cl.BarnettZehnwirth(formula=formula).fit(raa)
    d = bz_neg.model_.df_
    row_neg = d[(d.origin == 1) & (d.development == 84)]
    assert bz_neg.model_.weight_[row_neg.index].tolist() == [0.0]
    bz_neg_drop = cl.BarnettZehnwirth(formula=formula, drop=("1982", 84)).fit(raa)
    np.testing.assert_allclose(bz_neg.coef_.values, bz_neg_drop.coef_.values)

    inc = np.nan_to_num(raa.cum_to_incr().values[0, 0])
    inc[2, 3] = 0.0
    t_zero = _with_incrementals(raa, inc)
    with pytest.warns(UserWarning, match="excluded 2 non-positive"):
        bz_zero = cl.BarnettZehnwirth(formula=formula).fit(t_zero)
    d_zero = bz_zero.model_.df_
    row_zero = d_zero[(d_zero.origin == 2) & (d_zero.development == 48)]
    assert bz_zero.model_.weight_[row_zero.index].tolist() == [0.0]
    bz_zero_drop = cl.BarnettZehnwirth(
        formula=formula, drop=[("1982", 84), ("1983", 48)]
    ).fit(t_zero)
    np.testing.assert_allclose(bz_zero.coef_.values, bz_zero_drop.coef_.values)


def test_nonpositive_excluded_with_sample_weight():
    raa = cl.load_sample("raa")
    sw = raa.copy()
    sw.values = np.ones_like(raa.values)
    sw.values[0, 0, 1, 6] = np.nan
    with pytest.warns(UserWarning, match="excluded 1 non-positive"):
        bz = cl.BarnettZehnwirth(formula="C(origin)+C(development)").fit(
            raa, sample_weight=sw
        )
    d = bz.model_.df_
    row_neg = d[(d.origin == 1) & (d.development == 84)]
    assert bz.model_.weight_[row_neg.index].tolist() == [0.0]


def test_all_ones_origin_and_zero_log_cumsum_retained():
    """
    Origins whose incrementals are all 1 (or whose log-incrementals sum to 0)
    must remain in model_.df_ and ldf_ instead of being dropped by
    incr_to_cum's zero-to-NaN conversion (#1765).
    """
    raa = cl.load_sample("raa")
    formula = "C(origin)+C(development)"
    inc = np.nan_to_num(raa.cum_to_incr().values[0, 0])
    inc[9, 0] = 1.0
    t_one = _with_incrementals(raa, inc)

    with pytest.warns(UserWarning, match="excluded 1 non-positive"):
        bz = cl.BarnettZehnwirth(formula=formula).fit(t_one)
    d = bz.model_.df_
    assert len(d) == int(np.nansum(raa.nan_triangle))
    assert int((bz.model_.weight_ > 0).sum()) == int(np.nansum(raa.nan_triangle)) - 1
    row_1990 = d[(d.origin == 9) & (d.development == 12)]
    assert row_1990["values"].tolist() == [0.0]
    assert bz.model_.weight_[row_1990.index].tolist() == [1.0]

    transformed = bz.transform(t_one)
    assert transformed.ldf_.shape[2] == t_one.shape[2]
    ibnr_1990 = cl.Chainladder().fit(transformed).ibnr_.values[0, 0, -1, 0]
    assert np.isfinite(ibnr_1990) and ibnr_1990 > 0

    inc_multi = np.nan_to_num(raa.cum_to_incr().values[0, 0])
    inc_multi[8, :2] = 1.0
    t_multi = _with_incrementals(raa, inc_multi)
    with pytest.warns(UserWarning, match="excluded 1 non-positive"):
        bz_multi = cl.BarnettZehnwirth(formula=formula).fit(t_multi)
    d_multi = bz_multi.model_.df_
    rows_1989 = d_multi[d_multi.origin == 8]
    assert rows_1989["values"].tolist() == [0.0, 0.0]
    assert bz_multi.model_.weight_[rows_1989.index].tolist() == [1.0, 1.0]

    inc_cancel = np.nan_to_num(raa.cum_to_incr().values[0, 0])
    inc_cancel[8, 0] = 2.0
    inc_cancel[8, 1] = 0.5
    t_cancel = _with_incrementals(raa, inc_cancel)
    with pytest.warns(UserWarning, match="excluded 1 non-positive"):
        bz_cancel = cl.BarnettZehnwirth(formula=formula).fit(t_cancel)
    d_cancel = bz_cancel.model_.df_
    rows_cancel = d_cancel[d_cancel.origin == 8]
    assert len(rows_cancel) == 2
    assert bz_cancel.model_.weight_[rows_cancel.index].tolist() == [1.0, 1.0]


def test_no_warning_when_all_positive():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cl.BarnettZehnwirth(formula="C(origin)+C(development)").fit(abc)
    assert not any("non-positive incremental" in str(w.message) for w in caught)


def test_nonpositive_after_zero_log_prefix_and_first_age_retained():
    """
    Observed non-positive cells whose cumulative log-sum is 0 (e.g. [1.0, 0.0])
    or that sit at the first development age (e.g. youngest origin negative)
    must remain in model_.df_ with weight 0 so ldf_ keeps every origin (#1765).
    """
    raa = cl.load_sample("raa")
    formula = "C(origin)+C(development)"
    n_cells = int(np.nansum(raa.nan_triangle))

    inc_two_zero = np.nan_to_num(raa.cum_to_incr().values[0, 0])
    inc_two_zero[8, :2] = [2.0, 0.0]
    t_two_zero = _with_incrementals(raa, inc_two_zero)
    with pytest.warns(UserWarning, match="excluded 2 non-positive"):
        bz_two = cl.BarnettZehnwirth(formula=formula).fit(t_two_zero)
    ibnr_two = (
        cl.Chainladder().fit(bz_two.transform(t_two_zero)).ibnr_.values[0, 0, 8, 0]
    )

    inc_one_zero = np.nan_to_num(raa.cum_to_incr().values[0, 0])
    inc_one_zero[8, :2] = [1.0, 0.0]
    t_one_zero = _with_incrementals(raa, inc_one_zero)
    with pytest.warns(UserWarning, match="excluded 2 non-positive"):
        bz_one = cl.BarnettZehnwirth(formula=formula).fit(t_one_zero)
    d_one = bz_one.model_.df_
    assert len(d_one) == n_cells
    row_1989_24 = d_one[(d_one.origin == 8) & (d_one.development == 24)]
    assert bz_one.model_.weight_[row_1989_24.index].tolist() == [0.0]
    tr_one = bz_one.transform(t_one_zero)
    assert tr_one.ldf_.shape == (1, 1, 10, 9)
    ibnr_one = cl.Chainladder().fit(tr_one).ibnr_.values[0, 0, 8, 0]
    assert np.isfinite(ibnr_one)
    np.testing.assert_allclose(ibnr_one, 0.5 * ibnr_two, rtol=1e-6)

    inc_neg_youngest = np.nan_to_num(raa.cum_to_incr().values[0, 0])
    inc_neg_youngest[9, 0] = -50.0
    t_neg_youngest = _with_incrementals(raa, inc_neg_youngest)
    with pytest.warns(UserWarning, match="excluded 2 non-positive"):
        bz_neg = cl.BarnettZehnwirth(formula=formula).fit(t_neg_youngest)
    assert len(bz_neg.model_.df_) == n_cells
    row_1990 = bz_neg.model_.df_[
        (bz_neg.model_.df_.origin == 9) & (bz_neg.model_.df_.development == 12)
    ]
    assert bz_neg.model_.weight_[row_1990.index].tolist() == [0.0]
    assert bz_neg.ldf_.shape == (1, 1, 10, 9)
    assert bz_neg.transform(t_neg_youngest).ldf_.shape == (1, 1, 10, 9)

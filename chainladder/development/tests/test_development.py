from __future__ import annotations

import warnings

from typing import TYPE_CHECKING

import numpy as np
import pytest

import chainladder as cl

if TYPE_CHECKING:
    from chainladder import Triangle


class _FutureDevelopment(cl.TriangleWeight):
    """
    An internal class to assist with the testing of the TriangleWeight utility class
    """

    def __init__(self, dev):
        super().__init__(
            n_periods=dev.n_periods,
            drop=dev.drop,
            drop_high=dev.drop_high,
            drop_low=dev.drop_low,
            preserve=dev.preserve,
            drop_valuation=dev.drop_valuation,
            drop_above=dev.drop_above,
            drop_below=dev.drop_below,
        )
        self.average = dev.average
        self.dev = dev

    def fit(self, X, y: None = None, sample_weight: None = None):
        if hasattr(X, "age_to_age"):
            # following precedent set by _set_fit_groups() from DevelopmentBase to force triangle to be dense
            backend = "numpy" if X.array_backend in ["sparse", "numpy"] else "cupy"
            obj = X.set_backend(backend)
            super().fit(obj.incr_to_cum().age_to_age)
            xp = obj.get_array_module()
            indices = obj.values.shape[0]
            columns = obj.values.shape[1]
            origins = obj.age_to_age.values.shape[2]
            reg_x = obj.incr_to_cum().values[..., :origins, :-1]
            reg_y = obj.incr_to_cum().values[..., :origins, 1:]
            dev_len = reg_x.shape[3]
            average_param = self._cascade_param(dev_len, self.average, "volume")
            average_param = np.tile(average_param, (indices, columns, 1, 1))
            params = cl.WeightedRegression(axis=2, thru_orig=True, xp=xp).fit(
                reg_x, reg_y, self.w_.values, average_param
            )
            self.ldf_ = self.dev._param_property(obj, params.slope_.swapaxes(2, 3), 0)
        return self


def test_full_slice(genins):
    dev1 = cl.Development()
    dev2 = cl.Development(n_periods=1000)
    assert dev1.fit_transform(genins).ldf_.equals(dev2.fit_transform(genins).ldf_)
    assert dev1.fit_transform(genins).ldf_.equals(
        _FutureDevelopment(dev1).fit(genins).ldf_
    )
    assert (
        _FutureDevelopment(dev1)
        .fit(genins)
        .ldf_.equals(_FutureDevelopment(dev2).fit(genins).ldf_)
    )


def test_full_slice2(genins):
    dev1 = cl.Development()
    dev2 = cl.Development(n_periods=[1000] * (genins.shape[3] - 1))
    assert dev1.fit_transform(genins).ldf_.equals(dev2.fit_transform(genins).ldf_)
    assert dev1.fit_transform(genins).ldf_.equals(
        _FutureDevelopment(dev1).fit(genins).ldf_
    )
    assert (
        _FutureDevelopment(dev1)
        .fit(genins)
        .ldf_.equals(_FutureDevelopment(dev2).fit(genins).ldf_)
    )


def test_drop1(raa):
    dev1 = cl.Development(drop=("1982", 12))
    dev2 = cl.Development(drop_high=[True] + [False] * 8)
    assert (
        dev1.fit(raa).ldf_.values[0, 0, 0, 0] == dev2.fit(raa).ldf_.values[0, 0, 0, 0]
    )
    assert (
        dev1.fit_transform(raa).ldf_.values[0, 0, 0, 0]
        == _FutureDevelopment(dev1).fit(raa).ldf_.values[0, 0, 0, 0]
    )
    assert (
        _FutureDevelopment(dev1).fit(raa).ldf_.values[0, 0, 0, 0]
        == _FutureDevelopment(dev2).fit(raa).ldf_.values[0, 0, 0, 0]
    )


def test_drop2(raa):
    dev1 = cl.Development(drop_valuation="1981")
    dev2 = cl.Development(drop_low=[True] + [False] * 8)
    assert (
        dev1.fit(raa).ldf_.values[0, 0, 0, 0] == dev2.fit(raa).ldf_.values[0, 0, 0, 0]
    )
    assert (
        dev1.fit_transform(raa).ldf_.values[0, 0, 0, 0]
        == _FutureDevelopment(dev1).fit(raa).ldf_.values[0, 0, 0, 0]
    )
    assert (
        _FutureDevelopment(dev1).fit(raa).ldf_.values[0, 0, 0, 0]
        == _FutureDevelopment(dev2).fit(raa).ldf_.values[0, 0, 0, 0]
    )


def test_n_periods():
    d = cl.load_sample("usauto")["incurred"]
    xp = np if d.array_backend == "sparse" else d.get_array_module()
    dev = cl.Development(n_periods=3, average="volume")
    assert xp.all(
        xp.around(
            xp.unique(
                dev.fit(d).ldf_.values,
                axis=-2,
            ),
            3,
        ).flatten()
        == xp.array([1.164, 1.056, 1.027, 1.012, 1.005, 1.003, 1.002, 1.001, 1.0])
    )
    assert dev.fit_transform(d).ldf_.equals(_FutureDevelopment(dev).fit(d).ldf_)


def test_drophighlow(raa):
    dev = cl.Development(drop_high=0)
    lhs = np.round(dev.fit(raa).cdf_.values, 4).flatten()
    rhs = np.array([
        8.9202,
        2.974,
        1.8318,
        1.4414,
        1.2302,
        1.1049,
        1.0604,
        1.0263,
        1.0092,
    ])
    assert np.all(lhs == rhs)
    assert dev.fit_transform(raa).ldf_.equals(_FutureDevelopment(dev).fit(raa).ldf_)

    dev = cl.Development(drop_high=[True, False, True, False])
    lhs = np.round(dev.fit(raa).cdf_.values, 4).flatten()
    rhs = np.array([
        8.0595,
        2.8613,
        1.7624,
        1.4414,
        1.2302,
        1.1049,
        1.0604,
        1.0263,
        1.0092,
    ])
    assert np.all(lhs == rhs)
    assert dev.fit_transform(raa).ldf_.equals(_FutureDevelopment(dev).fit(raa).ldf_)

    dev = cl.Development(drop_high=[2, 3, 3, 3], drop_low=[0, 1, 0], preserve=2)
    tr = dev.fit_transform(raa)
    tw = _FutureDevelopment(dev).fit(raa)
    lhs = np.round(tr.cdf_.values, 4).flatten()
    rhs = np.array([
        5.7403,
        2.2941,
        1.5617,
        1.3924,
        1.2302,
        1.1049,
        1.0604,
        1.0263,
        1.0092,
    ])
    assert np.all(lhs == rhs)
    assert tr.ldf_.equals(tw.ldf_)

    dev = cl.Development(drop_high=1)
    tr = dev.fit_transform(raa)
    tw = _FutureDevelopment(dev).fit(raa)
    lhs = np.round(tr.cdf_.values, 4).flatten()
    rhs = np.array([
        7.2190,
        2.5629,
        1.6592,
        1.3570,
        1.1734,
        1.0669,
        1.0419,
        1.0121,
        1.0092,
    ])
    assert np.all(lhs == rhs)
    assert tr.ldf_.equals(tw.ldf_)

    dev = cl.Development(drop_high=1, drop_low=1)
    tr = dev.fit_transform(raa)
    tw = _FutureDevelopment(dev).fit(raa)
    lhs = np.round(tr.cdf_.values, 4).flatten()
    rhs = np.array([
        9.0982,
        2.8731,
        1.8320,
        1.4713,
        1.2522,
        1.0963,
        1.0604,
        1.0263,
        1.0092,
    ])
    assert np.all(lhs == rhs)
    assert tr.ldf_.equals(tw.ldf_)

    dev = cl.Development(drop_high=[2, 1, 1], drop_low=1)
    tr = dev.fit_transform(raa)
    tw = _FutureDevelopment(dev).fit(raa)
    lhs = np.round(tr.cdf_.values, 4).flatten()
    rhs = np.array([
        8.4905,
        3.0589,
        1.9504,
        1.5664,
        1.3142,
        1.1403,
        1.0822,
        1.0426,
        1.0092,
    ])
    assert np.all(lhs == rhs)
    assert tr.ldf_.equals(tw.ldf_)

    dev = cl.Development(drop_high=1, drop_low=1, n_periods=5)
    tr = dev.fit_transform(raa)
    tw = _FutureDevelopment(dev).fit(raa)
    lhs = np.round(tr.cdf_.values, 4).flatten()
    rhs = np.array([
        16.3338,
        3.2092,
        1.8124,
        1.4793,
        1.2522,
        1.0963,
        1.0604,
        1.0263,
        1.0092,
    ])
    assert np.all(lhs == rhs)
    assert tr.ldf_.equals(tw.ldf_)


def test_drophighlow_inequal(prism, atol):
    tri = prism["Paid"].sum().grain("OYDQ")
    dev0 = cl.Development()
    dev1 = cl.Development(drop_high=True)
    dev2 = cl.Development(drop_low=True)
    no_drop = dev0.fit_transform(tri).cdf_.to_frame().values
    drop_high = dev1.fit_transform(tri).cdf_.to_frame().values
    drop_low = dev2.fit_transform(tri).cdf_.to_frame().values
    assert (drop_low >= no_drop).all()
    assert (no_drop >= drop_high).all()
    assert (
        _FutureDevelopment(dev2).fit(tri).ldf_.values
        >= _FutureDevelopment(dev0).fit(tri).ldf_.values
    ).all()
    assert (
        _FutureDevelopment(dev0).fit(tri).ldf_.values
        >= _FutureDevelopment(dev1).fit(tri).ldf_.values
    ).all()


class TestDropAboveBelow:
    """Test drop_above and drop_below"""

    def test_dropabove_hardcode1(self, raa: Triangle) -> None:
        """
        Pins drop_above with hardcoded cdf_ results

        Parameters
        ----------
        raa: Triangle
            The raa sample data set fixture

        Returns
        -------
        None
        """
        dev = cl.Development(drop_above=40.0)
        model = dev.fit(raa)
        lhs = np.round(dev.cdf_.values, 4).flatten()
        rhs = np.array([
            8.3771,
            2.9740,
            1.8318,
            1.4414,
            1.2302,
            1.1049,
            1.0604,
            1.0263,
            1.0092,
        ])
        assert np.all(lhs == rhs)
        assert model.ldf_.equals(_FutureDevelopment(dev).fit(raa).ldf_)

    def test_dropabove_hardcode2(self, raa: Triangle) -> None:
        """
        Pins drop_above with hardcoded cdf_ results

        Parameters
        ----------
        raa: Triangle
            The raa sample data set fixture

        Returns
        -------
        None
        """
        dev = cl.Development(drop_above=1.2)
        # the first two columns of raa age-to-age are all above 1.2
        # therefore a drop exclusion warning is expected
        with pytest.warns(UserWarning, match="exclusions have been ignored"):
            model = dev.fit(raa)
            future_model = _FutureDevelopment(dev).fit(raa)
        lhs = np.round(model.cdf_.values, 4).flatten()
        rhs = np.array([
            7.6859,
            2.5625,
            1.5784,
            1.4072,
            1.2302,
            1.1049,
            1.0604,
            1.0263,
            1.0092,
        ])
        assert np.all(lhs == rhs)
        assert model.ldf_.equals(future_model.ldf_)

    def test_dropabovebelow_hardcode1(self, raa: Triangle) -> None:
        """
        Pins drop_above and drop_below with hardcoded cdf_ results

        Parameters
        ----------
        raa: Triangle
            The raa sample data set fixture

        Returns
        -------
        None
        """
        dev = cl.Development(drop_above=1.2, drop_below=1.05)
        # the first two columns of raa age-to-age are all above 1.2
        # therefore a drop exclusion warning is expected
        with pytest.warns(UserWarning, match="exclusions have been ignored"):
            model = dev.fit(raa)
            future_model = _FutureDevelopment(dev).fit(raa)
        lhs = np.round(model.cdf_.values, 4).flatten()
        rhs = np.array([
            8.4983,
            2.8334,
            1.7452,
            1.5560,
            1.3602,
            1.1802,
            1.0604,
            1.0263,
            1.0092,
        ])
        assert np.all(lhs == rhs)
        assert model.ldf_.equals(future_model.ldf_)

    def test_dropbelow_hardcode_multiple1(self, raa: Triangle) -> None:
        """
        Pins supplying list to drop_below with hardcoded cdf_ results

        Parameters
        ----------
        raa: Triangle
            The raa sample data set fixture

        Returns
        -------
        None
        """
        dev = cl.Development(drop_above=[40.0], drop_below=[0.0, 0.0, 1.05, 1.7])
        # the 4th columns of raa age-to-age are all below 1.7
        # therefore a drop exclusion warning is expected
        with pytest.warns(UserWarning, match="exclusions have been ignored"):
            model = dev.fit(raa)
            future_model = _FutureDevelopment(dev).fit(raa)
        lhs = np.round(model.cdf_.values, 4).flatten()
        rhs = np.array([
            8.3771,
            2.9740,
            1.8318,
            1.4414,
            1.2302,
            1.1049,
            1.0604,
            1.0263,
            1.0092,
        ])
        assert np.all(lhs == rhs)
        assert model.ldf_.equals(future_model.ldf_)

    def test_dropbelow_hardcode_multiple2(self, raa: Triangle) -> None:
        """
        Pins supplying list to drop_below with hardcoded cdf_ results

        Parameters
        ----------
        raa: Triangle
            The raa sample data set fixture

        Returns
        -------
        None
        """
        dev = cl.Development(drop_above=[40.0], drop_below=[0.0, 0.0, 1.05, 1.2])
        model = dev.fit(raa)
        lhs = np.round(model.cdf_.values, 4).flatten()
        rhs = np.array([
            8.9773,
            3.1871,
            1.9631,
            1.5447,
            1.2302,
            1.1049,
            1.0604,
            1.0263,
            1.0092,
        ])
        assert np.all(lhs == rhs)
        assert model.ldf_.equals(_FutureDevelopment(dev).fit(raa).ldf_)


def test_drop_valuation_1(raa):
    dev1 = cl.Development(drop_valuation="1981-12-31")
    dev2 = cl.Development(drop_valuation="1982-12-31")
    dev3 = cl.Development(drop_valuation="1983-12-31")
    assert not dev1.fit_transform(raa).cdf_.equals(dev2.fit_transform(raa).cdf_)
    assert not dev2.fit_transform(raa).cdf_.equals(dev3.fit_transform(raa).cdf_)
    assert not dev1.fit_transform(raa).cdf_.equals(dev3.fit_transform(raa).cdf_)
    assert (
        not _FutureDevelopment(dev1)
        .fit(raa)
        .ldf_.equals(_FutureDevelopment(dev2).fit(raa).ldf_)
    )
    assert (
        not _FutureDevelopment(dev2)
        .fit(raa)
        .ldf_.equals(_FutureDevelopment(dev3).fit(raa).ldf_)
    )
    assert (
        not _FutureDevelopment(dev1)
        .fit(raa)
        .ldf_.equals(_FutureDevelopment(dev3).fit(raa).ldf_)
    )


def test_drop_valuation_2(qtr):
    dev1 = cl.Development()
    dev2 = cl.Development(drop_valuation="1995-03-31")
    dev3 = cl.Development(drop_valuation="1995-06-30")
    dev4 = cl.Development(drop_valuation="1995-09-30")
    assert not dev1.fit_transform(qtr["incurred"]).cdf_.equals(
        dev2.fit_transform(qtr["incurred"]).cdf_
    )
    assert not dev1.fit_transform(qtr["incurred"]).cdf_.equals(
        dev3.fit_transform(qtr["incurred"]).cdf_
    )
    assert not dev2.fit_transform(qtr["incurred"]).cdf_.equals(
        dev3.fit_transform(qtr["incurred"]).cdf_
    )
    assert not dev3.fit_transform(qtr["incurred"]).cdf_.equals(
        dev4.fit_transform(qtr["incurred"]).cdf_
    )
    assert (
        not _FutureDevelopment(dev1)
        .fit(qtr["incurred"])
        .ldf_.equals(_FutureDevelopment(dev2).fit(qtr["incurred"]).ldf_)
    )
    assert (
        not _FutureDevelopment(dev1)
        .fit(qtr["incurred"])
        .ldf_.equals(_FutureDevelopment(dev3).fit(qtr["incurred"]).ldf_)
    )
    assert (
        not _FutureDevelopment(dev2)
        .fit(qtr["incurred"])
        .ldf_.equals(_FutureDevelopment(dev3).fit(qtr["incurred"]).ldf_)
    )
    assert (
        not _FutureDevelopment(dev3)
        .fit(qtr["incurred"])
        .ldf_.equals(_FutureDevelopment(dev4).fit(qtr["incurred"]).ldf_)
    )


def test_assymetric_development(qtr, atol):
    quarterly = qtr["paid"]
    xp = np if quarterly.array_backend == "sparse" else quarterly.get_array_module()
    dev1 = cl.Development(n_periods=1, average="simple")
    dev2 = cl.Development(n_periods=1, average="regression")
    assert xp.allclose(
        dev1.fit(quarterly).ldf_.values, dev2.fit(quarterly).ldf_.values, atol=atol
    )
    assert xp.allclose(
        _FutureDevelopment(dev1).fit(quarterly).ldf_.values,
        _FutureDevelopment(dev2).fit(quarterly).ldf_.values,
        atol=atol,
    )


def test_hilo_multiple_indices(clrd):
    tri = clrd.groupby("LOB")["CumPaidLoss"].sum()
    assert (
        cl
        .Development(n_periods=5)
        .fit(tri)
        .ldf_.loc["wkcomp"]
        .equals(cl.Development(n_periods=5).fit(tri.loc["wkcomp"]).ldf_)
    )
    assert (
        cl
        .Development(drop_low=2)
        .fit(tri)
        .ldf_.loc["wkcomp"]
        .equals(cl.Development(drop_low=2).fit(tri.loc["wkcomp"]).ldf_)
    )


def test_new_drop_1(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # n_periods
    compare_new_drop(cl.Development(n_periods=4).fit(clrd), clrd)


def test_new_drop_2(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # single drop and drop_valuation
    compare_new_drop(
        cl.Development(drop=("1992", 12), drop_valuation=1993).fit(clrd), clrd
    )


def test_new_drop_3(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # multiple drop and drop_valuation
    compare_new_drop(
        cl.Development(
            drop=[("1992", 12), ("1996", 24)], drop_valuation=[1993, 1995]
        ).fit(clrd),
        clrd,
    )


def test_new_drop_4(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # drop_hi/low without preserve
    compare_new_drop(cl.Development(drop_high=1, drop_low=1).fit(clrd), clrd)


def test_new_drop_5(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # drop_hi/low without preserve
    dev = cl.Development(drop_high=1, drop_low=1, preserve=3).fit(clrd)
    compare_new_drop(dev, clrd)


def test_new_drop_5a(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # drop_hi/low without preserve
    lhs = (
        cl
        .TriangleWeight(drop_high=1, drop_low=1, preserve=3)
        .fit(X=clrd.age_to_age, sample_weight=clrd.age_to_age)
        .w_.values
    )
    rhs = (
        cl
        .TriangleWeight(
            drop_high=True,
            drop_low=[True, True, True, True, True, True, True, True, True],
            preserve=3,
        )
        .fit(X=clrd.age_to_age, sample_weight=clrd.age_to_age)
        .w_.values
    )
    assert np.array_equal(lhs, rhs, True)


def _holed(raa, n_origins):
    """
    raa with the first development period blanked for n_origins origins, so
    the first age-to-age period is short by that many factors."""
    backend = raa.array_backend
    holed = raa.set_backend("numpy").copy()
    values = holed.values.copy()
    values[0, 0, :n_origins, 0] = np.nan
    holed.values = values
    return holed.set_backend(backend)


def test_drop_warning_is_silent_on_a_full_triangle(raa):
    """
    A triangle with no holes cannot satisfy preserve in its last periods no
    matter what the caller does, so dropping there is expected, not a surprise.
    """
    for preserve in (1, 2, 3):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cl.Development(drop_high=True, drop_low=True, preserve=preserve).fit(raa)


def test_drop_warning_fires_when_the_triangle_has_holes(raa):
    """
    Blank enough origins that the first age-to-age period holds two factors.
    The shape says nine were possible, so dropping one high and one low is a
    request the data cannot meet, which is what the warning is for.
    """
    holed = _holed(raa, 7)
    assert (~np.isnan(holed.link_ratio.values))[0, 0, :, 0].sum() == 2
    with pytest.warns(UserWarning, match="exclusions have been ignored"):
        cl.Development(drop_high=True, drop_low=True).fit(holed)


def test_drop_warning_fires_once_per_fit(raa):
    """
    Development computes the same drops twice, for w_ and for w_v2_. Only
    one of them should reach the caller."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cl.Development(drop_high=True, drop_low=True).fit(_holed(raa, 7))
    hits = [w for w in caught if "exclusions have been ignored" in str(w.message)]
    assert len(hits) == 1, f"expected one warning, got {len(hits)}"


def test_drop_x_warning_needs_something_dropped(raa):
    """
    Thresholds that exclude nothing are not exclusions being ignored."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cl.Development(drop_above=10.0, drop_below=0.0, preserve=3).fit(raa)


def test_drop_warning_silent_on_the_triangle_weight_path(raa):
    """
    TriangleWeight is built directly by Disposal, IncrementalAdditive and
    Learning, none of which go through Development, so it needs the same gate.
    n_periods narrows what a period could hold just as the shape does.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cl.TriangleWeight(n_periods=2, drop_high=1, drop_low=1, preserve=1).fit(
            raa.age_to_age
        )


def test_new_drop_6(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # drop_above/below without preserve
    # many columns of clrd.age_to_age are all above 1.01
    # therefore a drop exclusion warning is expected
    with pytest.warns(UserWarning, match="exclusions have been ignored"):
        compare_new_drop(
            cl.Development(drop_above=1.01, drop_below=0.95).fit(clrd), clrd
        )


def test_new_drop_7(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    # many columns of clrd.age_to_age are all above 1.01
    # therefore a drop exclusion warning is expected
    # drop_above/below with preserve
    with pytest.warns(UserWarning, match="exclusions have been ignored"):
        dev = cl.Development(drop_above=1.01, drop_below=0.95, preserve=3).fit(clrd)
        compare_new_drop(dev, clrd)


def test_new_drop_8(prism):
    tri = prism["Paid"].sum().grain("OYDQ")
    # Should not raise; pytest reports the real error if it does.
    cl.Development(drop_high=False).fit_transform(tri)


def test_new_drop_9(prism):
    tri = prism["Paid"].sum().grain("OYDQ")

    lhs = cl.Development(drop_high=True).fit(tri).cdf_.to_frame().fillna(0).values
    rhs = cl.Development(drop_high=1).fit(tri).cdf_.to_frame().fillna(0).values
    assert (lhs == rhs).all()


# @pytest.mark.xfail
def test_new_drop_10():
    data = {
        "valuation": [
            1981,
            1982,
            1983,
            1984,
            1985,
            1982,
            1983,
            1984,
            1985,
        ],
        "origin": [
            1981,
            1982,
            1983,
            1984,
            1985,
            1981,
            1982,
            1983,
            1984,
        ],
        "values": [
            100,
            200,
            300,
            400,
            500,
            200,
            200,
            300,
            800,
        ],
    }

    tri = cl.Triangle(
        data,
        origin="origin",
        valuation="valuation",
        columns=["values"],
        cumulative=True,
    )

    # tri is a partial triangle and no valid age-to-age beyond the first column
    # therefore a drop exclusion warning is expected
    with pytest.warns(UserWarning, match="exclusions have been ignored"):
        assert np.round(
            cl.Development(drop_high=1).fit(tri).cdf_.to_frame().values.flatten()[0], 4
        ) == np.round((200 + 200 + 300) / (100 + 200 + 300), 4)

        assert (
            np.round(
                cl
                .Development(drop_high=2)
                .fit(tri)
                .cdf_.to_frame()
                .values.flatten()[0],
                4,
            )
            == 1.0000
        )


def test_geometric_avg():
    tri = cl.load_sample("friedland_us_industry_auto")["Reported Claims"]
    df = tri.link_ratio.to_frame()

    lhs = np.round(
        cl
        .Development(n_periods=4, average="geometric")
        .fit_transform(tri)
        .ldf_.to_frame()
        .values.flatten(),
        6,
    )

    def geo_lastn(s, n):
        vals = s.dropna().tail(n)
        return vals.prod() ** (1 / len(vals)) if len(vals) > 0 else np.nan

    geo_means = df.apply(lambda s: geo_lastn(s, 4))
    rhs = np.round(geo_means.values.flatten(), 6)

    assert np.all(lhs == rhs)


def test_simple_avg():
    tri = cl.load_sample("friedland_us_industry_auto")["Reported Claims"]
    df = tri.link_ratio.to_frame()

    lhs = np.round(
        cl
        .Development(n_periods=4, average="simple")
        .fit_transform(tri)
        .ldf_.to_frame()
        .values.flatten(),
        6,
    )

    def sim_lastn(s, n):
        vals = s.dropna().tail(n)
        return vals.mean() if len(vals) > 0 else np.nan

    avg_means = df.apply(lambda s: sim_lastn(s, 4))
    rhs = np.round(avg_means.values.flatten(), 6)

    assert np.all(lhs == rhs)


def test_simple_geometric_avg():
    tri = cl.load_sample("friedland_us_industry_auto")["Reported Claims"]
    df = tri.link_ratio.to_frame()

    lhs = np.round(
        cl
        .Development(
            n_periods=4,
            average=[
                "geometric",
                "simple",
                "geometric",
                "simple",
                "geometric",
                "simple",
                "geometric",
                "simple",
                "geometric",
            ],
        )
        .fit_transform(tri)
        .ldf_.to_frame()
        .values.flatten(),
        6,
    )

    def sim_lastn(s, n):
        vals = s.dropna().tail(n)
        return vals.mean() if len(vals) > 0 else np.nan

    def geo_lastn(s, n):
        vals = s.dropna().tail(n)
        return vals.prod() ** (1 / len(vals)) if len(vals) > 0 else np.nan

    sim_avg = df.apply(lambda s: s.dropna().tail(4).mean())
    geo_avg = df.apply(
        lambda s: s.dropna().tail(4).prod() ** (1 / len(s.dropna().tail(4)))
    )

    methods = np.array([
        "geometric",
        "simple",
        "geometric",
        "simple",
        "geometric",
        "simple",
        "geometric",
        "simple",
        "geometric",
    ])

    rhs = np.round(np.where(methods == "geometric", geo_avg.values, sim_avg.values), 6)

    assert np.all(lhs == rhs)


def test_simple_geometric_avg2():
    tri = cl.load_sample("friedland_us_industry_auto")["Reported Claims"]
    df = tri.link_ratio.to_frame()

    lhs = np.round(
        cl
        .Development(
            n_periods=4,
            average=[
                "simple",
                "geometric",
                "simple",
                "geometric",
                "simple",
                "geometric",
                "simple",
                "geometric",
                "simple",
            ],
        )
        .fit_transform(tri)
        .ldf_.to_frame()
        .values.flatten(),
        6,
    )

    def sim_lastn(s, n):
        vals = s.dropna().tail(n)
        return vals.mean() if len(vals) > 0 else np.nan

    def geo_lastn(s, n):
        vals = s.dropna().tail(n)
        return vals.prod() ** (1 / len(vals)) if len(vals) > 0 else np.nan

    sim_avg = df.apply(lambda s: s.dropna().tail(4).mean())
    geo_avg = df.apply(
        lambda s: s.dropna().tail(4).prod() ** (1 / len(s.dropna().tail(4)))
    )

    methods = np.array([
        "simple",
        "geometric",
        "simple",
        "geometric",
        "simple",
        "geometric",
        "simple",
        "geometric",
        "simple",
    ])

    rhs = np.round(np.where(methods == "geometric", geo_avg.values, sim_avg.values), 6)

    assert np.all(lhs == rhs)


def test_sigma():
    tri = cl.load_sample("friedland_us_industry_auto")["Reported Claims"]
    sigma = np.round(
        cl
        .Development(
            n_periods=4,
            average="simple",
        )
        .fit_transform(tri)
        .sigma_.to_frame()
        .values.flatten(),
        6,
    )
    sigma_expected = [
        0.006371,
        0.001693,
        0.001274,
        0.001823,
        0.000612,
        0.000349,
        0.000371,
        0.000212,
        0.000128,
    ]

    assert np.all(sigma == sigma_expected)


def test_stderror():
    tri = cl.load_sample("friedland_us_industry_auto")["Reported Claims"]
    std_error = np.round(
        cl
        .Development(
            n_periods=4,
            average="simple",
        )
        .fit_transform(tri)
        .std_err_.to_frame()
        .values.flatten(),
        6,
    )
    std_error_expected = [
        0.003186,
        0.000847,
        0.000637,
        0.000912,
        0.000306,
        0.000175,
        0.000214,
        0.00015,
        0.000128,
    ]
    assert np.all(std_error == std_error_expected)


def test_std_residuals():
    tri = cl.load_sample("friedland_us_industry_auto")["Reported Claims"]
    std_residuals = np.round(
        cl
        .Development(
            n_periods=4,
            average="simple",
        )
        .fit_transform(tri)
        .std_residuals_.to_frame()
        .values,
        6,
    )
    std_residuals_expected = [
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.342157, -1.144874, 0.707107, 0.0],
        [0.0, 0.0, 0.0, 0.0, -0.847023, 0.576855, 0.702623, -0.707107, np.nan],
        [0.0, 0.0, 0.0, -0.74519, 1.213508, 0.917912, 0.442251, np.nan, np.nan],
        [0.0, 0.0, -0.251713, 1.337416, 0.426182, -0.15261, np.nan, np.nan, np.nan],
        [0.0, 1.426642, 1.023636, 0.194113, -0.792667, np.nan, np.nan, np.nan, np.nan],
        [
            -0.19898,
            -0.056297,
            0.505912,
            -0.78634,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ],
        [
            -0.727376,
            -0.791472,
            -1.277835,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ],
        [-0.537388, -0.578874, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [1.463744, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ]

    assert np.array_equal(std_residuals, std_residuals_expected, equal_nan=True)


def compare_new_drop(dev, tri):
    assert np.array_equal(
        _FutureDevelopment(dev).fit(tri).ldf_.values,
        dev.transform(tri).ldf_.values,
        True,
    )


def test_4d_drop(clrd):
    clrd = clrd.groupby("LOB").sum()[["CumPaidLoss", "IncurLoss"]]
    assert (
        cl
        .Development(n_periods=4)
        .fit_transform(clrd.iloc[0, 0])
        .link_ratio.equals(
            cl.Development(n_periods=4).fit_transform(clrd).link_ratio.iloc[0, 0]
        )
    )


def test_pipeline(clrd):
    clrd = clrd.groupby("LOB")[["IncurLoss", "CumPaidLoss"]].sum()
    with pytest.warns(UserWarning, match="exclusions have been ignored"):
        dev1 = cl.Development(
            n_periods=7,
            drop_valuation=1995,
            drop=("1992", 12),
            drop_above=1.05,
            drop_below=0.95,
            drop_high=1,
            drop_low=1,
        ).fit(clrd)
    pipe = cl.Pipeline(
        steps=[
            ("n_periods", cl.Development(n_periods=7)),
            ("drop_valuation", cl.Development(drop_valuation=1995)),
            ("drop", cl.Development(drop=("1992", 12))),
            ("drop_abovebelow", cl.Development(drop_above=1.05, drop_below=0.95)),
            ("drop_hilo", cl.Development(drop_high=1, drop_low=1)),
        ]
    )
    with pytest.warns(UserWarning, match="exclusions have been ignored"):
        dev2 = pipe.fit(X=clrd)
    assert np.array_equal(
        dev1.w_v2_.values, dev2.named_steps.drop_hilo.w_v2_.values, True
    )


def test_pct_reported_and_unreported(raa):
    dev = cl.Development().fit(raa)
    np.testing.assert_array_equal(dev.pct_reported_.values, (1 / dev.cdf_).values)
    np.testing.assert_array_equal(dev.pct_unreported_.values, (1 - 1 / dev.cdf_).values)
    # reported + unreported percentages sum to one where defined
    total = (dev.pct_reported_ + dev.pct_unreported_).values
    assert np.allclose(np.nan_to_num(total), np.nan_to_num(dev.cdf_.values * 0 + 1))


def test_pct_reported_requires_ldf(raa):
    # An unfitted triangle has no ldf_, so both properties raise AttributeError.
    assert not raa.has_ldf
    with pytest.raises(AttributeError):
        _ = raa.pct_reported_
    with pytest.raises(AttributeError):
        _ = raa.pct_unreported_


@pytest.mark.parametrize(
    "params, name",
    [
        ({"average": "bogus"}, "average"),
        ({"average": 1.5}, "average"),
        ({"average": ["volume"] * 8 + ["bogus"]}, "average"),
        ({"average": lambda age: "bogus" if age == 12 else "volume"}, "average"),
        ({"n_periods": -5}, "n_periods"),
        ({"n_periods": 2.5}, "n_periods"),
        ({"n_periods": True}, "n_periods"),
        ({"sigma_interpolation": "bogus"}, "sigma_interpolation"),
    ],
)
def test_fit_rejects_invalid_params(raa, params, name):
    """
    Check that ``fit`` raises a ``ValueError`` naming a parameter whose value
    it cannot use, instead of failing later or fitting silently (#1569).
    """
    with pytest.raises(ValueError, match=name):
        cl.Development(**params).fit(raa)


def test_n_periods_zero_fits_as_all_periods(raa):
    """Check that ``n_periods=0`` still fits as ``n_periods=-1`` (#1606)."""
    zero = cl.Development(n_periods=0).fit(raa)
    all_periods = cl.Development(n_periods=-1).fit(raa)
    assert np.allclose(zero.ldf_.values, all_periods.ldf_.values)
    assert np.allclose(zero.sigma_.values, all_periods.sigma_.values)


def test_valid_params_pass_validation(raa):
    """Check that lists, dicts and callables of valid values still fit."""
    cl.Development(
        average=["volume", "simple"] * 4 + ["regression"],
        n_periods={age: -1 if age < 60 else 3 for age in raa.development},
        sigma_interpolation="mack",
    ).fit(raa)
    cl.Development(average=lambda age: "geometric", n_periods=[-1] * 9).fit(raa)
    dev = cl.Development(n_periods=4, average="simple")
    assert cl.read_json(dev.to_json()).get_params() == dev.get_params()


def test_loglinear_sigma_skips_zero_sigmas(clrd):
    # GH 1609: zero sigmas used to enter the log-linear fit as log(1e-320).
    tri = clrd["CumPaidLoss"]

    # One positive sigma (36-48) and a zero (48-60): no line is fitted, and
    # Mack's approximation has no two positive sigmas in a row, so the
    # 12-24 and 24-36 sigmas stay NaN instead of 1.8e308.
    brotherhood = cl.Development().fit(tri.loc["Brotherhood Mut Ins Co", "prodliab"])
    assert np.nanmax(brotherhood.sigma_.set_backend("numpy").values) < 1e3
    assert np.isfinite(brotherhood.std_err_.set_backend("numpy").values).all()

    # Two positive sigmas (12-24, 24-36), then none at 36-48 and zeros after:
    # a line through two points fits both exactly, so 36-48 stays unfilled.
    great_amer = tri.loc["Great Amer Grp", "medmal"]
    loglinear = cl.Development().fit(great_amer).sigma_.set_backend("numpy")
    assert np.isnan(loglinear.values.ravel()[2])
    # Mack's approximation fills 36-48 and reports the zero sigmas after it
    # as NaN, with no 1e-320.
    mack = cl.Development(sigma_interpolation="mack").fit(great_amer)
    mack = mack.sigma_.set_backend("numpy").values.ravel()
    assert np.isclose(mack[2], 14.9781, atol=1e-4)
    assert np.isnan(mack[3:]).all()

    # raa with the age 12 and age 96 columns deleted has five positive sigmas
    # (24-36 to 72-84), zeros at 12-24, 84-96 and 96-108 and one link ratio at
    # 108-120. The four fills come from the five positive sigmas only.
    gaps = cl.load_sample("raa").set_backend("numpy")
    gaps.values[..., [0, 7]] = np.nan
    sigma = cl.Development().fit(gaps).sigma_.set_backend("numpy").values.ravel()
    period = np.arange(1, sigma.size + 1)
    slope, intercept = np.polyfit(period[1:6], np.log(sigma[1:6]), 1)
    assert np.isclose(sigma[8], np.exp(intercept + slope * period[8]))
    assert np.isclose(sigma[0], np.exp(intercept + slope * period[0]))
    assert np.allclose(
        sigma[[0, 6, 7, 8]], [47.9184, 3.9030, 2.5697, 1.6918], atol=1e-4
    )


def test_loglinear_sigma_tail_capped_at_last_sigma(clrd):
    # GH 1609: Marysville's three positive sigmas (12-24 to 36-48) rise, and
    # the line through them filled 107.6 at 108-120. A fill after the last
    # positive sigma now stays at or below that sigma, as Mack's fill does.
    tri = clrd["IncurLoss"].loc["Marysville Mut Ins Co", "othliab"]
    sigma = cl.Development().fit(tri).sigma_.set_backend("numpy").values.ravel()
    assert np.isclose(sigma[-1], sigma[2])
    assert np.nanmax(sigma) == np.nanmax(sigma[:3])


def test_loglinear_sigma_fills_zero_sigmas(clrd):
    # GH 1609: IL State Bar has no link ratios at 12-24, 36-48 and 108-120,
    # which gives sigmas of -0.0, and two equal link ratios at 48-60, which
    # gives +0.0. The log-linear fill now covers all four ages.
    tri = clrd["CumPaidLoss"].loc["IL State Bar Assoc Mut Ins Co", "othliab"]
    n_obs = np.isfinite(tri.age_to_age.set_backend("numpy").values[0, 0]).sum(0)
    assert n_obs.tolist() == [0, 1, 0, 2, 3, 3, 2, 1, 0]
    sigma = cl.Development().fit(tri).sigma_.set_backend("numpy").values.ravel()
    assert np.isfinite(sigma).all()
    assert (sigma > 0).all()

    # Every fill follows the line through the three positive sigmas at
    # 60-72, 72-84 and 84-96.
    period = np.arange(1, sigma.size + 1)
    slope, intercept = np.polyfit(period[4:7], np.log(sigma[4:7]), 1)
    for i in [0, 1, 2, 3, 7, 8]:
        assert np.isclose(sigma[i], np.exp(intercept + slope * period[i]))

    # The positive sigmas and the earlier 24-36 fill keep their values.
    assert np.allclose(sigma[4:7], [14.709, 9.4502, 8.2299e-03], rtol=1e-4)
    assert np.isclose(sigma[1], 3.3410e6, rtol=1e-4)

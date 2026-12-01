from __future__ import annotations

import operator

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

if TYPE_CHECKING:
    from chainladder import Triangle

from chainladder.utils.sparse import COO


def test_arithmetic_ndarray_other_backend(raa: Triangle) -> None:
    """
    When the left side of an arithmetic operator has a sparse backend, and the right side is a numpy ndarray,
    The result should have a sparse backend.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set Triangle.

    Returns
    -------
    None
    """
    sparse_raa = raa.set_backend("sparse")
    other = np.ones(sparse_raa.shape)
    result = sparse_raa + other
    assert result.array_backend == "sparse"
    assert result.set_backend("numpy").equals(raa + 1)


def test_arithmetic_coo_other_backend(raa: Triangle) -> None:
    """
    When the left side of an arithmetic operator has a numpy backend, and the right side is a sparse COO,
    The result should have a sparse backend.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set Triangle.

    Returns
    -------
    None
    """
    numpy_raa = raa.set_backend("numpy")
    other = COO.from_numpy(np.ones(numpy_raa.shape))
    result = numpy_raa + other
    assert result.array_backend == "sparse"
    assert result.set_backend("numpy").equals(raa + 1)


def test_arithmetic_grain_mismatch_raises(raa: Triangle, qtr: Triangle) -> None:
    """
    Add two triangles with different grain. Raise an error.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set Triangle.

    qtr: Triangle
        The quarterly sample data set Triangle.

    Returns
    -------
    None
    """
    with pytest.raises(
        ValueError,
        match="Triangle arithmetic requires both triangles to be the same grain.",
    ):
        raa + qtr


def _annual_triangle(start_month: int, scale: float) -> Triangle:
    """Build a two-origin annual triangle whose years start in ``start_month``."""
    import chainladder as cl

    rows = []
    for i, year in enumerate([2001, 2002]):
        origin = pd.Timestamp(year, start_month, 1)
        for age in range(1, 3 - i):
            valuation = origin + pd.DateOffset(years=age) - pd.Timedelta(days=1)
            rows.append({"origin": origin, "valuation": valuation, "paid": scale * age})
    return cl.Triangle(
        pd.DataFrame(rows),
        origin="origin",
        valuation="valuation",
        columns="paid",
        cumulative=True,
    )


@pytest.mark.parametrize("backend", ["numpy", "sparse"])
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
def test_arithmetic_origin_period_mismatch_raises(backend: str, op) -> None:
    """
    Arithmetic on triangles whose annual origins close in different months
    raises an error that names both origin frequencies (#1649).

    Parameters
    ----------
    backend : str
        The array backend both triangles use.
    op : callable
        The arithmetic operator applied to the two triangles.

    Returns
    -------
    None
    """
    jan = _annual_triangle(1, 100.0).set_backend(backend)
    jul = _annual_triangle(7, 10.0).set_backend(backend)
    assert jan.origin_grain == jul.origin_grain == "Y"
    with pytest.raises(ValueError, match="Got origins of Y-DEC and Y-JUN."):
        op(jan, jul)
    with pytest.raises(ValueError, match="Got origins of Y-JUN and Y-DEC."):
        op(jul, jan)


def test_arithmetic_origin_period_check_allows_single_origin() -> None:
    """
    A single-origin triangle still broadcasts across a triangle whose origin
    periods close in another month.

    Returns
    -------
    None
    """
    jan = _annual_triangle(1, 100.0)
    jul = _annual_triangle(7, 10.0)
    result = jan - jul.sum("origin")
    assert result.shape == jan.shape
    assert str(result.origin.dtype) == "period[Y-DEC]"


def test_arithmetic_same_origin_periods_still_work() -> None:
    """
    Triangles with the same origin periods combine as before.

    Returns
    -------
    None
    """
    jul = _annual_triangle(7, 10.0)
    result = jul + jul
    assert result.shape == jul.shape
    assert np.allclose(np.nan_to_num(result.values), 2 * np.nan_to_num(jul.values))


def test_non_overlapping_odims(raa: Triangle) -> None:
    """
    Union of same-shape triangles with non-overlapping origin rows.

    Parameters
    ----------
    raa : Triangle
        The raa sample data set Triangle.

    Returns
    -------
    None
    """
    a = raa.iloc[..., :5, :]
    b = raa.iloc[..., 5:, :]
    result = a + b
    assert result.equals(raa)


def test_arithmetic_union_val_tri(raa: Triangle) -> None:
    """
    Union of non-overlapping valuation triangle slices preserves DatetimeIndex ddims.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    val_raa = raa.dev_to_val()
    a = val_raa[val_raa.valuation < "1987"]
    b = val_raa[val_raa.valuation >= "1987"]
    result = a + b
    assert isinstance(result.ddims, pd.DatetimeIndex)
    assert result.shape == val_raa.shape
    assert result.equals(val_raa)


def test_origin_broadcasting(raa: Triangle) -> None:
    """
    Adding a single-origin triangle to a multi-origin triangle broadcasts odims.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    single_origin = raa.sum("origin")
    single_origin["values"] = 500
    result = raa + single_origin
    assert result.shape == raa.shape
    assert result.equals(raa + 500)


@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul, operator.truediv]
)
def test_one_axis_broadcasting_with_union(clrd: Triangle, op) -> None:
    """
    A one-origin operand with fewer development periods, or a one-development
    operand with fewer origins, applies its values to every origin or
    development period of the other operand, with or without a single index
    and column (#1574). In the period the short operand lacks, addition and
    subtraction treat it as 0, and multiplication and division give NaN.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.
    op: Callable
        The arithmetic operator under test.

    Returns
    -------
    None
    """
    origin_case = np.s_[..., :-1], np.s_[..., -1:]
    development_case = np.s_[..., :-1, :], np.s_[..., -1:, :]
    for short, (overlap, gap) in (
        (clrd.iloc[..., :-1].sum("origin"), origin_case),
        (clrd.iloc[:1, :1, :, :-1].sum("origin"), origin_case),
        (clrd.iloc[..., :-1, :].sum("development"), development_case),
        (clrd.iloc[:1, :1, :-1, :].sum("development"), development_case),
    ):
        for column in short.columns:
            short[column] = 500
        for result, expected, gap_operands in (
            (op(clrd, short), op(clrd.iloc[overlap], 500), (clrd.iloc[gap], 0)),
            (op(short, clrd), op(500, clrd.iloc[overlap]), (0, clrd.iloc[gap])),
        ):
            assert result.shape == clrd.shape
            assert result.iloc[overlap].equals(expected)
            if op in (operator.add, operator.sub):
                assert result.iloc[gap].equals(op(*gap_operands))
            else:
                assert np.isnan(result.iloc[gap].set_backend("numpy").values).all()


def test_arithmetic_union(raa):
    assert raa.shape == (raa - raa[raa.valuation < "1987"]).shape
    assert (raa[raa.valuation < "1986"] + raa[raa.valuation >= "1986"]).equals(raa)


def test_arithmetic_across_keys(qtr):
    assert (qtr.sum(1) - qtr.iloc[:, 0]).equals(qtr.iloc[:, 1])


def test_arithmetic_1(raa):
    x = raa
    assert (-(((x / x) + 0) * x)).equals(-(+x))
    assert (1 - (x / x)).equals(0 * x * 0)


def test_eq_non_triangle(raa: Triangle) -> None:
    """
    Triangle compared to a non-Triangle returns False.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    with pytest.warns(FutureWarning):
        assert (raa == 42) is False
    with pytest.warns(FutureWarning):
        assert (raa == "foo") is False
    # Ruff will flag "raa == None", so we call the dunder directly.
    with pytest.warns(FutureWarning):
        assert raa.__eq__(None) is False
    assert raa.equals(42) is False
    assert raa.equals("foo") is False
    assert raa.equals(None) is False


def test_equals_compares_values(raa: Triangle) -> None:
    """
    ``equals`` compares the values of two triangles and returns a bool. See #1395.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    assert raa.equals(raa.copy()) is True
    assert raa.equals(raa * 2) is False
    assert raa.set_backend("numpy").equals(raa.set_backend("sparse")) is True


@pytest.mark.parametrize("op", [operator.eq, operator.ne])
def test_eq_and_ne_warn_and_match_equals(raa: Triangle, op) -> None:
    """
    ``==`` and ``!=`` warn that their behavior will change, and still give the
    whole-triangle answer that ``equals`` gives. See #1395.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.
    op: Callable
        ``operator.eq`` or ``operator.ne``.

    Returns
    -------
    None
    """
    for other in (raa.copy(), raa * 2):
        expected = raa.equals(other) if op is operator.eq else not raa.equals(other)
        with pytest.warns(FutureWarning, match=r"renamed to 'equals' in 1\.0\.0"):
            result = op(raa, other)
        assert result is expected


def test_pow_groupby(clrd: Triangle) -> None:
    """__pow__ via TriangleGroupBy path when index keys differ between operands."""
    a = clrd["CumPaidLoss"]
    result = a ** a.groupby("LOB").sum().log().log().log()
    assert result.shape == a.shape
    # x^0 == 1 for every computed cell: predictable value check without overflow
    zeros_gb = (a * 0).groupby("LOB").sum()
    result_exp_zero = (a**zeros_gb).set_backend("numpy")
    non_nan = result_exp_zero.values[~np.isnan(result_exp_zero.values)]
    assert len(non_nan) > 0
    assert np.all(non_nan == 1.0)


def test_rtruediv(raa):
    xp = raa.get_array_module()
    assert xp.nansum(abs(((1 / raa) * raa).values[0, 0] - raa.nan_triangle)) < 0.00001


def test_vector_division(raa: Triangle) -> None:
    """
    Divide latest diagonal by triangle. Each element in the resulting triangle should be equal to the latest
    diagonal value in the corresponding origin period divided by the original value.

    Parameters
    ----------
    raa: Triangle

    Returns
    -------
    None
    """
    result = raa.latest_diagonal / raa
    assert result.shape == raa.shape
    for i in range(raa.shape[2]):
        orig = raa.iloc[..., i : i + 1, :]
        ld = raa.latest_diagonal.iloc[..., i : i + 1, :]
        assert result.iloc[..., i : i + 1, :].equals(ld / orig)


def test_multiindex_broadcast(clrd):
    clrd = clrd["CumPaidLoss"]
    clrd / clrd.groupby("LOB").sum()


def test_index_broadcasting(clrd):
    """Basic broadcasting where b is a subset of a"""
    assert ((clrd / clrd.sum()) - ((1 / clrd.sum()) * clrd)).sum().sum().sum() < 1e-4


def test_index_broadcasting2(clrd):
    """b.key_labels are a subset of a.key_labels and b is missing some elements"""
    a = clrd["CumPaidLoss"]
    b = clrd["CumPaidLoss"].groupby("LOB").sum().iloc[:-1]
    c = a + b
    assert (a.index == c.index).all().all()


def test_index_broadcasting3(clrd):
    """b.key_labels are a subset of a.key_labels and a is missing some elements"""
    a = clrd[~clrd["LOB"].isin(["wkcomp", "medmal"])]["CumPaidLoss"]
    b = clrd["CumPaidLoss"].groupby("LOB").sum()
    c = a + b
    assert (a.index == c[~c["LOB"].isin(["wkcomp", "medmal"])].index).all().all()
    assert len(c) - len(a) == 2


def test_index_broadcasting4(clrd):
    """b should broadcast to a if b only has one index element"""
    a = clrd["CumPaidLoss"]
    b = clrd["CumPaidLoss"].groupby("LOB").sum().iloc[0]
    c = a + b
    assert (a.index == c.index).all().all()


def test_index_broadacsting4(clrd):
    """If one triangle has key_labels that are not a subset of the other, then fail"""
    a = clrd["CumPaidLoss"]
    b = clrd["CumPaidLoss"].groupby("LOB").sum()
    idx = b.index
    idx["New Field"] = "New"
    b.index = idx
    with pytest.raises(ValueError, match="Index broadcasting is ambiguous"):
        _ = a + b


def test_index_broadcasting5(clrd):
    """If a and b have shared key labels but no matching levels, then they will stack"""
    a = clrd["CumPaidLoss"].iloc[:300]
    b = clrd["CumPaidLoss"].iloc[300:]
    c = a + b
    assert c.sort_index().equals(clrd["CumPaidLoss"].sort_index())


def test_index_broadacsting6(clrd):
    a = clrd["CumPaidLoss"].iloc[:100]
    b = clrd["CumPaidLoss"].iloc[50:150]
    c = clrd["CumPaidLoss"].iloc[50:100]
    d = a + b - c
    assert d.sort_index().equals(clrd["CumPaidLoss"].iloc[:150].sort_index())


def test_index_broadcasting_ambiguous(clrd: Triangle) -> None:
    """
    Attempt to add two triangles with inconsistent indexes. Raise a ValueError.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.

    Returns
    -------
    None
    """
    a = clrd["CumPaidLoss"].groupby("GRNAME").sum()
    b = clrd["CumPaidLoss"].groupby("LOB").sum()
    with pytest.raises(ValueError, match="Index broadcasting is ambiguous"):
        _ = a + b


def test_prep_columns_reindexes_superset(clrd: Triangle) -> None:
    """
    When one triangle's columns are a strict superset of the other's, the subset
    triangle is reindexed with the missing columns filled as zero. Test both
    directions: x as superset and y as superset.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.

    Returns
    -------
    None
    """
    x = clrd[["CumPaidLoss", "EarnedPremNet", "IncurLoss"]]
    y = clrd[["CumPaidLoss", "IncurLoss"]]
    for result in [x + y, y + x]:
        assert set(result.columns) == {"CumPaidLoss", "EarnedPremNet", "IncurLoss"}
        assert result[["CumPaidLoss", "IncurLoss"]].equals(
            clrd[["CumPaidLoss", "IncurLoss"]] * 2
        )
        assert result["EarnedPremNet"].equals(clrd["EarnedPremNet"])


def test_overlapping_columns_and_origins_union_both_axes(clrd: Triangle) -> None:
    """
    When two triangles share only some of their columns and only some of their
    origin periods, the result unions both axes. The shared column is the sum
    where both sides contribute and is unchanged where only one does. See #1461.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.

    Returns
    -------
    None
    """
    c = clrd.groupby("LOB").sum()
    a = c[["CumPaidLoss", "IncurLoss"]]
    a = a[a.origin <= "1993"]
    b = c[["IncurLoss", "EarnedPremDIR"]]
    b = b[b.origin >= "1990"]

    for result in [a + b, b + a]:
        assert set(result.columns) == {"CumPaidLoss", "IncurLoss", "EarnedPremDIR"}
        assert len(result.origin) == len(c.origin)

        both = result[result.origin >= "1990"]
        both = both[both.origin <= "1993"]
        expected = c[c.origin >= "1990"]
        expected = expected[expected.origin <= "1993"]
        assert both["IncurLoss"].equals(expected["IncurLoss"] * 2)

        a_only = result[result.origin <= "1989"]
        assert a_only["IncurLoss"].equals(c[c.origin <= "1989"]["IncurLoss"])

        b_only = result[result.origin >= "1994"]
        assert b_only["IncurLoss"].equals(c[c.origin >= "1994"]["IncurLoss"])

        assert result["CumPaidLoss"][result.origin <= "1993"].equals(
            c["CumPaidLoss"][c.origin <= "1993"]
        )
        assert np.isnan(result["CumPaidLoss"][result.origin >= "1994"].values).all()

        assert result["EarnedPremDIR"][result.origin >= "1990"].equals(
            c["EarnedPremDIR"][c.origin >= "1990"]
        )
        assert np.isnan(result["EarnedPremDIR"][result.origin <= "1989"].values).all()


def test_comparison_dunders_against_scalar(raa: Triangle) -> None:
    """
    All four ordering comparisons against a scalar return a Triangle and agree
    with the equivalent numpy operation.

    ``__gt__`` and ``__ge__`` were previously undefined, so Python fell back to
    the reflected integer operators and raised TypeError. See #1391.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set.

    Returns
    -------
    None
    """
    values = raa.set_backend("numpy").values
    for op, expected in [
        (operator.lt, np.less),
        (operator.le, np.less_equal),
        (operator.gt, np.greater),
        (operator.ge, np.greater_equal),
    ]:
        result = op(raa, 10000).set_backend("numpy")
        assert np.array_equal(result.values, expected(values, 10000))


def test_le_and_ge_include_the_boundary(raa: Triangle) -> None:
    """
    ``__le__`` and ``__ge__`` are inclusive at an exactly equal value.

    ``__le__`` used to be a copy of ``__lt__`` and so excluded the boundary.
    See #1392.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set.

    Returns
    -------
    None
    """
    boundary = raa.values[0, 0, 0, 0]
    assert not (raa < boundary).values[0, 0, 0, 0]
    assert (raa <= boundary).values[0, 0, 0, 0]
    assert not (raa > boundary).values[0, 0, 0, 0]
    assert (raa >= boundary).values[0, 0, 0, 0]


def test_comparison_dunders_against_triangle(raa: Triangle) -> None:
    """
    A Triangle can be compared elementwise against another Triangle.

    The right-hand Triangle used to be handed straight to ``nan_to_num``,
    which raised TypeError. See #1394.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set.

    Returns
    -------
    None
    """
    observed = ~np.isnan(raa.set_backend("numpy").values)
    assert not (raa < raa).set_backend("numpy").values.any()
    assert not (raa > raa).set_backend("numpy").values.any()
    assert (raa <= raa).set_backend("numpy").values[observed].all()
    assert (raa >= raa).set_backend("numpy").values[observed].all()


def test_comparison_dunders_are_false_at_missing_values(raa: Triangle) -> None:
    """
    Every ordering comparison involving a missing value is ``False``.

    IEEE 754 makes NaN unordered, so numpy and pandas answer ``False`` for all
    four operators. The Triangle used to read a missing value as zero, which
    made ``<`` and ``<=`` answer ``True`` below the cut. See #1394.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set.

    Returns
    -------
    None
    """
    missing = np.isnan(raa.set_backend("numpy").values)
    assert missing.any()
    for op in [operator.lt, operator.le, operator.gt, operator.ge]:
        result = op(raa, 10000).set_backend("numpy").values
        assert not result[missing].any()


@pytest.mark.parametrize("backend", ["numpy", "sparse"])
def test_shifted_origins_match_by_label_with_a_one_development_operand(
    raa: Triangle, backend: str
) -> None:
    """
    A one-development operand whose origins are shifted by a year adds to each
    origin by label, so ``a + b`` and ``b + a`` agree (#1650). The labels used
    to be compared only when both axes had the same length, so the premium
    labelled 1982 landed on the raa row labelled 1981.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set.
    backend: str
        The array backend under test.

    Returns
    -------
    None
    """
    import chainladder as cl

    years = list(range(1981, 1991))
    values = [20000.0 + 2000.0 * (y - 1981) for y in years]

    def premium(origins):
        df = pd.DataFrame({"origin": origins, "premium": values})
        return cl.Triangle(df, origin="origin", columns="premium", cumulative=True)

    tri = raa.set_backend(backend)
    shifted = premium([y + 1 for y in years]).set_backend(backend)
    left = (tri + shifted).set_backend("numpy")
    right = (shifted + tri).set_backend("numpy")
    assert left.origin.year.tolist() == list(range(1981, 1992))
    assert right.origin.year.tolist() == list(range(1981, 1992))
    np.testing.assert_array_equal(left.values, right.values)
    first_age = left.values[0, 0, :, 0]
    # raa alone in 1981, raa plus the premium labelled 1982 in 1982, and the
    # premium labelled 1991 alone in 1991.
    assert first_age[0] == 5012.0
    assert first_age[1] == 106.0 + 20000.0
    assert first_age[10] == 38000.0


@pytest.mark.parametrize("backend", ["numpy", "sparse"])
def test_shifted_ages_match_by_label_with_a_one_origin_operand(
    raa: Triangle, backend: str
) -> None:
    """
    A one-origin operand whose development ages are shifted by one age adds
    to each age by label (#1650). The ages used to be compared only when both
    axes had the same length, so the age-24 total landed on age 12.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set.
    backend: str
        The array backend under test.

    Returns
    -------
    None
    """
    tri = raa.set_backend(backend)
    early = tri.iloc[..., :-1]
    late_total = tri.iloc[..., 1:].sum("origin")
    for result in (early + late_total, late_total + early):
        result = result.set_backend("numpy")
        assert result.development.tolist() == list(range(12, 132, 12))
        first_origin = result.values[0, 0, 0]
        assert first_origin[0] == 5012.0
        assert first_origin[1] == 8269.0 + np.nansum(raa.values[0, 0, :, 1])
        assert first_origin[9] == np.nansum(raa.values[0, 0, :, 9])

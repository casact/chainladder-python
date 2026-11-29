from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import chainladder as cl

if TYPE_CHECKING:
    from chainladder import Triangle


def test_slice_by_boolean(clrd: Triangle) -> None:
    assert (
        clrd[clrd["LOB"] == "ppauto"]
        .loc["Wolverine Mut Ins Co"]["CumPaidLoss"]
        .equals(clrd.loc["Wolverine Mut Ins Co"].loc["ppauto"]["CumPaidLoss"])
    )


def test_slice_by_loc(clrd):
    assert clrd.loc["Aegis Grp"].loc["comauto"].index.iloc[0, 0] == "comauto"


def test_slice_origin(raa: Triangle) -> None:
    """
    Slice the Triangle on the origin. Check the shape and year boundary.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture

    Returns
    -------
    None
    """
    assert raa[raa.origin > "1985"].shape == (1, 1, 5, 10)
    assert raa.loc[..., raa.origin <= "1985", :].origin.max().year == 1985


def test_slice_development(raa: Triangle) -> None:
    """
    Slice the Triangle on the development axis. Check the shape and development periods.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture

    Returns
    -------
    None

    """
    assert raa[raa.development < 72].shape == (1, 1, 10, 5)
    assert raa.loc[..., 24:].development.min() == 24


def test_slice_by_loc_iloc(clrd):
    assert clrd.groupby("LOB").sum().loc["comauto"].index.iloc[0, 0] == "comauto"
    assert len(clrd.loc[clrd.index.iloc[150]]) == 1


def test_slicers_honor_order(clrd):
    clrd = clrd.groupby("LOB").sum()
    assert clrd.iloc[[1, 0], :].iloc[0, 1].equals(clrd.iloc[1, 1])  # row
    assert clrd.iloc[[1, 0], [1, 0]].iloc[0, 0].equals(clrd.iloc[1, 1])  # col
    assert clrd.loc[:, ["CumPaidLoss", "IncurLoss"]].iloc[0, 0].equals(clrd.iloc[0, 1])
    assert (
        clrd
        .loc[["ppauto", "medmal"], ["CumPaidLoss", "IncurLoss"]]
        .iloc[0, 0]
        .equals(clrd.iloc[3]["CumPaidLoss"])
    )
    assert clrd.loc[clrd["LOB"] == "comauto", ["CumPaidLoss", "IncurLoss"]].equals(
        clrd[clrd["LOB"] == "comauto"].iloc[:, [1, 0]]
    )
    assert clrd.groupby("LOB").sum().equals(clrd)


def test_backends(clrd):
    clrd = clrd[["CumPaidLoss", "EarnedPremDIR"]]
    a = clrd.iloc[1, 0].set_backend("sparse").dropna()
    b = clrd.iloc[1, 0].dropna()
    assert a.equals(b)


def test_union_columns(clrd):
    assert (clrd.iloc[:, :3] + clrd.iloc[:, 3:]).equals(clrd)


def test_4loc(clrd):
    clrd = clrd.groupby("LOB").sum()
    assert clrd.iloc[:3, :2, 0, 0].equals(
        clrd[clrd.origin == clrd.origin.min()][
            clrd.development == clrd.development.min()
        ].loc["comauto":"othliab", :"CumPaidLoss", :, :]
    )
    assert clrd.iloc[:3, :2, 0:1, -1].equals(
        clrd[clrd.development == clrd.development.max()].loc[
            "comauto":"othliab", :"CumPaidLoss", "1988", :
        ]
    )


def test_loc_ellipsis(clrd):
    assert clrd.loc["Aegis Grp"].equals(
        clrd.loc["Adriatic Ins Co":"Aegis Grp"].loc["Aegis Grp"]
    )
    assert clrd.loc["Aegis Grp", ..., :].equals(clrd.loc["Aegis Grp"])
    assert clrd.loc[..., 24:].equals(clrd.loc[..., :, 24:])
    assert clrd.loc[:, ..., 24:].equals(clrd.loc[..., :, 24:])
    assert clrd.loc[:, "CumPaidLoss"].equals(clrd.loc[:, "CumPaidLoss", ...])
    assert clrd.loc[..., "CumPaidLoss", :, :].equals(clrd.loc[:, "CumPaidLoss", :, :])


def test_missing_first_lag(raa):
    x = raa.copy()

    def set_missing(values) -> None:
        """
        Sets the missing values for the first lag.
        """
        values[:, :, :, 0] = 0

    if x.array_backend == "sparse":
        # Sparse COO arrays don't support in-place item assignment.
        with pytest.raises(TypeError, match="sparse backend"):
            set_missing(x.values)
        return
    set_missing(x.values)
    x = x.sum(0)
    assert x.link_ratio.shape == (1, 1, 9, 9)


def test_reverse_slice_integrity(clrd):
    assert clrd.iloc[::-1, ::-1].shape == clrd.shape
    assert np.all(clrd.iloc[:, ::-1].columns.values == clrd.columns[::-1])
    assert (clrd.iloc[clrd.index.index[::-1]] + clrd).equals(2 * clrd)


def test_loc_tuple(clrd):
    assert len(clrd.loc[("Adriatic Ins Co", "othliab")]) == 1
    assert clrd.loc[clrd.index].equals(clrd)


def test_at_iat(raa):
    raa1 = raa.copy()
    raa2 = raa.copy()
    assert raa1.at["Total", "values", "1985", 72] == 26180.0
    raa1.at["Total", "values", "1985", 120] = 5
    raa1.at["Total", "values", "1985", 12] = 5
    raa2.iat[0, 0, 4, -1] = 5
    assert raa2.iat[0, 0, 4, -1] == 5
    raa2.iat[-1, -1, 4, 0] = 5
    assert raa1.equals(raa2)


def test_at_iat_exceptions(raa):
    with pytest.raises(ValueError):
        _ = raa.iat[0, 0, 4, :]
    with pytest.raises(ValueError):
        _ = raa.at["Total", "values", "1985", 0:2]


def test_at_check_index_full_axis_slice_raises(raa: Triangle) -> None:
    """
    Triange.at[] requires all 4 axis values. Raise an error otherwise.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    with pytest.raises(ValueError, match="Invalid Index in At slicer"):
        _ = raa.at["Total", "values"]


def test_at_check_index_full_axis_slice_on_non_unit_axis_raises(raa: Triangle) -> None:
    """
    Calling .at[] with `slice(None, None, None)` to specify the full origin axis.
    Raise an error because this would correspond to multiple data elements.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    with pytest.raises(ValueError, match="Invalid Index in At slicer"):
        _ = raa.at["Total", "values", slice(None, None, None), 12]


def test_at_check_index_full_axis_slice_on_unit_axis(raa: Triangle) -> None:
    """
    Calling .at[] with `slice(None, None, None)` to specify the full columns axis.
    Works since raa only has 1 column.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    assert (
        raa.at["Total", slice(None, None, None), "1985", 12]
        == raa.at["Total", "values", "1985", 12]
    )


def test_at_requires_all_axes(raa: Triangle) -> None:
    """
    raa.at[] requires all 4 axes (index, columns, origin, development) to be
    specified explicitly, mirroring pandas.DataFrame.at[]'s requirement that
    both axes be given as scalar labels. Ellipsis is not allowed.
    """
    with pytest.raises(ValueError, match="Invalid Index in At slicer"):
        _ = raa.at[..., "1985", 12]


def test_other_key_unsupported_iterable_raises(raa: Triangle) -> None:
    """
    Pass a nonsense key to raa.loc[], should raise an error.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    with pytest.raises(AttributeError, match="Unable to slice"):
        _ = raa.loc[:, (0, 1)]


def test_at_setitem_triangle_value(raa: Triangle) -> None:
    """
    Use Triangle.at to set a single value via a TriangleSlicer.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    tri = raa.copy()
    tri.at["Total", "values", "1981", 12] = tri.iloc[0, 0, 1:2, 0:1]
    assert tri.at["Total", "values", "1981", 12] == 106.0


def test_loc_setitem_triangle_value(clrd: Triangle) -> None:
    """
    Assign a Triangle to a .loc[] slice.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.

    Returns
    -------
    None

    """
    tri = clrd.copy()
    sub = tri.loc["Aegis Grp", "comauto"].copy()
    if tri.array_backend == "sparse":
        with pytest.raises(
            ValueError, match="Setting values with sparse backend requires .at or .iat"
        ):
            tri.loc["Aegis Grp", "comauto"] = sub * 2
    else:
        tri.loc["Aegis Grp", "comauto"] = sub * 2
        assert tri.loc["Aegis Grp", "comauto"].equals(sub * 2)


def test_loc_setitem_partial_triangles(raa: Triangle) -> None:
    """
    Use Triangle.loc to set a few origin or develop period via a TriangleSlicer.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    raa2 = raa * 2
    raa_new = raa.copy()
    if raa_new.array_backend == "numpy":
        # Test is specific to the numpy backend.
        raa_new.loc[:, :, :, :60] = raa2.loc[:, :, :, :60]
        raa_new.loc[:, :, :, 72:] = raa2.loc[:, :, :, 72:]
        assert raa_new.equals(raa2)
        raa_new = raa.copy()
        raa_new.loc[:, :, :"1984", :] = raa2.loc[:, :, :"1984", :]
        raa_new.loc[:, :, "1985":, :] = raa2.loc[:, :, "1985":, :]
        assert raa_new.equals(raa2)


def test_invalid_iloc_sparse_assignment(prism) -> None:
    """
    Assignment via Triangle.iloc[] does not work on sparse backend.

    Parameters
    ----------
    prism: Triangle
        The prism sample data set Triangle.

    Returns
    -------
    None

    """
    with pytest.raises(
        ValueError, match="Setting values with sparse backend requires .at or .iat"
    ):
        prism.iloc[0, 0, 0, 0] = 1.0


def test_empty_index_raises(raa: Triangle) -> None:
    """
    Pass an empty list to Triangle.iloc and raise an empty Triangle error.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    with pytest.raises(ValueError, match="Slice returns empty Triangle"):
        _ = raa.iloc[[], :]


def test_get_idx_fancy_origin_raises(raa: Triangle) -> None:
    """
    Attempt fancy indexing on origin axis, raise an error.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    with pytest.raises(
        ValueError, match="Fancy indexing on origin/development is not supported"
    ):
        _ = raa.iloc[0, 0, [0, 1, 5], :]


def test_set_fancy_origin_raises(raa: Triangle) -> None:
    """
    Attempt setting with fancy indexing on origin axis, raise an error.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    raa_copy = raa.copy()
    if raa.array_backend == "numpy":
        # Test is specific to the numpy backend.
        with pytest.raises(
            ValueError,
            match="Setting while fancy indexing on origin/development is not supported.",
        ):
            raa_copy.iloc[0, 0, [0, 1, 5], :] = raa.iloc[0, 0, :3, :]
        with pytest.raises(
            ValueError,
            match="Setting while fancy indexing on origin/development is not supported.",
        ):
            raa_copy.loc["Total", "values", ["1983", "1984", "1986"], :] = raa.iloc[
                0, 0, :3, :
            ]


def test_get_idx_fancy_development_raises(raa: Triangle) -> None:
    """
    Attempt fancy indexing on development axis, raise an error.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    with pytest.raises(
        ValueError, match="Fancy indexing on origin/development is not supported"
    ):
        _ = raa.iloc[0, 0, :, [0, 1, 5]]


def test_set_fancy_development_raises(raa: Triangle) -> None:
    """
    Attempt setting with fancy indexing on development axis, raise an error.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    raa_copy = raa.copy()
    if raa.array_backend == "numpy":
        # Test is specific to the numpy backend.
        with pytest.raises(
            ValueError,
            match="Setting while fancy indexing on origin/development is not supported.",
        ):
            raa_copy.iloc[0, 0, :, [0, 1, 5]] = raa.iloc[0, 0, :, :3]
        with pytest.raises(
            ValueError,
            match="Setting while fancy indexing on origin/development is not supported.",
        ):
            raa_copy.loc["Total", "values", :, [12, 24, 48]] = raa.iloc[0, 0, :, :3]


@pytest.mark.parametrize(
    "origin_key",
    [slice(None, None, 2), [0, 2, 4], [4, 2, 0]],
    ids=["step_2", "evenly_spaced_list", "descending_list"],
)
def test_get_idx_stepped_origin_raises(raa: Triangle, origin_key) -> None:
    """
    Attempt stepped indexing on the origin axis, raise an error. Evenly spaced positions convert to
    a stepped slice, which would leave gaps between origin periods (#1649).

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.
    origin_key: slice | list
        A stepped origin key.

    Returns
    -------
    None

    """
    with pytest.raises(
        ValueError, match="Fancy indexing on origin/development is not supported"
    ):
        _ = raa.iloc[..., origin_key, :]


@pytest.mark.parametrize(
    "development_key",
    [slice(None, None, 2), [0, 2, 4]],
    ids=["step_2", "evenly_spaced_list"],
)
def test_get_idx_stepped_development_raises(raa: Triangle, development_key) -> None:
    """
    Attempt stepped indexing on the development axis, raise an error (#1649).

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.
    development_key: slice | list
        A stepped development key.

    Returns
    -------
    None

    """
    with pytest.raises(
        ValueError, match="Fancy indexing on origin/development is not supported"
    ):
        _ = raa.iloc[..., :, development_key]


def test_non_contiguous_boolean_mask_raises(raa: Triangle) -> None:
    """
    Filter origin and development with boolean masks that keep non-adjacent periods, raise an error.
    A contiguous mask still works (#1649).

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    with pytest.raises(
        ValueError, match="Fancy indexing on origin/development is not supported"
    ):
        _ = raa[raa.origin.year % 2 == 0]
    with pytest.raises(
        ValueError, match="Fancy indexing on origin/development is not supported"
    ):
        _ = raa[raa.origin != "1985"]
    with pytest.raises(
        ValueError, match="Fancy indexing on origin/development is not supported"
    ):
        _ = raa[raa.development % 24 == 0]
    assert raa[raa.origin >= "1985"].shape == (1, 1, 6, 10)


def test_set_stepped_origin_development_raises(raa: Triangle) -> None:
    """
    Attempt setting with stepped indexing on the origin and development axes, raise an error (#1649).

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    raa_copy = raa.copy()
    if raa.array_backend == "numpy":
        # Test is specific to the numpy backend.
        with pytest.raises(
            ValueError,
            match="Setting while fancy indexing on origin/development is not supported.",
        ):
            raa_copy.iloc[0, 0, [0, 2, 4], :] = raa.iloc[0, 0, :3, :]
        with pytest.raises(
            ValueError,
            match="Setting while fancy indexing on origin/development is not supported.",
        ):
            raa_copy.iloc[0, 0, :, ::2] = raa.iloc[0, 0, :, :5]


def test_reversed_axes_still_work(raa: Triangle) -> None:
    """
    Reverse the origin and development axes. This keeps working after stepped slices started to
    raise (#1649).

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None

    """
    reversed_tr = raa.iloc[..., ::-1, ::-1]
    assert reversed_tr.shape == raa.shape
    assert list(reversed_tr.origin.year) == list(raa.origin.year)[::-1]
    assert raa.latest_diagonal.shape == (1, 1, 10, 1)


def test_coarser_development_grain_still_works(qtr: Triangle) -> None:
    """
    Coarsen the quarterly development grain to yearly. This keeps working after stepped slices
    started to raise (#1649).

    Parameters
    ----------
    qtr: Triangle
        The quarterly sample data set fixture.

    Returns
    -------
    None

    """
    yearly = qtr.grain("OYDY")
    assert yearly.shape == (1, 2, 12, 12)
    assert list(yearly.development) == list(range(3, 136, 12))
    keep = qtr.development.isin(yearly.development).to_numpy()
    np.testing.assert_allclose(
        np.nan_to_num(yearly.set_backend("numpy").values),
        np.nan_to_num(qtr.set_backend("numpy").values[..., keep]),
    )


def test_get_idx_non_contiguous_index_and_columns(clrd: Triangle) -> None:
    """
    Pass lists of non-contiguous index expressions of the index and column axes to Triangle.iloc. Check the values
    of the index and columns returned.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.

    Returns
    -------
    None

    """
    result = clrd.iloc[[0, 1, 5], [0, 1, 5], :, :]
    expected_index = [
        ["Adriatic Ins Co", "othliab"],
        ["Adriatic Ins Co", "ppauto"],
        ["Agency Ins Co Of MD Inc", "ppauto"],
    ]
    assert result.index.values.tolist() == expected_index
    assert result.columns.tolist() == ["IncurLoss", "CumPaidLoss", "EarnedPremNet"]


def test_loc_setting_non_contiguous_index_and_columns(clrd: Triangle) -> None:
    """
    Set lists of non-contiguous indexes and column through Triangle.loc. Check the values
    of the assigned triangles.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.

    Returns
    -------
    None

    """
    if clrd.array_backend == "numpy":
        # Test is specific to the numpy backend.
        dest_index = [
            ["Adriatic Ins Co", "othliab"],
            ["Adriatic Ins Co", "ppauto"],
            ["Agency Ins Co Of MD Inc", "ppauto"],
        ]
        val_index = [
            ["Adriatic Ins Co", "ppauto"],
            ["Aegis Grp", "comauto"],
            ["Agency Ins Co Of MD Inc", "ppauto"],
        ]
        dest_col = ["CumPaidLoss", "BulkLoss", "EarnedPremNet"]
        val_col = ["IncurLoss", "CumPaidLoss", "EarnedPremNet"]
        clrd_copy = clrd.copy()
        clrd_copy.loc[dest_index] = clrd.loc[val_index]
        assert clrd_copy.loc[dest_index].equals(clrd.loc[val_index])
        clrd_copy = clrd.copy()
        clrd_copy.loc[:, dest_col] = clrd.loc[:, val_col]
        assert clrd_copy.loc[:, dest_col].equals(clrd.loc[:, val_col])
        clrd_copy = clrd.copy()
        clrd_copy.loc[dest_index, dest_col] = clrd.loc[val_index, val_col]
        assert clrd_copy.loc[dest_index, dest_col].equals(clrd.loc[val_index, val_col])


def test_iloc_setting_non_contiguous_index_and_columns(clrd: Triangle) -> None:
    """
    Set lists of non-contiguous indexes and column through Triangle.iloc. Check the values
    of the assigned triangles.

    Parameters
    ----------
    clrd: Triangle
        The clrd sample data set fixture.

    Returns
    -------
    None

    """
    if clrd.array_backend == "numpy":
        # Test is specific to the numpy backend.
        dest_index = [0, 1, 5]
        val_index = [1, 4, 6]
        dest_col = [2, 3, 5]
        val_col = [1, 2, 4]
        clrd_copy = clrd.copy()
        clrd_copy.iloc[dest_index] = clrd.iloc[val_index]
        assert clrd_copy.iloc[dest_index].equals(clrd.iloc[val_index])
        clrd_copy = clrd.copy()
        clrd_copy.iloc[:, dest_col] = clrd.iloc[:, val_col]
        assert clrd_copy.iloc[:, dest_col].equals(clrd.iloc[:, val_col])
        clrd_copy = clrd.copy()
        clrd_copy.iloc[dest_index, dest_col] = clrd.iloc[val_index, val_col]
        assert clrd_copy.iloc[dest_index, dest_col].equals(
            clrd.iloc[val_index, val_col]
        )


def test_sparse_at_iat1(prism):
    t = prism.copy()
    t.iat[0, 0, 0, 0] = 5.0
    t.at[12138, "reportedCount", "2008-01", 1] = 0
    assert t.equals(prism)


def test_sparse_iat_setitem_triangleslicer_value(prism: Triangle) -> None:
    """
    Iat.[] = value accepts a Triangle (TriangleSlicer) as the assigned value
    when the backend is sparse, if the slicer resolves to a single value.

    Parameters
    ----------
    prism: Triangle
        The prism sample data set fixture, which uses the sparse backend.

    Returns
    -------
    None
    """
    t = prism.copy()
    src = t.iloc[0:1, 0:1, 0:1, 1:2]
    t.iat[2, 1, 0, 0] = src
    assert t.iat[2, 1, 0, 0] == src.iat[0, 0, 0, 0]


def test_virtual_columns_pop_on_overwrite(raa: Triangle) -> None:
    """
    Assigning a non-callable value to a column previously reserved for a
    lazy virtual column removes that column from VirtualColumns.columns.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    t = raa.copy()
    t["vcol"] = lambda x: x["values"] * 2
    assert "vcol" in t.virtual_columns.columns
    t["vcol"] = t["values"] * 3
    assert "vcol" not in t.virtual_columns.columns


def test_setitem_virtual_column_numpy_backend(raa: Triangle) -> None:
    """
    Assign a callable (virtual column) to a new key on a numpy-backed Triangle.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    tri = raa.copy()
    if tri.array_backend == "numpy":
        # Test is specific to the numpy backend.
        tri["double"] = lambda x: x["values"] * 2
        assert "double" in tri.columns
        assert tri["double"].equals(tri["values"] * 2)


def test_setitem_value_backend_conversion(raa: Triangle) -> None:
    """
    Assign a Triangle value with a different array_backend than the target.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    tri = raa.copy()
    other_backend = "numpy" if tri.array_backend == "sparse" else "sparse"
    value = (tri["values"] * 2).set_backend(other_backend)
    assert tri.array_backend != value.array_backend
    tri["values"] = value
    assert tri.array_backend == raa.array_backend
    assert tri["values"].equals(raa["values"] * 2)


def test_setitem_existing_column_triangle_value(raa: Triangle) -> None:
    """
    Reassign an existing column to a Triangle value on a non-sparse backend.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    tri = raa.copy()
    value = tri["values"] * 2
    tri["values"] = value
    assert tri["values"].equals(raa["values"] * 2)


def test_setitem_existing_column_array_value(raa: Triangle) -> None:
    """
    Reassign an existing column to a raw array value.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """
    tri = raa.copy()
    value = (tri["values"] * 3).values
    assert not isinstance(value, type(tri))
    tri["values"] = value
    assert tri["values"].equals(raa["values"] * 3)


def test_sparse_column_assignment(prism):
    t = prism.copy()
    out = t["Paid"]
    t["Paid2"] = t["Paid"]  # New from physical
    t["Paid2"] = lambda x: x["Paid"]  # Existing from virtual
    t["Paid"] = t["Paid2"]  # Existing from physical
    t["Paid3"] = lambda x: x["Paid"]  # New from virtual
    assert out.equals(t["Paid"])
    assert t.shape == (34244, 6, 120, 120)


def test_setitem_new_column_misaligned_triangle(raa: Triangle) -> None:
    """
    Assigning a misaligned Triangle (fewer origin periods) to a new column.
    Aligns the new column onto the existing origin grid, filling missing
    origins with NaN.

    Parameters
    ----------
    raa: Triangle
        The raa sample data set fixture.

    Returns
    -------
    None
    """

    tri = raa.copy()
    misaligned = raa[raa.origin > "1985"]
    tri["misaligned"] = misaligned
    # Check the shape, new column should be added.
    assert tri.shape == (1, 2, 10, 10)
    new_col = tri["misaligned"].set_backend("numpy")
    misaligned = misaligned.set_backend("numpy")
    # Origin periods 1985 and prior should be nan.
    assert np.isnan(new_col.values[0, 0, :5, :]).all()
    # Origin periods 1986 and beyond should match.
    assert np.allclose(
        new_col.values[0, 0, 5:, :], misaligned.values[0, 0, :, :], equal_nan=True
    )


@pytest.mark.parametrize(
    "select",
    [
        lambda tri: tri.iloc[:],
        lambda tri: tri.iloc[0],
        lambda tri: tri.loc[tri.index.iloc[0, 0]],
        lambda tri: tri[tri.valuation < "1995"],
    ],
    ids=["iloc_all", "iloc_first", "loc", "valuation_filter"],
)
def test_slice_pattern_keeps_valuation_date(clrd: Triangle, select) -> None:
    """
    Slicing a pattern must not clamp its valuation date to the cells it keeps.
    """

    ldf = cl.Development().fit(clrd.groupby("LOB").sum()).ldf_
    assert ldf.is_pattern
    assert select(ldf).valuation_date == ldf.valuation_date


def test_slice_triangle_still_clamps_valuation_date(raa: Triangle) -> None:
    """
    Slicing an ordinary Triangle still limits the valuation date to the data.
    """

    assert raa.iloc[:, :, :5, :5].valuation_date < raa.valuation_date


def test_slice_pattern_with_data_valuation_date_still_clamps(raa: Triangle) -> None:
    """
    A pattern whose valuation date is a data date, such as link ratios, is still limited to the data it keeps.
    """

    link_ratio = raa.link_ratio
    assert link_ratio.is_pattern
    assert link_ratio.iloc[:, :, :2, :2].valuation_date < link_ratio.valuation_date


@pytest.mark.parametrize(
    "select",
    [
        lambda tri: tri.iloc[:, :, :, :5],
        lambda tri: tri.iloc[:, :, :, :3],
        lambda tri: tri.iloc[:, :, :3, :3],
    ],
    ids=["dev_head_5", "dev_head_3", "origin_and_dev"],
)
def test_slice_full_triangle_still_clamps_valuation_date(raa: Triangle, select) -> None:
    """
    A full triangle sits at the ULT_VAL date but is not a pattern, so slicing away its ultimate column still moves the date to the data.
    """

    full = cl.Chainladder().fit(raa).full_triangle_
    assert not full.is_pattern
    assert select(full).valuation_date < full.valuation_date

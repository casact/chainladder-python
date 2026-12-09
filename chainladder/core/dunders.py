# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

import operator

import numpy as np
import pandas as pd

from chainladder.utils.utility_functions import num_to_nan, concat

from chainladder.core.pandas import TriangleGroupBy
from chainladder.utils.sparse import broadcast_origin_development, sp
from chainladder import _deprecated_rename, _warn_dask_parallel_deprecated

try:
    import dask.bag as db
except ImportError:
    db = None

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any


class TriangleDunders:
    """
    Class that implements the dunder (double underscore) methods for the Triangle class
    """

    def _validate_arithmetic(self, other: Any) -> tuple:
        """Common functionality BEFORE arithmetic operations"""
        if isinstance(other, TriangleDunders):
            obj, other = self._compatibility_check(self, other)
            if obj.is_pattern != other.is_pattern:
                obj.is_pattern = other.is_pattern = False
            obj.valuation_date = max(obj.valuation_date, other.valuation_date)
            obj, other = self._prep_columns(obj, other)
            obj, other = self._prep_origin_development(obj, other)
            obj, other = self._prep_index(obj, other)
            if isinstance(other, TriangleDunders):
                other = other.values
        else:
            if isinstance(other, np.ndarray) and self.array_backend != "numpy":
                obj = self.copy()
                other = obj.get_array_module().array(other)
            elif isinstance(other, sp.COO) and self.array_backend != "sparse":
                obj = self.set_backend("sparse")
            else:
                obj = self.copy()
        return obj, other

    def _arithmetic_cleanup(self, obj):
        """Common functionality AFTER arithmetic operations"""
        obj.values = obj.values * obj.get_array_module().nan_to_num(obj.nan_triangle)
        obj.values = num_to_nan(obj.values)
        return self._clear_result(obj)

    def _clear_result(self, obj):
        """
        Delete the estimates a fitted Triangle carries from a new result.

        Arithmetic returns a new Triangle whose values no longer match the
        estimates that ``transform`` or ``predict`` stored, so the result
        fits as a plain Triangle.
        """
        if obj is not self and hasattr(obj, "clear_estimated_attributes"):
            obj.clear_estimated_attributes()
        return obj

    def _compatibility_check(self, x, y):
        from chainladder.utils.utility_functions import set_common_backend

        x, y = set_common_backend([x, y])
        if x.origin_grain != y.origin_grain or (
            x.development_grain != y.development_grain
            and min(x.shape[-1], y.shape[-1]) > 1
        ):
            raise ValueError(
                "Triangle arithmetic requires both triangles to be the same grain."
            )
        # Triangles whose origin periods close in different months share a
        # grain but not their origin periods, so their origin rows never line up.
        if min(x.shape[2], y.shape[2]) > 1 and x.origin.dtype != y.origin.dtype:
            raise ValueError(
                "Triangle arithmetic requires both triangles to have the same "
                f"origin periods. Got origins of {x.origin.freqstr} and "
                f"{y.origin.freqstr}."
            )
        return x, y

    def _prep_index(self, x, y):
        if len(x.index) == 1 and len(y.index) > 1:
            x._axes[0] = y.index.copy()
            x.key_labels = list(y.key_labels)
            x._set_slicers()
            return x, y
        if len(x.index) > 1 and len(y.index) == 1:
            y._axes[0] = x.index.copy()
            y.key_labels = list(x.key_labels)
            y._set_slicers()
            return x, y
        if len(x.index) == len(y.index) == 1 and x.key_labels != y.key_labels:
            index = (
                x.index.copy()
                if len(x.key_labels) > len(y.key_labels)
                else y.index.copy()
            )
            x._axes[0] = index.copy()
            x.key_labels = list(index.columns)
            x._set_slicers()
            y._axes[0] = index.copy()
            y.key_labels = list(index.columns)
            y._set_slicers()
            return x, y

        # Use sets for faster operations
        x_labels = set(x.key_labels)
        y_labels = set(y.key_labels)
        common = x_labels.intersection(y_labels)

        if common == x_labels or common == y_labels:
            if x_labels != y_labels or len(x.index) != len(y.index):
                x = x.groupby(list(common))
                y = y.groupby(list(common))
            elif len(x.index) > 1 and not x.index.equals(y.index):
                x = x.sort_index()
                try:
                    y = y.loc[x.index]
                except KeyError:
                    # y does not carry every key in x, so the two cannot be
                    # aligned by label; fall back to grouping both down to the
                    # labels they share.
                    x = x.groupby(list(common))
                    y = y.groupby(list(common))
            return x, y

        else:
            raise ValueError(
                "Index broadcasting is ambiguous between "
                + str(x_labels)
                + " and "
                + str(y_labels)
            )

    def _prep_columns(self, x, y):
        if len(x.columns) == 1 and len(y.columns) > 1:
            x._axes[1] = y.columns
            x._set_slicers()
        elif len(y.columns) == 1 and len(x.columns) > 1:
            y._axes[1] = x.columns
            y._set_slicers()
        elif len(y.columns) == len(x.columns) == 1 and not x.columns.equals(y.columns):
            y.columns = x.columns
        elif x.shape[1] == y.shape[1] and x.columns.equals(y.columns):
            return x, y
        else:
            # Find columns to add to each triangle
            cols_to_add_to_x = [col for col in y.columns if col not in x.columns]
            cols_to_add_to_y = [col for col in x.columns if col not in y.columns]

            # Start with case with no new columns, y simply has a different order
            new_x_cols = list(x.columns)

            # Then, if there are new columns, add them.
            if cols_to_add_to_x:
                new_x_cols = list(x.columns) + list(cols_to_add_to_x)
                x = x.reindex(columns=new_x_cols, fill_value=0)

            if cols_to_add_to_y:
                new_y_cols = list(y.columns) + list(cols_to_add_to_y)
                y = y.reindex(columns=new_y_cols, fill_value=0)

            # Ensure both triangles have the same column order
            x = x[new_x_cols]
            y = y[new_x_cols]

        return x, y

    def _prep_origin_development(self, obj, other):
        xp = obj.get_array_module()
        is_broadcastable = all(
            (m == n) or (m == 1) or (n == 1)
            for m, n in zip(obj.shape[-2:][::-1], other.shape[-2:][::-1])
        )
        if (len(obj.odims), len(obj.ddims)) == (len(other.odims), len(other.ddims)):
            if np.all(obj.ddims != other.ddims) and len(obj.ddims) > 1:
                is_broadcastable = False
            if np.all(obj.odims != other.odims) and len(obj.odims) > 1:
                is_broadcastable = False
        if len(other.odims) == 1 and len(obj.odims) > 1:
            other.odims = obj.odims
            other.origin_grain = obj.origin_grain
        elif len(obj.odims) == 1 and len(other.odims) > 1:
            obj.odims = other.odims
            obj.origin_grain = other.origin_grain
        if len(other.ddims) == 1 and len(obj.ddims) > 1:
            other.ddims = obj.ddims
            other.development_grain = obj.development_grain
        elif len(obj.ddims) == 1 and len(other.ddims) > 1:
            obj.ddims = other.ddims
            obj.development_grain = other.development_grain
        if not is_broadcastable:
            # If broadcasting doesn't work, union axes similar to pandas
            ddims = pd.concat(
                (
                    pd.Series(obj.ddims, index=obj.ddims),
                    pd.Series(other.ddims, index=other.ddims),
                ),
                axis=1,
            ).sort_index()
            odims = pd.concat(
                (
                    pd.Series(obj.odims, index=obj.odims),
                    pd.Series(other.odims, index=other.odims),
                ),
                axis=1,
                sort=False,
            ).sort_index()
            o_arr0, o_arr1 = odims[0].isna().values, odims[1].isna().values
            d_arr0, d_arr1 = ddims[0].isna().values, ddims[1].isna().values
            # rol = right hand side, origin, lower
            rol = int(np.where(~o_arr1 == 1)[0].min())
            roh = int(np.where(~o_arr1 == 1)[0].max() + 1)
            rdl = int(np.where(~d_arr1 == 1)[0].min())
            rdh = int(np.where(~d_arr1 == 1)[0].max() + 1)
            lol = int(np.where(~o_arr0 == 1)[0].min())
            loh = int(np.where(~o_arr0 == 1)[0].max() + 1)
            ldl = int(np.where(~d_arr0 == 1)[0].min())
            ldh = int(np.where(~d_arr0 == 1)[0].max() + 1)
            if obj.array_backend != "sparse":
                other_arr = xp.zeros((
                    other.shape[0],
                    other.shape[1],
                    len(odims),
                    len(ddims),
                ))
                other_arr[:] = xp.nan
                other_arr[:, :, rol:roh, rdl:rdh] = other.values
                obj_arr = xp.zeros((
                    obj.shape[0],
                    obj.shape[1],
                    len(odims),
                    len(ddims),
                ))
                obj_arr[:] = xp.nan
                obj_arr[:, :, lol:loh, ldl:ldh] = obj.values
            else:
                obj_arr = broadcast_origin_development(obj.values, loh - lol, ldh - ldl)
                other_arr = broadcast_origin_development(
                    other.values, roh - rol, rdh - rdl
                )
                other_arr.coords[2] = other_arr.coords[2] + rol
                other_arr.coords[3] = other_arr.coords[3] + rdl
                obj_arr.coords[2] = obj_arr.coords[2] + lol
                obj_arr.coords[3] = obj_arr.coords[3] + ldl
                other_arr.shape = (
                    other.shape[0],
                    other.shape[1],
                    len(odims),
                    len(ddims),
                )
                obj_arr.shape = (obj.shape[0], obj.shape[1], len(odims), len(ddims))
            obj.odims = np.array(odims.index)
            if isinstance(obj.ddims, pd.DatetimeIndex):
                obj.ddims = pd.DatetimeIndex(ddims.index)
            else:
                obj.ddims = np.array(ddims.index)
            obj.values = obj_arr
            other.values = other_arr
        return obj, other

    @staticmethod
    def _slice_or_nan(obj, other, k):
        """Return a broadcastable slice or NaNs for missing slices"""
        if k in obj.groups.indices.keys():
            return obj.obj.iloc[obj.groups.indices[k]]
        else:
            other = other.obj.iloc[other.groups.indices[k]]
            new_obj = obj.obj.iloc[:1] * 0
            labels = list(set(other.key_labels).intersection(set(new_obj.key_labels)))
            new_idx = (
                other.index
                .set_index(labels)
                .join(new_obj.index.set_index(labels))
                .reset_index()
            )
            new_idx = new_idx[new_obj.key_labels].iloc[-1:]
            new_obj.index = new_idx
            return new_obj

    @staticmethod
    def _get_key_union(obj, other):
        # fmt: off
        return set(
            list(obj.groups.indices.keys())
            + list(other.groups.indices.keys())
        )
        # fmt: on

    def _arithmetic_mapper(self, obj, other, f):
        """Use Dask if available, otherwise basic list comprehension"""
        if db and obj.obj.array_backend == "sparse":
            _warn_dask_parallel_deprecated()
            bag = db.from_sequence(self._get_key_union(obj, other))
            bag = bag.map(f, self, obj, other)
            c = bag.compute(scheduler="threads")
        else:
            c = [f(k, self, obj, other) for k in self._get_key_union(obj, other)]
        return concat(c, 0).sort_index()

    def __add__(self, other):
        """
        Element-wise addition.

        Examples
        --------
        Adding a scalar shifts every observed cell.

        .. testsetup::

            import chainladder as cl

        .. testcode::

            tri = cl.Triangle(
                data={
                    'origin': [1985, 1985, 1986],
                    'valuation': [1985, 1986, 1986],
                    'paid': [100, 150, 80],
                },
                origin='origin',
                valuation='valuation',
                columns=['paid'],
                cumulative=True,
            )
            print(tri + 10)

        .. testoutput::
           :options: +NORMALIZE_WHITESPACE

                 12     24
            1985  110.0  160.0
            1986   90.0    NaN
        """
        obj, other = self._validate_arithmetic(other)
        if isinstance(obj, TriangleGroupBy):

            def f(k, self, obj, other):
                # fmt: off
                return (self._slice_or_nan(obj, other, k) +
                        self._slice_or_nan(other, obj, k))
                # fmt: on

            obj = self._arithmetic_mapper(obj, other, f)
        else:
            xp = obj.get_array_module()
            obj.values = xp.nan_to_num(obj.values) + xp.nan_to_num(other)
        return self._arithmetic_cleanup(obj)

    def __radd__(self, other):
        return self if other == 0 else self.__add__(other)

    def __sub__(self, other):
        """
        Element-wise subtraction.

        Examples
        --------
        .. testsetup::

            import chainladder as cl

        .. testcode::

            tri = cl.Triangle(
                data={
                    'origin': [1985, 1985, 1986],
                    'valuation': [1985, 1986, 1986],
                    'paid': [100, 150, 80],
                },
                origin='origin',
                valuation='valuation',
                columns=['paid'],
                cumulative=True,
            )
            print(tri - 10)

        .. testoutput::
           :options: +NORMALIZE_WHITESPACE

                12     24
            1985  90.0  140.0
            1986  70.0    NaN
        """
        obj, other = self._validate_arithmetic(other)
        if isinstance(obj, TriangleGroupBy):

            def f(k, self, obj, other):
                # fmt: off
                return (self._slice_or_nan(obj, other, k) -
                        self._slice_or_nan(other, obj, k))
                # fmt: on

            obj = self._arithmetic_mapper(obj, other, f)
        else:
            xp = obj.get_array_module()
            obj.values = xp.nan_to_num(obj.values) - xp.nan_to_num(other)
        return self._arithmetic_cleanup(obj)

    def __rsub__(self, other):
        obj, other = self._validate_arithmetic(other)
        xp = obj.get_array_module()
        obj.values = xp.nan_to_num(other) - xp.nan_to_num(obj.values)
        return self._arithmetic_cleanup(obj)

    def __len__(self):
        return self.shape[0]

    # A Triangle is a 4-D container, not a 1-D sequence. Without this, Python
    # falls back to the legacy iteration protocol (repeatedly calling
    # __getitem__(0), __getitem__(1), ...), which treats the integer as a
    # column label and raises. That also makes libraries such as pandas
    # misclassify a Triangle as a sequence (see is_sequence) and attempt to
    # iterate it when formatting a Triangle stored in a DataFrame cell,
    # crashing the display. Declaring the type non-iterable makes pandas fall
    # back to str(triangle) and render the summary instead (GH #142).
    __iter__ = None

    def __neg__(self):
        obj = self.copy()
        obj.values = -obj.values
        return self._clear_result(obj)

    def __pos__(self):
        return self

    def __abs__(self):
        obj = self.copy()
        obj.values = abs(obj.values)
        return self._clear_result(obj)

    def __mul__(self, other):
        """
        Element-wise multiplication.

        Examples
        --------
        .. testsetup::

            import chainladder as cl

        .. testcode::

            tri = cl.Triangle(
                data={
                    'origin': [1985, 1985, 1986],
                    'valuation': [1985, 1986, 1986],
                    'paid': [100, 150, 80],
                },
                origin='origin',
                valuation='valuation',
                columns=['paid'],
                cumulative=True,
            )
            print(tri * 2)

        .. testoutput::
           :options: +NORMALIZE_WHITESPACE

                 12     24
            1985  200.0  300.0
            1986  160.0    NaN
        """
        obj, other = self._validate_arithmetic(other)
        if isinstance(obj, TriangleGroupBy):

            def f(k, self, obj, other):
                # fmt: off
                return (self._slice_or_nan(obj, other, k) *
                        self._slice_or_nan(other, obj, k))
                # fmt: on

            obj = self._arithmetic_mapper(obj, other, f)
        else:
            obj.values = obj.values * other
        return self._clear_result(obj)

    def __rmul__(self, other):
        return self if other == 1 else self.__mul__(other)

    def __pow__(self, other):
        obj, other = self._validate_arithmetic(other)
        if isinstance(obj, TriangleGroupBy):

            def f(k, self, obj, other):
                # fmt: off
                return (self._slice_or_nan(obj, other, k) **
                        self._slice_or_nan(other, obj, k))
                # fmt: on

            obj = self._arithmetic_mapper(obj, other, f)
        else:
            xp = obj.get_array_module()
            obj.values = xp.nan_to_num(obj.values) ** other
        return self._clear_result(obj)

    def __round__(self, other):
        obj = self.copy()
        xp = obj.get_array_module()
        obj.values = xp.round(obj.values, other)
        return self._clear_result(obj)

    def __truediv__(self, other: Any):
        """
        Implements the true division operator, /, on the triangle.

        Parameters
        ----------

        other: Any
        The thing that divides the triangle.

        Examples
        --------
        Dividing by a scalar scales the triangle. Dividing two columns is the
        usual way to form a ratio triangle, such as paid-to-incurred.

        .. testsetup::

            import chainladder as cl

        .. testcode::

            tri = cl.Triangle(
                data={
                    'origin': [1985, 1985, 1986],
                    'valuation': [1985, 1986, 1986],
                    'paid': [100, 150, 80],
                    'incurred': [120, 160, 100],
                },
                origin='origin',
                valuation='valuation',
                columns=['paid', 'incurred'],
                cumulative=True,
            )
            print(tri['paid'] / 2)

        .. testoutput::
           :options: +NORMALIZE_WHITESPACE

                12    24
            1985  50.0  75.0
            1986  40.0   NaN

        .. testcode::

            print(tri['paid'] / tri['incurred'])

        .. testoutput::
           :options: +NORMALIZE_WHITESPACE

                    12      24
            1985  0.833333  0.9375
            1986  0.800000     NaN
        """
        obj, other = self._validate_arithmetic(other)
        if isinstance(obj, TriangleGroupBy):

            def f(k, self, obj, other):
                # fmt: off
                return (self._slice_or_nan(obj, other, k) /
                        self._slice_or_nan(other, obj, k))
                # fmt: on

            obj = self._arithmetic_mapper(obj, other, f)
        else:
            obj.values = obj.values / other
        return self._clear_result(obj)

    def __rtruediv__(self, other):
        obj = self.copy()
        obj.values = other / self.values
        obj.values = num_to_nan(obj.values)
        return self._clear_result(obj)

    def equals(self, other: object) -> bool:
        """
        Test whether ``other`` is a Triangle that holds the same values.

        Use ``equals`` to compare whole triangles. ``==`` between two triangles
        returns the same answer for now, with a ``FutureWarning``, and will
        compare element by element in a future release, as it does for pandas
        objects. See #1395.

        Parameters
        ----------
        other: object
            The object to compare with.

        Returns
        -------
        bool
            True if ``other`` is a Triangle and both triangles hold the same
            values, False otherwise.

        Notes
        -----
        Only the values are compared, and missing values are read as zero, so a
        missing cell equals a zero cell. Index, column, origin and development
        labels are not compared. Triangles on different array backends are
        moved to a common backend first.
        """
        if not isinstance(other, TriangleDunders):
            return False
        from chainladder import options

        backend = options.ARRAY_PRIORITY[
            min([
                options.ARRAY_PRIORITY.index(x)
                for x in [self.array_backend, other.array_backend]
            ])
        ]
        x, y = self.set_backend(backend), other.set_backend(backend)
        xp = x.get_array_module()
        return bool(xp.all(xp.nan_to_num(x.values) == xp.nan_to_num(y.values)))

    @_deprecated_rename("equals", version="1.0.0")
    def __eq__(self, other):
        return self.equals(other)

    def __contains__(self, value):
        return self.__dict__.get(value, None) is not None

    def _compare(self, value, op):
        """
        Compare the Triangle elementwise against a scalar, array or Triangle.

        Missing values propagate, so any comparison involving one is
        ``False``. That follows IEEE 754, and matches numpy and pandas.

        Parameters
        ----------
        value:
            The right-hand operand. A Triangle is reduced to its values,
            after moving both operands onto a common array backend.
        op: Callable
            A binary operator from the ``operator`` module.

        Returns
        -------
        Triangle of bool
        """
        left = self
        if isinstance(value, TriangleDunders):
            from chainladder import options

            backend = options.ARRAY_PRIORITY[
                min([
                    options.ARRAY_PRIORITY.index(x)
                    for x in [self.array_backend, value.array_backend]
                ])
            ]
            left = self.set_backend(backend)
            value = value.set_backend(backend).values
        obj = left.copy()
        obj.values = op(obj.values, value)
        return self._clear_result(obj)

    def __lt__(self, value):
        return self._compare(value, operator.lt)

    def __le__(self, value):
        return self._compare(value, operator.le)

    def __gt__(self, value):
        return self._compare(value, operator.gt)

    def __ge__(self, value):
        return self._compare(value, operator.ge)

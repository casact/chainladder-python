# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from chainladder.methods.chainladder import Chainladder
from chainladder.development import DevelopmentBase, Development
from chainladder.utils.utility_functions import RandomStateMixin
import numpy as np
import pandas as pd
from warnings import warn


class BootstrapODPSample(DevelopmentBase, RandomStateMixin):
    """
    Class to generate bootstrap samples of triangles.  The triangle must have
    a single index.  It may have several columns, and each column is resampled
    separately.  An integer ``random_state`` gives every column the same seed,
    so the columns draw from the same random stream.  Fitting Chainladder to a
    sample with more than one column fails for now (see #1715).

    Parameters
    ----------
    n_sims: int (default=1000)
        Number of simulations to generate
    n_periods: integer, optional (default=-1)
        number of origin periods to be used in the ldf average calculation. For
        all origin periods, set n_periods=-1
    hat_adj: bool (default=True)
        Adjust standardized Pearson residuals with the hat matrix adjustment
        factor.  If False, or if the hat matrix cannot be computed, the
        residuals are resampled without an adjustment.
    drop: tuple or list of tuples
        Drops specific origin/development combination(s) from residual sample
    drop_high: bool or list of bool (default=None)
        Drops highest link ratio(s) from residual sample
    drop_low: bool or list of bool (default=None)
        Drops lowest link ratio(s) from residual sample
    drop_valuation: str or list of str (default=None)
        Drops specific valuation periods from residual sample. str must be date
        convertible.
    random_state: int, RandomState instance, Generator or None, optional (default=None)
        If int, random_state is the seed used by the random number generator;
        If a RandomState instance or a Generator from ``np.random.default_rng``,
        random_state is the random number generator;
        If None, ``fit`` draws an integer seed from the RandomState instance
        used by np.random and keeps it as ``random_state_``. With several
        columns, each column then draws its own seed, so the columns' draws
        stay independent.
    process_dist: str or None (default="gamma")
        Distribution of the process variance that a method fit on the sample
        adds to each future incremental cell. ``"gamma"`` draws gamma noise
        with variance ``scale_`` times the expected value. ``None`` leaves
        process variance out, so ``full_triangle_`` and ``ultimate_`` carry
        parameter risk only and ``process_variance_`` is ``None``.

    Attributes
    ----------
    resampled_triangles_: Triangle
        A set of triangles represented by each simulation
    scale_:
        The scale parameter to be used in generating process risk
    random_state_: int, RandomState instance or Generator
        The seed the draws used: ``random_state`` when it is an integer, a
        RandomState instance or a Generator, otherwise the integer ``fit`` drew. Passing it
        back as ``random_state`` repeats the run, except on a triangle with
        several columns fitted with ``random_state=None``: each column drew its
        own seed and ``random_state_`` seeds only the process-variance draws,
        so calling ``np.random.seed`` before ``fit`` repeats that run instead.
        The triangles ``transform`` returns carry an integer seed as
        ``random_state_`` for the process-variance draws. It is
        ``random_state_`` when that is an integer. A RandomState instance or a
        Generator gives one integer drawn from it after the residual draws, so
        every method fit on the same triangles draws the same process variance.

    See Also
    --------
    MackChainladder : Estimates prediction error for chainladder reserves.

    Examples
    --------

    Generate ODP bootstrap samples of the RAA sample triangle. The estimator
    re-samples standardized Pearson residuals to produce ``n_sims`` synthetic
    triangles stacked along the index axis of ``resampled_triangles_``, and
    exposes the scale parameter ``scale_`` used to generate process risk.
    ``random_state`` and a small ``n_sims`` keep the output deterministic
    and fast.

    .. testsetup::

        import warnings
        warnings.filterwarnings("ignore")
        import chainladder as cl

    .. testcode::

        raa = cl.load_sample('raa')
        boot = cl.BootstrapODPSample(n_sims=100, random_state=42).fit(raa)
        print(boot.resampled_triangles_.shape)
        print(round(float(boot.scale_), 2))

    .. testoutput::

        (100, 1, 10, 10)
        983.64

    Because ``resampled_triangles_`` is itself a Triangle (with the simulation
    index along the first axis), it can be fed straight into any downstream
    reserving estimator to obtain a stochastic distribution of ultimates and
    IBNR. Below, a deterministic chain-ladder is fit on the resampled triangle
    and the total IBNR is summarised across the 100 simulations.

    .. testcode::

        sims = cl.BootstrapODPSample(
            n_sims=100, random_state=42
        ).fit_transform(raa)
        ibnr = cl.Chainladder().fit(sims).ibnr_.sum('origin')
        print(ibnr.shape)
        print(round(float(ibnr.mean()), 2))
        print(round(float(ibnr.std()), 2))

    .. testoutput::

        (100, 1, 1, 1)
        50366.03
        16440.11

    The estimator also supports a leave-one-out sensitivity check on the
    residual distribution. Setting ``drop_high=True`` excludes the highest
    link ratio in each development column before computing residuals, without
    making any outlier judgement, so the resulting ``scale_`` measures how
    influential the column maxima are on the bootstrap. For the RAA triangle
    this shrinks ``scale_`` from 983.64 to 648.94.

    .. testcode::

        boot_dh = cl.BootstrapODPSample(
            n_sims=100, random_state=42, drop_high=True
        ).fit(raa)
        print(round(float(boot_dh.scale_), 2))

    .. testoutput::

        648.94

    Two further levers control how the residual pool is built. ``n_periods``
    restricts the internal ``Development`` fit to the most recent origin
    periods, which changes the Pearson residuals and therefore ``scale_``,
    while ``hat_adj=False`` resamples the residuals without the hat matrix
    adjustment. ``scale_`` comes from the unadjusted residuals either way,
    so the second value below matches the default fit.

    .. testcode::

        short_hist = cl.BootstrapODPSample(
            n_sims=100, random_state=42, n_periods=3
        ).fit(raa)
        no_hat = cl.BootstrapODPSample(
            n_sims=100, random_state=42, hat_adj=False
        ).fit(raa)
        print(round(float(short_hist.scale_), 2))
        print(round(float(no_hat.scale_), 2))

    .. testoutput::

        322.4
        983.64
    """

    def __init__(
        self,
        n_sims=1000,
        n_periods=-1,
        hat_adj=True,
        drop=None,
        drop_high=None,
        drop_low=None,
        drop_valuation=None,
        random_state=None,
        process_dist="gamma",
    ):
        self.n_sims = n_sims
        self.n_periods = n_periods
        self.hat_adj = hat_adj
        self.drop = drop
        self.drop_high = drop_high
        self.drop_low = drop_low
        self.drop_valuation = drop_valuation
        self.random_state = random_state
        self.process_dist = process_dist

    def fit(self, X, y=None, sample_weight=None):
        if self.process_dist not in ("gamma", None):
            raise ValueError(
                f"process_dist must be 'gamma' or None, got {self.process_dist!r}."
            )
        self._record_random_state()
        if X.shape[1] > 1:
            from chainladder.utils.utility_functions import concat

            # With random_state=None each column draws its own seed, so the
            # columns' residual draws are independent. An integer or a
            # RandomState instance or a Generator is passed to every column.
            column_state = None if self.random_state is None else self.random_state_
            params = {**self.get_params(), "random_state": column_state}
            out = []
            for i in range(X.shape[1]):
                column = BootstrapODPSample(**params)
                # The per-column fits skip the sims seed draw below, so a shared
                # RandomState instance or Generator advances only once.
                column._column = True
                out.append(column.fit(X.iloc[:, i]))
            xp = X.get_array_module(out[0].design_matrix_)
            self.design_matrix_ = xp.concatenate(
                [i.design_matrix_[None] for i in out], axis=0
            )
            self.hat_ = xp.concatenate([i.hat_[None] for i in out], axis=0)
            self.resampled_triangles_ = concat(
                [i.resampled_triangles_ for i in out], axis=1
            )
            self.scale_ = xp.array([i.scale_ for i in out])
            self.w_ = out[0].w_
        else:
            backend = X.array_backend
            if backend == "sparse":
                X = X.set_backend("numpy")
            else:
                X = X.copy()
            xp = X.get_array_module()
            if len(X) != 1:
                raise ValueError("Only single index triangles are supported")
            if type(X.ddims) is not np.ndarray:
                raise ValueError("Triangle must be expressed with development lags")
            obj = Development(
                n_periods=self.n_periods,
                drop=self.drop,
                drop_high=self.drop_high,
                drop_low=self.drop_low,
                drop_valuation=self.drop_valuation,
            ).fit_transform(X)
            self.w_ = obj.w_
            obj = Chainladder().fit(obj)
            # Works for only a single triangle - can we generalize this
            exp_incr_triangle = obj.full_expectation_.cum_to_incr().values[
                0, 0, :, : X.shape[-1]
            ]
            exp_incr_triangle = xp.nan_to_num(exp_incr_triangle) * obj.X_.nan_triangle
            self.design_matrix_ = self._get_design_matrix(X)
            if self.hat_adj:
                try:
                    self.hat_ = self._get_hat(X, exp_incr_triangle)
                except np.linalg.LinAlgError:
                    warn(
                        "Could not compute hat matrix.  Resampling residuals "
                        "without the hat matrix adjustment."
                    )
                    self.hat_ = None
            else:
                self.hat_ = None
            self.resampled_triangles_, self.scale_ = self._get_simulation(
                X, exp_incr_triangle
            )
            # n_obs = xp.nansum(self.w_)
            # n_origin_params = X.shape[2]
            # n_dev_params = X.shape[3] - 1
            # deg_free = n_obs - n_origin_params - n_dev_params
            # deg_free_adj_fctr = xp.sqrt(n_obs / deg_free)
        if not vars(self).get("_column", False):
            # Drawn once, after the residual draws, so the resampled triangles
            # match a run that never draws it.
            self._sims_seed = self._integer_seed(self.random_state_)
        return self

    def _get_simulation(self, X, exp_incr_triangle):
        xp = X.get_array_module()
        k_value = 1  # for ODP Poisson
        unscaled_residuals = (
            (X.cum_to_incr().values - exp_incr_triangle)
            / xp.sqrt(xp.abs(exp_incr_triangle**k_value))
        )[0, 0, ...]
        w_ = self.w_[0, 0]
        w_[:, 1:] * w_[:, 1:]
        w_ = xp.concatenate((w_[:, 0:1], w_), axis=1)
        unscaled_residuals = unscaled_residuals * w_
        pearson_chi_sq = sum(sum(xp.nan_to_num(unscaled_residuals) ** 2))
        if self.hat_ is None:
            standardized_residuals = unscaled_residuals
        else:
            standardized_residuals = self.hat_ * unscaled_residuals
        n_params = self.design_matrix_.shape[1]
        degree_freedom = xp.nansum(X.nan_triangle) - n_params
        # Shapland has a hetero adjustment to degree_freedom here
        # He also adjusts the residuals for the hetero adjustment
        scale_phi = pearson_chi_sq / degree_freedom
        k, v, o, d = X.shape
        resids = xp.reshape(standardized_residuals, (k, v, o * d))

        adj_resid_dist = resids[xp.isfinite(resids)]  # Missing k,v dimensions
        # Suggestions from Using the ODP Bootstrap Model: A Practitioners Guide
        adj_resid_dist = adj_resid_dist[adj_resid_dist != 0]
        if len(adj_resid_dist) == 0:
            raise ValueError(
                "The triangle has no nonzero residuals to resample, so it cannot be bootstrapped."
            )
        adj_resid_dist = adj_resid_dist - xp.mean(adj_resid_dist)
        random_state = self._get_random_state(xp)
        resampled_residual = [
            (
                random_state.choice(
                    adj_resid_dist, size=exp_incr_triangle.shape, replace=True
                )
                * (exp_incr_triangle * 0 + 1)
            )[None, ...]
            for item in range(self.n_sims)
        ]
        resampled_residual = xp.concatenate(tuple(resampled_residual), 0).reshape(
            self.n_sims, exp_incr_triangle.shape[0], exp_incr_triangle.shape[1]
        )
        b = xp.repeat(exp_incr_triangle[None, ...], self.n_sims, 0)
        resampled_triangles = (resampled_residual * xp.sqrt(abs(b)) + b).cumsum(2)
        resampled_triangles = resampled_triangles[None, ...].swapaxes(0, 1)
        obj = X.copy()
        obj.values = resampled_triangles
        if X.key_labels == ["Total"]:
            obj.index = pd.DataFrame({"Simulation_#": np.arange(self.n_sims)})
        else:
            obj_idx = pd.concat([X.index] * self.n_sims, ignore_index=True)
            obj_idx["Simulation_#"] = np.arange(self.n_sims)
            obj.index = obj_idx
        return obj, scale_phi

    def _get_design_matrix(self, X):
        """The design matrix used in hat matrix adjustment (Shapland eq3.12)"""
        xp = X.get_array_module()
        w = X.nan_triangle
        arr = xp.diag(w[:, 0])
        intra_beta = xp.zeros((w.shape[0], w.shape[1] - 1))
        arr = xp.concatenate((arr, intra_beta), axis=1)
        for i in range(w.shape[1] - 1):
            len_alpha = len(w[:, i + 1][~xp.isnan(w[:, i + 1])])
            intra_alpha = xp.diag(w[:, i + 1])[:len_alpha, :]
            intra_beta[:, i] = 1
            intra_beta = intra_beta[:len_alpha, :]
            intra_arr = xp.concatenate((intra_alpha, intra_beta), axis=1)
            arr = xp.concatenate((arr, intra_arr), axis=0)
        return arr

    def _get_hat(self, X, exp_incr_triangle):
        """The hat matrix adjustment (Shapland eq3.23)"""
        xp = X.get_array_module()
        weight_matrix = xp.diag(
            pd.DataFrame(exp_incr_triangle).unstack().dropna().values
        )
        design_matrix = self.design_matrix_
        hat = xp.matmul(
            xp.matmul(
                xp.matmul(
                    design_matrix,
                    xp.linalg.inv(
                        xp.matmul(
                            design_matrix.T, xp.matmul(weight_matrix, design_matrix)
                        )
                    ),
                ),
                design_matrix.T,
            ),
            weight_matrix,
        )
        hat = xp.diagonal(
            xp.sqrt(
                xp.divide(
                    1,
                    abs(1 - hat),
                    out=xp.zeros_like(hat),
                    where=~xp.isclose(hat, 1, rtol=0, atol=1e-12),
                )
            )
        )
        total_length = X.nan_triangle.shape[0]
        reshaped_hat = xp.reshape(hat[:total_length], (1, total_length))
        indices = xp.nansum(X.nan_triangle, axis=0).cumsum().astype(int)
        for num, item in enumerate(indices[:-1]):
            col_length = int(indices[num + 1] - indices[num])
            col = xp.reshape(
                hat[int(indices[num]) : int(indices[num + 1])], (1, col_length)
            )
            nans = xp.repeat(
                xp.array([xp.nan])[None, :], total_length - col_length, axis=1
            )
            col = xp.concatenate((col, nans), axis=1)
            reshaped_hat = xp.concatenate((reshaped_hat, col), axis=0)
        return reshaped_hat.T

    def _get_hetero_adjustment(self):
        pass

    def transform(self, X):
        """
        If X and self are of different shapes, align self to X, else
        return self.

        Parameters
        ----------
        X: Triangle
            The triangle to be transformed

        Returns
        -------
            X_new: New triangle with transformed attributes.
        """
        X_new = X.copy()
        X_new = self.resampled_triangles_
        X_new.scale_ = self.scale_
        X_new.random_state_ = self._sims_seed
        X_new.process_dist = self.process_dist
        return X_new

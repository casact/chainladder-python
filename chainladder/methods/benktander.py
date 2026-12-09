# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
from chainladder.methods import MethodBase
from chainladder.utils.utility_functions import RandomStateMixin
import numpy as np
import pandas as pd


class Benktander(MethodBase, RandomStateMixin):
    """
    The Benktander (or iterated Bornhuetter-Ferguson) IBNR model

    Parameters
    ----------
    apriori: float, optional (default=1.0)
        Multiplier for the sample_weight used in the Benktander method
        method. If sample_weight is already an apriori measure of ultimate,
        then use 1.0
    n_iters: int, optional (default=1)
        Number of iterations to use in the Benktander model.
        When n_iters=1, the result is equivalent to the BornhuetterFerguson method.
        When n_iters>>1, the result converges to the traditional Chainladder model.
    apriori_sigma: float, optional (default=0.0)
        Standard deviation of the apriori.  When used in conjunction with the
        bootstrap model, the model samples aprioris from a lognormal distribution
        using this argument as a standard deviation.
    random_state: int, RandomState instance or None, optional (default=None)
        Seed for sampling from the apriori distribution.  This is ignored when
        using as a deterministic method.
        If int, random_state is the seed used by the random number generator;
        If RandomState instance, random_state is the random number generator;
        If None, ``fit`` draws an integer seed from the RandomState instance
        used by np.random and keeps it as ``random_state_``, and each
        ``predict`` draws a new seed the same way, so its aprioris differ from
        the fit's. Pass an integer to get the same aprioris from ``fit`` and
        every ``predict``. A RandomState instance keeps advancing, so each
        ``predict`` continues its sequence.
    mack_stats: bool, optional (default=False)
        When True and ``n_iters=1``, ``fit`` also computes the analytical
        prediction error of the Bornhuetter-Ferguson reserve after Mack (2008),
        "The Prediction Error of Bornhuetter/Ferguson", ASTIN Bulletin 38(1),
        with the square root restored by the Correction Note in ASTIN Bulletin
        38(2). The development pattern ``cdf_`` gives the selected pattern
        ``z``, and the method estimates the variance parameters ``s2`` from the
        incremental losses and the apriori ultimates. When False, none of this
        runs and the results match earlier versions.
    apriori_cv: float, optional (default=0.0)
        Coefficient of variation of the apriori ultimate, ``s.e.(U) / U`` in
        Mack (2008). Used only when ``mack_stats=True``.
    tail_cv: float, optional (default=0.5)
        Coefficient of variation of the share of the ultimate paid after the
        last development age. Mack (2008) calls 50% a plausible choice when no
        outside estimate exists. Used only when ``mack_stats=True``.

    Attributes
    ----------
    ultimate_: Triangle
        The ultimate losses per the method
    ibnr_: Triangle
        The IBNR per the method
    random_state_: int, RandomState instance or None
        The seed the apriori draws used: ``random_state`` when it is an integer
        or a RandomState instance, otherwise the integer ``fit`` drew. Passing
        it back as ``random_state`` repeats the draws. It is ``random_state``
        itself when ``apriori_sigma`` is 0, since no draw is made.
    process_risk_: Triangle
        Present only when ``mack_stats=True``. Process error of the reserve by
        origin, ``sqrt(U * (s2 summed over future ages))``.
    parameter_risk_: Triangle
        Present only when ``mack_stats=True``. Estimation error of the reserve
        by origin, combining the uncertainty of the apriori and of the pattern.
    mack_std_err_: Triangle
        Present only when ``mack_stats=True``. Prediction error of the reserve
        by origin.
    total_process_risk_: Triangle
        Present only when ``mack_stats=True``. Process error of the total
        reserve.
    total_parameter_risk_: Triangle
        Present only when ``mack_stats=True``. Estimation error of the total
        reserve. It uses the correlation ``1 / (1 + |i - j|)`` between the
        apriori ultimates of origins ``i`` and ``j`` and the Dirichlet
        correlation of Mack (2008) between the pattern estimates.
    total_mack_std_err_: DataFrame
        Present only when ``mack_stats=True``. Prediction error of the total
        reserve.
    bf_sigma2_: Triangle
        Present only when ``mack_stats=True``. The variance parameters ``s2``
        by development age, with the share paid after the last age in the
        final column. Ages with fewer than two observations and the tail take
        values from a regression of ``log(s2)`` on ``abs(y)``.

    See Also
    --------
    Chainladder : Projects ultimate losses entirely from development patterns.
    ExpectedLoss : Uses only an apriori expected ultimate.
    BornhuetterFerguson : Blends development with an apriori ultimate.
    CapeCod : Estimates apriori loss ratios from exposure.

    Examples
    --------
    Benktander is the iterated Bornhuetter-Ferguson model. Like BF, it
    requires a per-origin apriori expected ultimate supplied through
    ``sample_weight``. The ``n_iters`` parameter interpolates between BF
    (``n_iters=1``) and chainladder (``n_iters`` large): each additional
    iteration shifts the ultimate further toward the chainladder estimate.

    .. testsetup::

        import chainladder as cl

    .. testcode::

        xyz = cl.load_sample("xyz")
        ibnr = cl.Benktander().fit(X=xyz["Paid"], sample_weight=xyz["Premium"].latest_diagonal).ibnr_
        print(ibnr)

    .. testoutput::

                      2261
        1998           NaN
        1999    115.472127
        2000    914.033812
        2001   2432.394513
        2002   6037.026677
        2003  13928.934651
        2004  33925.451475
        2005  69724.761575
        2006  73410.593920
        2007  52977.560411
        2008  45873.769490

    When `n_iters=1`, the model is exactly the same as the BornhuetterFerguson model.

    .. testcode::

        xyz = cl.load_sample("xyz")
        bk_ibnr = (
            cl.Benktander(n_iters=1)
            .fit(X=xyz["Paid"], sample_weight=xyz["Premium"].latest_diagonal)
            .ibnr_
        )
        bf_ibnr = (
            cl.BornhuetterFerguson()
            .fit(X=xyz["Paid"], sample_weight=xyz["Premium"].latest_diagonal)
            .ibnr_
        )
        print(bk_ibnr - bf_ibnr)

    .. testoutput::

              2261
        1998   NaN
        1999   NaN
        2000   NaN
        2001   NaN
        2002   NaN
        2003   NaN
        2004   NaN
        2005   NaN
        2006   NaN
        2007   NaN
        2008   NaN

    When `n_iters>>1`, the model converges to the traditional Chainladder model.

    .. testcode::

        xyz = cl.load_sample("xyz")
        bk_ibnr = cl.Benktander(n_iters=1000).fit(X=xyz["Paid"], sample_weight=xyz["Premium"].latest_diagonal).ibnr_
        cl_ibnr = cl.Chainladder().fit(xyz["Paid"]).ibnr_
        print(bk_ibnr - cl_ibnr)

    .. testoutput::

                      2261
        1998           NaN
        1999           NaN
        2000           NaN
        2001  1.455192e-11
        2002 -7.275958e-12
        2003  7.275958e-12
        2004  1.455192e-11
        2005 -1.455192e-11
        2006  2.910383e-11
        2007 -5.820766e-11
        2008 -7.275958e-11
    """

    def __init__(
        self,
        apriori=1.0,
        n_iters=1,
        apriori_sigma=0,
        random_state=None,
        mack_stats=False,
        apriori_cv=0.0,
        tail_cv=0.5,
    ):
        self.apriori = apriori
        self.n_iters = n_iters
        self.apriori_sigma = apriori_sigma
        self.random_state = random_state
        self.mack_stats = mack_stats
        self.apriori_cv = apriori_cv
        self.tail_cv = tail_cv

    def fit(self, X, y=None, sample_weight=None):
        """
        Applies the Benktander technique to triangle **X**

        Parameters
        ----------
        X: Triangle
            Loss data to which the model will be applied.
        y: None
            Ignored
        sample_weight: Triangle
            Required exposure to be used in the calculation.

        Returns
        -------
        self: object
            Returns the instance itself.

        Examples
        --------
        Fit returns the estimator itself, with ``ultimate_`` populated. The
        repr shows non-default parameters.

        .. testsetup::

            import chainladder as cl

        .. testcode::

            xyz = cl.load_sample("xyz")
            ultimate = (
                cl.Benktander(apriori=1, n_iters=2)
                .fit(X=xyz["Paid"], sample_weight=xyz["Premium"].latest_diagonal)
                .ultimate_
            )
            print(ultimate)

        .. testoutput::

                          2261
            1998  15822.000000
            1999  24908.397003
            2000  37547.676656
            2001  40511.198946
            2002  49417.354765
            2003  50042.095135
            2004  82437.601111
            2005  95417.171135
            2006  88485.508416
            2007  66882.788227
            2008  50708.755370

        """
        if sample_weight is None:
            raise ValueError("sample_weight is required.")

        super().fit(X, y, sample_weight)
        self._record_random_state(draws=self.apriori_sigma != 0)
        self.expectation_ = self._get_benktander_aprioris(
            X, sample_weight, self.random_state_
        )
        self.ultimate_ = self._get_ultimate(self.X_, self.expectation_)
        self.process_variance_ = self._include_process_variance()
        if getattr(self, "mack_stats", False):
            self._set_mack_stats()
        return self

    def predict(self, X, sample_weight=None):
        """
        Predicts the Benktander ultimate on a new triangle **X**

        Parameters
        ----------
        X: Triangle
            Loss data to which the model will be applied.
        sample_weight: Triangle
            Required exposure to be used in the calculation.

        Returns
        -------
        X_new: Triangle
            Loss data with Benktander ultimate applied. When ``X``
            carries simulated process variance (for example from
            ``BootstrapODPSample``), the predicted ultimate includes it,
            matching ``fit()``.

        Examples
        --------
        Fit on a prior-period view of the data, then apply the model to the
        current Triangle and a refreshed apriori.

        .. testsetup::

            import chainladder as cl

        .. testcode::

            tr = cl.load_sample('ukmotor')
            tr_prior = tr[tr.valuation < tr.valuation_date]
            apriori_prior = cl.Chainladder().fit(tr_prior).ultimate_ * 0 + 14000
            apriori = cl.Chainladder().fit(tr).ultimate_ * 0 + 14000
            model = cl.Benktander(apriori=1.0, n_iters=2).fit(
                tr_prior, sample_weight=apriori_prior
            )
            ultimate = model.predict(tr, sample_weight=apriori).ultimate_
            print(ultimate)

        .. testoutput::

                          2261
            2007  12690.000000
            2008  12746.000000
            2009  13642.189922
            2010  12740.812082
            2011  13516.188545
            2012  15914.716737
            2013  17193.715555
        """
        if sample_weight is None:
            raise ValueError("sample_weight is required.")
        X_new = super().predict(X, sample_weight)
        X_new.expectation_ = self._get_benktander_aprioris(
            X, sample_weight, self.random_state
        )
        X_new.ultimate_ = self._get_ultimate(X_new, X_new.expectation_)
        X_new.process_variance_ = self._include_process_variance(X_new)
        X_new.n_iters = self.n_iters
        X_new.apriori = self.apriori
        return X_new

    def _get_benktander_aprioris(self, X, sample_weight, seed):
        """
        Private method to establish Benktander Apriori

        ``fit`` passes the seed it recorded as ``random_state_``, so passing
        that seed back as ``random_state`` repeats the fit's aprioris.
        ``predict`` passes ``random_state``, so with ``random_state=None`` it
        draws new aprioris instead of repeating the fit's.
        """
        xp = X.get_array_module()
        if self.apriori_sigma != 0:
            random_state = self._check_random_state(seed, xp)
            # Draw from lognormal with E[apriori] = self.apriori and SD = self.apriori_sigma.
            cov = self.apriori_sigma / self.apriori
            sigma_log = np.sqrt(np.log1p(cov**2))
            mu_log = np.log(self.apriori) - 0.5 * sigma_log**2
            apriori = random_state.lognormal(mu_log, sigma_log, X.shape[0])
            apriori = apriori.reshape(X.shape[0], -1)[..., None, None]
            apriori = sample_weight * apriori
            apriori.index = X.index.copy()
        else:
            apriori = sample_weight * self.apriori
        apriori.columns = sample_weight.columns
        return apriori

    def _get_ultimate(self, X, expectation):
        from chainladder.utils.utility_functions import num_to_nan

        ld = X.incr_to_cum().latest_diagonal
        ultimate = X.incr_to_cum().copy()
        cdf = self._align_cdf(ultimate.val_to_dev(), expectation)
        backend = cdf.array_backend
        xp = cdf.get_array_module()
        cdf = cdf.sort_index()
        ld = ld.sort_index()
        expectation = expectation.sort_index()
        ultimate = ultimate.sort_index()
        cdf = (1 - 1 / num_to_nan(cdf.values))[None]
        exponents = xp.arange(self.n_iters + 1)
        exponents = xp.reshape(exponents, tuple([len(exponents)] + [1] * 4))
        cdf = cdf ** ((cdf + 1e-16) / (cdf + 1e-16) * exponents)
        cdf = xp.nan_to_num(cdf)
        a = xp.sum(cdf[:-1, ...], 0) * xp.nan_to_num(ld.set_backend(backend).values)
        b = cdf[-1, ...] * xp.nan_to_num(expectation.set_backend(backend).values)
        ultimate.values = num_to_nan(a + b)
        ultimate.array_backend = backend
        ultimate.ddims = self.cdf_.ddims[: ultimate.shape[-1]]
        return self._set_ult_attr(ultimate)

    def _set_mack_stats(self):
        """Set the Mack (2008) prediction error attributes on the estimator."""
        if self.n_iters != 1:
            raise ValueError(
                "mack_stats follows Mack (2008), which covers the "
                f"Bornhuetter-Ferguson reserve, so it needs n_iters=1, got {self.n_iters}."
            )
        for name, value in (("apriori_cv", self.apriori_cv), ("tail_cv", self.tail_cv)):
            if not np.isscalar(value) or not value >= 0:
                raise ValueError(
                    f"{name} must be a number of at least 0, got {value!r}."
                )
        X = self.X_.set_backend("numpy")
        cum = X.values if X.is_cumulative else X.incr_to_cum().values
        incr = X.cum_to_incr().values if X.is_cumulative else X.values
        prior = self.expectation_.set_backend("numpy").values[..., 0]
        n_dev = cum.shape[-1]
        cdf = np.broadcast_to(
            self.cdf_.set_backend("numpy").values[..., 0:1, :n_dev],
            cum.shape[:2] + (1, n_dev),
        )
        shape = cum.shape[:2]
        proc = np.full(shape + (cum.shape[2],), np.nan)
        est = np.full_like(proc, np.nan)
        tot_proc = np.full(shape, np.nan)
        tot_est = np.full(shape, np.nan)
        sigma2 = np.full(shape + (n_dev + 1,), np.nan)
        for a in range(shape[0]):
            for b in range(shape[1]):
                z = 1 / cdf[a, b, 0]
                y = np.append(np.diff(z, prepend=0.0), 1 - z[-1])
                s2, var_y = _mack_bf_parameters(
                    incr[a, b], prior[a, b], y, self.tail_cv
                )
                observed = ~np.isnan(cum[a, b])
                latest = np.where(
                    observed.any(-1), n_dev - 1 - np.argmax(observed[:, ::-1], -1), -1
                )
                out = _mack_bf_msep(prior[a, b], latest, y, s2, var_y, self.apriori_cv)
                proc[a, b], est[a, b], tot_proc[a, b], tot_est[a, b] = out
                sigma2[a, b] = s2
        ult = self.ultimate_
        self.process_risk_ = self._mack_stat_triangle(ult, np.sqrt(proc))
        self.parameter_risk_ = self._mack_stat_triangle(ult, np.sqrt(est))
        self.mack_std_err_ = self._mack_stat_triangle(ult, np.sqrt(proc + est))
        total = ult.iloc[:, :, 0:1, :]
        self.total_process_risk_ = self._mack_stat_triangle(
            total, np.sqrt(tot_proc)[..., None]
        )
        self.total_parameter_risk_ = self._mack_stat_triangle(
            total, np.sqrt(tot_est)[..., None]
        )
        self.total_mack_std_err_ = pd.DataFrame(
            np.sqrt(tot_proc + tot_est), index=ult.index, columns=ult.columns
        )
        s2_tri = self.X_.set_backend("numpy").iloc[:, :, 0:1, :].copy()
        s2_tri.values = np.zeros(s2_tri.shape[:3] + (n_dev + 1,))
        s2_tri.values = sigma2[:, :, None, :]
        s2_tri.ddims = np.append(self.X_.ddims, 9999)
        s2_tri._set_slicers()
        self.bf_sigma2_ = s2_tri

    @staticmethod
    def _mack_stat_triangle(template, values):
        obj = template.set_backend("numpy").copy()
        obj.values = values[..., None]
        return obj.set_backend(template.array_backend)


def _mack_bf_parameters(incr, prior, y, tail_cv):
    """
    Estimate the Mack (2008) variance parameters for one triangle.

    ``incr`` holds incremental losses by origin and development age, ``prior``
    the apriori ultimates by origin and ``y`` the pattern increments with the
    tail share last. Equation (4) gives ``s2`` for ages with at least two
    observations. A least squares line of ``log(s2)`` on ``abs(y)`` fills the
    other ages and the tail, and the tail gets 0 when its share is 0.
    Equation (6) gives the variance of each pattern increment, and ``tail_cv``
    sets the variance of the tail share.
    """
    n_dev = incr.shape[-1]
    s2 = np.full(n_dev + 1, np.nan)
    weight = np.zeros(n_dev)
    ok_prior = np.isfinite(prior) & (prior > 0)
    for k in range(n_dev):
        seen = ~np.isnan(incr[:, k]) & ok_prior
        weight[k] = prior[seen].sum()
        if seen.sum() >= 2:
            resid = (incr[seen, k] - prior[seen] * y[k]) ** 2 / prior[seen]
            s2[k] = resid.sum() / (seen.sum() - 1)
    fit = np.isfinite(s2) & (s2 > 0)
    if fit.sum() >= 2:
        slope, intercept = np.polyfit(np.abs(y[fit]), np.log(s2[fit]), 1)
        fill = ~np.isfinite(s2)
        s2[fill] = np.exp(intercept + slope * np.abs(y[fill]))
    if y[-1] == 0:
        s2[-1] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        var_y = np.append(s2[:n_dev] / weight, (tail_cv * y[-1]) ** 2)
    return s2, var_y


def _mack_bf_msep(prior, latest, y, s2, var_y, apriori_cv, corr_prior=None):
    """
    Mack (2008) process and estimation error of the BF reserve.

    ``latest`` gives each origin's latest development index, or -1 for an
    origin with no data. Equation (7) bounds the variance of the cumulative
    pattern. The total estimation error adds the covariances of Section 5,
    with the correlation of the apriori ultimates from ``corr_prior`` (default
    ``1 / (1 + |i - j|)``) and the Dirichlet correlation of the pattern with
    the square root from the Correction Note. Returns per-origin process and
    estimation variances and their totals.
    """
    z = np.cumsum(y)
    cum_fwd = np.cumsum(var_y)
    cum_bwd = np.cumsum(var_y[::-1])[::-1] - var_y
    var_z = np.minimum(cum_fwd, cum_bwd)
    has = latest >= 0
    idx = np.where(has, latest, 0)
    z_now = np.where(has, z[idx], 0.0)
    vz_now = np.where(has, var_z[idx], 0.0)
    future_s2 = np.array([s2[i + 1 :].sum() for i in latest])
    se_prior = apriori_cv * prior
    proc = prior * future_s2
    est = (prior**2 + se_prior**2) * vz_now + se_prior**2 * (1 - z_now) ** 2
    n = len(prior)
    pos = np.arange(n)
    if corr_prior is None:
        corr_prior = 1 / (1 + np.abs(pos[:, None] - pos[None, :]))
    hi = np.maximum(z_now[:, None], z_now[None, :])
    lo = np.minimum(z_now[:, None], z_now[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        corr_z = np.sqrt(lo * (1 - hi) / (hi * (1 - lo)))
    corr_z = np.nan_to_num(corr_z)
    cov = corr_prior * np.outer(se_prior * (1 - z_now), se_prior * (1 - z_now))
    cov = cov + corr_z * np.outer(np.sqrt(vz_now) * prior, np.sqrt(vz_now) * prior)
    used = np.isfinite(prior) & (prior != 0)
    if not used.any() or not (
        np.isfinite(proc[used]).all() and np.isfinite(est[used]).all()
    ):
        return proc, est, np.nan, np.nan
    cov = np.where(np.outer(used, used), cov, 0.0)
    total_est = est[used].sum() + cov.sum() - np.trace(cov)
    total_proc = proc[used].sum()
    return proc, est, total_proc, total_est

import chainladder as cl
import numpy as np
import pandas as pd
import pytest


def test_bs_sample(raa):
    tri = raa
    a = (
        cl
        .Development()
        .fit(cl.BootstrapODPSample(n_sims=40000).fit_transform(tri).mean())
        .ldf_
    )
    b = cl.Development().fit_transform(tri).ldf_
    assert tri.get_array_module().all(abs(((a - b) / b).values) < 0.005)


def test_bs_multiple_cols():
    assert cl.BootstrapODPSample().fit_transform(
        cl.load_sample("berqsherm").iloc[0]
    ).shape == (1000, 4, 8, 8)


def test_multi_index(clrd):
    tri = clrd["CumPaidLoss"].sum()
    resampled_triangles = cl.BootstrapODPSample().fit(tri).resampled_triangles_
    expected = pd.concat([tri.index] * 1000, ignore_index=True)
    expected["Simulation_#"] = np.arange(1000)
    pd.testing.assert_frame_equal(resampled_triangles.index, expected)


def test_hat_adjustment_is_zero_at_corners(genins):
    """
    Check that the hat adjustment factor is exactly 0 at the two corner cells,
    and that one ``random_state`` gives one hat matrix and one set of draws.

    Each corner cell has a parameter of its own, so 1 - H_ii is 0 there and its
    residual stays out of the resampling pool (Shapland and Leong 2010,
    section 3.2). Any other value at those cells can change the draws for a fixed
    ``random_state``, so every fit must match the first in all of ``hat_`` and
    ``resampled_triangles_``.
    """
    tri = genins
    first = cl.BootstrapODPSample(n_sims=10, random_state=42).fit(tri)
    assert first.hat_[0, -1] == 0
    assert first.hat_[-1, 0] == 0
    for _ in range(4):
        model = cl.BootstrapODPSample(n_sims=10, random_state=42).fit(tri)
        np.testing.assert_array_equal(model.hat_, first.hat_)
        np.testing.assert_array_equal(
            model.resampled_triangles_.values, first.resampled_triangles_.values
        )


@pytest.mark.parametrize(
    "sample_name,scales", [("genins", (10, 1000)), ("raa", (1000,))]
)
def test_bootstrap_is_scale_invariant(sample_name, scales):
    """
    Check that rescaling a triangle keeps the corner hat adjustment factors at
    0 and leaves the resampled triangles and Chainladder IBNR invariant up to
    scale (#1695).

    Floating-point round-off in ``1 - H_ii`` at the corner cells used to bypass
    the exact ``(1 - hat) != 0`` guard, turning 0 into ~1e8 and changing the
    draws.
    """
    tri = cl.load_sample(sample_name)
    base = cl.BootstrapODPSample(n_sims=100, random_state=42).fit(tri)
    assert base.hat_[0, -1] == 0
    assert base.hat_[-1, 0] == 0
    base_ibnr = (
        cl.Chainladder().fit(base.resampled_triangles_).ibnr_.sum("origin").values
    )
    for scale in scales:
        scaled = cl.BootstrapODPSample(n_sims=100, random_state=42).fit(tri * scale)
        assert scaled.hat_[0, -1] == 0
        assert scaled.hat_[-1, 0] == 0
        np.testing.assert_allclose(
            scaled.resampled_triangles_.values / scale,
            base.resampled_triangles_.values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        scaled_ibnr = (
            cl.Chainladder().fit(scaled.resampled_triangles_).ibnr_.sum("origin").values
            / scale
        )
        np.testing.assert_allclose(scaled_ibnr, base_ibnr, rtol=1e-12, atol=1e-12)


def test_bootstrap_sparse_backend_is_scale_invariant(genins):
    """Check that rescaling a sparse-backed triangle is also invariant (#1695)."""
    tri = genins.set_backend("sparse")
    base = cl.BootstrapODPSample(n_sims=100, random_state=42).fit(tri)
    scaled = cl.BootstrapODPSample(n_sims=100, random_state=42).fit(tri * 1000)
    assert scaled.hat_[0, -1] == 0
    assert scaled.hat_[-1, 0] == 0
    np.testing.assert_allclose(
        _dense(scaled.resampled_triangles_.values) / 1000,
        _dense(base.resampled_triangles_.values),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_bootstrap_high_leverage_non_corner_not_zeroed(raa):
    """
    A valid non-corner cell with leverage close to 1 (but well above float64
    round-off) must keep its finite adjustment factor instead of being zeroed
    by a loose ``isclose`` tolerance (#1695).
    """
    tri = raa.set_backend("numpy")
    tri.values[0, 0, 0, :] *= 1e5
    tri = tri.set_backend(raa.array_backend)
    boot = cl.BootstrapODPSample(n_sims=10, random_state=42).fit(tri)
    assert boot.hat_[0, -1] == 0
    assert boot.hat_[-1, 0] == 0
    assert boot.hat_[0, -2] > 100


def _bootstrap_run(tri, random_state):
    """Return the resampled values and the Chainladder ultimates for one run."""
    sims = cl.BootstrapODPSample(n_sims=20, random_state=random_state).fit_transform(
        tri
    )
    return sims.values, cl.Chainladder().fit(sims).ultimate_.values


def _dense(values):
    """Return ``values`` as a numpy array, densifying a sparse array."""
    return np.asarray(values.todense() if hasattr(values, "todense") else values)


def _assert_runs_differ(first, second):
    """Check that two runs differ in both the resampled values and the ultimates."""
    for a, b in zip(first, second):
        assert not np.array_equal(_dense(a), _dense(b), equal_nan=True)


def test_random_state_zero_reproduces_ultimates(raa):
    """
    Check that ``random_state=0`` reproduces the process-variance draws.

    Seed 0 used to give the process-variance step an unseeded generator, so
    the resampled triangles repeated and the ultimates did not (#1568).
    """
    first, second = _bootstrap_run(raa, 0), _bootstrap_run(raa, 0)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_random_state_none_uses_global_generator(raa):
    """
    Check that ``random_state=None`` draws from the global ``np.random``
    generator, as the docstring says, so ``np.random.seed`` repeats a run.
    """
    np.random.seed(1)
    first = _bootstrap_run(raa, None)
    np.random.seed(1)
    second = _bootstrap_run(raa, None)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_random_state_accepts_random_state_instance(raa):
    """
    Check that a ``RandomState`` instance is used as the generator.

    The resampled triangles match those from the integer seed the instance
    was built with.
    """
    from_instance = _bootstrap_run(raa, np.random.RandomState(42))
    np.testing.assert_array_equal(
        from_instance[0], _bootstrap_run(raa, np.random.RandomState(42))[0]
    )
    np.testing.assert_array_equal(from_instance[0], _bootstrap_run(raa, 42)[0])


def test_different_seeds_give_different_draws(raa):
    """
    Check the converse of the three tests above. Different integer seeds,
    different global ``np.random`` seeds with ``random_state=None``, and
    ``RandomState`` instances built from different seeds give different
    resampled triangles and ultimates.
    """
    _assert_runs_differ(_bootstrap_run(raa, 0), _bootstrap_run(raa, 1))
    np.random.seed(1)
    first = _bootstrap_run(raa, None)
    np.random.seed(2)
    _assert_runs_differ(first, _bootstrap_run(raa, None))
    _assert_runs_differ(
        _bootstrap_run(raa, np.random.RandomState(42)),
        _bootstrap_run(raa, np.random.RandomState(43)),
    )


def test_random_state_none_records_the_seed(raa):
    """
    Check that ``fit`` records the integer it draws for ``random_state=None``
    as ``random_state_``, and that passing it back repeats the run (#1568).
    """
    model = cl.BootstrapODPSample(n_sims=20).fit(raa)
    seed = model.random_state_
    assert isinstance(seed, int)
    sims = model.transform(raa)
    assert sims.random_state == seed
    ultimate = cl.Chainladder().fit(sims).ultimate_.values
    repeat = _bootstrap_run(raa, seed)
    np.testing.assert_array_equal(sims.values, repeat[0])
    np.testing.assert_array_equal(ultimate, repeat[1])


def test_random_state_given_is_recorded(raa):
    """Check that an integer or an instance passed in is kept as ``random_state_``."""
    assert cl.BootstrapODPSample(n_sims=5, random_state=42).fit(raa).random_state_ == 42
    generator = np.random.RandomState(42)
    model = cl.BootstrapODPSample(n_sims=5, random_state=generator).fit(raa)
    assert model.random_state_ is generator


def test_random_state_none_independent_columns(raa):
    """
    Check that with several columns and ``random_state=None`` each column draws
    its own seed, so two identical columns resample differently, that
    ``np.random.seed`` repeats the run, and that an integer seed is still shared
    by every column.
    """
    tri = raa.copy()
    tri["copy"] = tri["values"]

    def resampled(random_state=None):
        model = cl.BootstrapODPSample(n_sims=5, random_state=random_state).fit(tri)
        return _dense(model.resampled_triangles_.values)

    np.random.seed(3)
    first = resampled()
    assert not np.allclose(np.nan_to_num(first[:, 0]), np.nan_to_num(first[:, 1]))
    np.random.seed(3)
    np.testing.assert_array_equal(first, resampled())
    seeded = resampled(7)
    np.testing.assert_array_equal(seeded[:, 0], seeded[:, 1])


def test_check_random_state_on_a_module_with_its_own_generator():
    """
    Check that ``RandomStateMixin._check_random_state`` builds a generator
    from the array module's own ``random.RandomState`` when it has one, as
    cupy does, and returns an instance of that class unchanged. A stub module
    stands in for cupy, which the test suite does not install.
    """
    from types import SimpleNamespace

    from chainladder.utils.utility_functions import RandomStateMixin

    class StubRandomState:
        def __init__(self, seed=None):
            self.seed = seed

    xp = SimpleNamespace(random=SimpleNamespace(RandomState=StubRandomState))
    built = RandomStateMixin._check_random_state(42, xp)
    assert isinstance(built, StubRandomState) and built.seed == 42
    assert RandomStateMixin._check_random_state(built, xp) is built


def test_hat_matrix_fallback_leaves_hat_adj_unchanged():
    # The hat matrix of this quarterly triangle cannot be computed (#33), so
    # fit falls back to residuals without the hat matrix adjustment.
    tri = cl.load_sample("quarterly")["paid"]
    est = cl.BootstrapODPSample(n_sims=10, random_state=42)
    with pytest.warns(UserWarning, match="Could not compute hat matrix"):
        est.fit(tri)
    assert est.hat_ is None
    assert est.hat_adj is True
    assert est.get_params()["hat_adj"] is True
    assert not hasattr(est, "had_adj")


def test_sample_carries_process_settings_as_values(raa):
    """
    Check that the sample carries ``process_dist``, ``scale_`` and the seed as
    plain values, with no method bound to the sample (#1703).
    """
    model = cl.BootstrapODPSample(n_sims=10, random_state=42).fit(raa)
    sims = model.transform(raa)
    assert sims.process_dist == "gamma"
    assert sims.scale_ == model.scale_
    assert sims.random_state == 42
    assert not hasattr(sims, "_get_process_variance")


@pytest.mark.parametrize(
    "estimator",
    [cl.Chainladder, cl.MackChainladder, cl.Benktander, cl.BornhuetterFerguson],
)
def test_process_dist_none_gives_parameter_risk_only(raa, estimator):
    """
    Check that ``process_dist=None`` leaves process variance out of fit and
    predict, keeps ``scale_`` as fitted, and leaves the gamma draws unchanged
    for the default (#1703).
    """
    kwargs = (
        {} if estimator in (cl.Chainladder, cl.MackChainladder) else {"apriori": 1.0}
    )
    weight = None if not kwargs else raa.latest_diagonal * 0 + 60000
    with_pv = cl.BootstrapODPSample(n_sims=50, random_state=42).fit_transform(raa)
    without = cl.BootstrapODPSample(
        n_sims=50, random_state=42, process_dist=None
    ).fit_transform(raa)
    assert without.process_dist is None
    assert without.scale_ == with_pv.scale_
    assert np.allclose(without.values, with_pv.values, equal_nan=True)

    noisy = estimator(**kwargs).fit(with_pv, sample_weight=weight)
    plain = estimator(**kwargs).fit(without, sample_weight=weight)
    assert noisy.process_variance_ is not None
    assert plain.process_variance_ is None
    assert not np.allclose(noisy.ultimate_.values, plain.ultimate_.values)
    assert np.allclose(
        plain.full_triangle_.values[..., -1:], plain.ultimate_.values, equal_nan=True
    )
    pred = plain.predict(without, sample_weight=weight)
    assert pred.process_variance_ is None
    assert np.allclose(pred.ultimate_.values, plain.ultimate_.values, equal_nan=True)


def test_process_dist_rejects_unknown_values(raa):
    """Check that ``fit`` rejects a ``process_dist`` it cannot draw."""
    with pytest.raises(ValueError, match="process_dist must be"):
        cl.BootstrapODPSample(n_sims=5, process_dist="od poisson").fit(raa)


def test_methods_reject_unknown_process_dist_on_the_sample(raa):
    """
    Check that a method fit rejects a sample whose ``process_dist`` was
    changed after sampling to a value it cannot draw.
    """
    sims = cl.BootstrapODPSample(n_sims=5, random_state=42).fit_transform(raa)
    sims.process_dist = "od poisson"
    with pytest.raises(ValueError, match="process_dist must be"):
        cl.Chainladder().fit(sims)


def test_fit_on_a_copy_or_slice_uses_its_own_values(raa):
    """
    Check that a copy fits like the sample and a slice of simulations fits
    with its own rows. The draws used to come from the original sample, so a
    fit on ``sims.iloc[:5]`` returned all the simulations (#1703, #1706).
    """
    sims = cl.BootstrapODPSample(n_sims=10, random_state=42).fit_transform(raa)
    full = cl.Chainladder().fit(sims)
    assert np.allclose(
        cl.Chainladder().fit(sims.copy()).ultimate_.values,
        full.ultimate_.values,
        equal_nan=True,
    )
    part = cl.Chainladder().fit(sims.iloc[:5])
    assert part.ultimate_.shape == (5, 1, 10, 1)
    assert part.process_variance_ is not None
    assert part.process_variance_.shape[0] == 5


def test_check_lack_of_non_zero_residuals(clrd):
    """
    Check that ``fit`` raises a clear error when the triangle has no nonzero residuals.
    """
    t = clrd.loc["Adriatic Ins Co", "othliab"]["CumPaidLoss"]
    with pytest.raises(ValueError, match="no nonzero residuals"):
        cl.BootstrapODPSample(n_sims=5).fit(t)

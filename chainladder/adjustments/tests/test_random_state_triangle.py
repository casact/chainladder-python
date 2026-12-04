"""Tests for the seed a ``BootstrapODPSample`` triangle carries (#1749)."""

import warnings

import numpy as np
import pytest

import chainladder as cl
from chainladder.utils.utility_functions import RandomStateMixin


def _two_fit_gap(sims):
    first = cl.Chainladder().fit(sims).ibnr_.sum().sum()
    second = cl.Chainladder().fit(sims).ibnr_.sum().sum()
    return abs(first - second)


def test_triangle_is_a_random_state_mixin(raa):
    """Check that ``Triangle`` inherits ``RandomStateMixin``."""
    assert isinstance(raa, RandomStateMixin)


def test_sims_carry_random_state_(raa):
    """Check that the sampled triangle carries the seed as ``random_state_``."""
    sims = cl.BootstrapODPSample(n_sims=10, random_state=42).fit_transform(raa)
    assert vars(sims)["random_state_"] == 42
    assert "random_state" not in vars(sims)


@pytest.mark.parametrize(
    "make_state",
    [np.random.RandomState, np.random.default_rng],
    ids=["RandomState", "default_rng"],
)
def test_instance_gives_repeatable_process_variance(raa, make_state):
    """
    Check that two fits on the same sims draw the same process variance when
    the sample came from a ``RandomState`` instance or a ``Generator``.
    """
    sims = cl.BootstrapODPSample(n_sims=20, random_state=make_state(42)).fit_transform(
        raa
    )
    assert isinstance(vars(sims)["random_state_"], int)
    assert _two_fit_gap(sims) == 0


def test_instance_leaves_resampled_triangles_unchanged(raa):
    """
    Check that the integer seed for the sims is drawn after the residual
    draws, so the resampled triangles match a run made from the same state.
    """
    model = cl.BootstrapODPSample(n_sims=20, random_state=np.random.RandomState(42))
    sims = model.fit_transform(raa)
    again = cl.BootstrapODPSample(
        n_sims=20, random_state=np.random.RandomState(42)
    ).fit(raa)
    np.testing.assert_array_equal(sims.values, again.resampled_triangles_.values)


def test_default_rng_is_repeatable(raa):
    """Check that generators built from the same seed give the same sims."""
    first = cl.BootstrapODPSample(
        n_sims=20, random_state=np.random.default_rng(7)
    ).fit_transform(raa)
    second = cl.BootstrapODPSample(
        n_sims=20, random_state=np.random.default_rng(7)
    ).fit_transform(raa)
    np.testing.assert_array_equal(first.values, second.values)
    assert vars(first)["random_state_"] == vars(second)["random_state_"]
    np.testing.assert_array_equal(
        cl.Chainladder().fit(first).ultimate_.values,
        cl.Chainladder().fit(second).ultimate_.values,
    )


def test_default_rng_draws_apriori(genins):
    """Check that ``Benktander`` accepts a ``Generator`` for the apriori draws."""
    weight = genins.latest_diagonal * 0 + 5_000_000

    def ultimate(seed):
        return (
            cl
            .Benktander(apriori=1, n_iters=2, apriori_sigma=0.1, random_state=seed)
            .fit(genins, sample_weight=weight)
            .ultimate_.values
        )

    np.testing.assert_array_equal(
        ultimate(np.random.default_rng(3)), ultimate(np.random.default_rng(3))
    )


def test_random_state_alias_warns(raa):
    """
    Check that ``random_state`` on a triangle warns and returns
    ``random_state_``, and that setting it sets ``random_state_``.
    """
    sims = cl.BootstrapODPSample(n_sims=10, random_state=42).fit_transform(raa)
    with pytest.warns(FutureWarning, match="random_state_"):
        assert sims.random_state == 42
    with pytest.warns(FutureWarning, match="random_state_"):
        sims.random_state = 5
    assert vars(sims)["random_state_"] == 5


def test_random_state_alias_on_a_plain_triangle(raa):
    """Check that a triangle with no seed has no ``random_state``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        assert not hasattr(raa, "random_state")


def test_arithmetic_clears_random_state_(raa):
    """Check that arithmetic drops ``random_state_`` with the other settings."""
    sims = cl.BootstrapODPSample(n_sims=10, random_state=42).fit_transform(raa)
    assert "random_state_" not in vars(sims * 2)
    assert "random_state_" not in vars(sims.copy().clear_rand_est_attr())


class _FakeRandom:
    RandomState = np.random.RandomState


class _FakeXp:
    random = _FakeRandom


def test_generator_seeds_a_backend_random_state():
    # A backend with its own ``random.RandomState``, such as cupy, gets one
    # seeded by an integer drawn from the Generator.
    state = RandomStateMixin._check_random_state(np.random.default_rng(3), _FakeXp)
    expected = np.random.default_rng(3).integers(np.iinfo(np.int32).max)
    assert isinstance(state, np.random.RandomState)
    assert state.randint(1000) == np.random.RandomState(expected).randint(1000)


def test_integer_seed_from_none_uses_the_global_generator():
    np.random.seed(5)
    first = RandomStateMixin._integer_seed(None)
    np.random.seed(5)
    assert RandomStateMixin._integer_seed(None) == first


def test_get_random_state_before_fit():
    est = cl.BootstrapODPSample(random_state=11)
    assert "random_state_" not in vars(est)
    assert est._get_random_state().randint(1000) == np.random.RandomState(11).randint(
        1000
    )

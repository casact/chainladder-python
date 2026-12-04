import chainladder as cl
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone


def test_grid(clrd):
    # Load Data
    medmal_paid = clrd.groupby("LOB").sum().loc["medmal"]["CumPaidLoss"]
    medmal_prem = (
        clrd.groupby("LOB").sum().loc["medmal"]["EarnedPremDIR"].latest_diagonal
    )

    # Pipeline
    dev = cl.Development()
    tail = cl.TailCurve()
    benk = cl.Benktander()

    steps = [("dev", dev), ("tail", tail), ("benk", benk)]
    pipe = cl.Pipeline(steps)

    # Prep Benktander Grid Search with various assumptions, and a scoring function
    param_grid = dict(benk__n_iters=[250], benk__apriori=[1.00])
    scoring = {"IBNR": lambda x: x.named_steps.benk.ibnr_.sum()}

    grid = cl.GridSearch(pipe, param_grid, scoring=scoring)
    # Perform Grid Search
    grid.fit(medmal_paid, benk__sample_weight=medmal_prem)
    assert (
        grid.results_["IBNR"][0]
        == cl
        .Benktander(n_iters=250, apriori=1)
        .fit(
            cl.TailCurve().fit_transform(cl.Development().fit_transform(medmal_paid)),
            sample_weight=medmal_prem,
        )
        .ibnr_.sum()
    )


@pytest.fixture
def tri(clrd):
    tri = clrd.groupby("LOB").sum()[["CumPaidLoss", "IncurLoss", "EarnedPremDIR"]]
    tri["CaseIncurredLoss"] = tri["IncurLoss"] - tri["CumPaidLoss"]
    return tri


dev = [
    cl.Development,
    cl.ClarkLDF,
    cl.Trend,
    cl.IncrementalAdditive,
    lambda: cl.MunichAdjustment(paid_to_incurred=("CumPaidLoss", "CaseIncurredLoss")),
    lambda: cl.CaseOutstanding(paid_to_incurred=("CumPaidLoss", "CaseIncurredLoss")),
]
tail = [cl.TailCurve, cl.TailConstant, cl.TailBondy, cl.TailClark]
ibnr = [
    cl.Chainladder,
    cl.BornhuetterFerguson,
    lambda: cl.Benktander(n_iters=2),
    cl.CapeCod,
]


@pytest.mark.parametrize("dev", dev)
@pytest.mark.parametrize("tail", tail)
@pytest.mark.parametrize("ibnr", ibnr)
def test_pipeline(tri, dev, tail, ibnr):
    X = tri[["CumPaidLoss", "CaseIncurredLoss"]]
    sample_weight = tri["EarnedPremDIR"].latest_diagonal
    cl.Pipeline(steps=[("dev", dev()), ("tail", tail()), ("ibnr", ibnr())]).fit_predict(
        X, sample_weight=sample_weight
    ).ibnr_.sum("origin").sum("columns").sum()


@pytest.fixture(scope="module")
def loo_pipe():
    return cl.Pipeline([("dev", cl.Development()), ("model", cl.Chainladder())])


@pytest.fixture(scope="module")
def loo_search(loo_pipe):
    raa = cl.load_sample("raa")
    return cl.GridSearch(
        loo_pipe,
        cl.GridSearch.leave_one_out_grid(raa),
        scoring={"ibnr": cl.GridSearch.ibnr, "ldf": cl.GridSearch.ldf},
    ).fit(raa)


LOO_COMPARISONS = {
    "ibnr": [cl.GridSearch.comparisons.change, cl.GridSearch.comparisons.share],
    "ldf": [cl.GridSearch.comparisons.base, cl.GridSearch.comparisons.scenario],
}


@pytest.fixture(scope="module")
def loo_table(loo_search):
    return loo_search.compare_results(
        base="base",
        result_labels=cl.GridSearch.leave_one_out_grid_labels,
        result_comparisons=LOO_COMPARISONS,
    )


def test_leave_one_out_base_row_matches_plain_fit(loo_pipe, loo_search):
    """The base candidate drops nothing, so it reproduces a plain fit."""
    raa = cl.load_sample("raa")
    plain = clone(loo_pipe).fit(raa)
    assert loo_search.results_["dev__drop"][0] is None
    assert loo_search.results_["ibnr"][0] == float(plain.named_steps.model.ibnr_.sum())


def test_leave_one_out_grid_covers_every_observed_ratio():
    """The grid holds the base plus one (origin, age) per observed ratio."""
    raa = cl.load_sample("raa")
    grid = cl.GridSearch.leave_one_out_grid(raa)
    observed = int(np.sum(~np.isnan(raa.link_ratio.values)))
    assert list(grid) == ["dev__drop"]
    assert len(grid["dev__drop"]) == observed + 1
    assert grid["dev__drop"][1] == ("1981", 12)
    assert list(cl.GridSearch.leave_one_out_grid(raa, step="ldf")) == ["ldf__drop"]


def test_leave_one_out_grid_rejects_more_than_one_column(clrd):
    """A triangle with several columns has no single set of link ratios."""
    with pytest.raises(ValueError):
        cl.GridSearch.leave_one_out_grid(clrd.sum()[["CumPaidLoss", "IncurLoss"]])


def test_leave_one_out_grid_rejects_more_than_one_index(clrd):
    """Development(drop=...) drops a cell in every index row, so one row per ratio needs one index."""
    lob = clrd.groupby("LOB").sum()["CumPaidLoss"]
    with pytest.raises(ValueError, match="X has 6 and 1"):
        cl.GridSearch.leave_one_out_grid(lob)


def test_leave_one_out_grid_survives_clone(loo_search):
    """clone keeps the grid, so GridSearch stays an sklearn estimator."""
    copied = clone(loo_search)
    assert copied.param_grid == loo_search.param_grid
    assert set(loo_search.get_params(deep=False)) == {
        "error_score",
        "estimator",
        "n_jobs",
        "param_grid",
        "scoring",
        "verbose",
    }


def test_leave_one_out_grid_labels():
    """The labels name each value by origin and age and name the base fit base."""
    base = cl.GridSearch.leave_one_out_grid_labels(None)
    assert base.name == "base"
    assert list(base.index) == ["origin", "age"]
    pair = cl.GridSearch.leave_one_out_grid_labels(("1985", 60))
    assert pair.name == "1985, 60"
    assert pair.tolist() == ["1985", 60]


def test_builtin_scorers_run_in_parallel(loo_pipe):
    """The built-in scorers pickle as GridSearch methods, so n_jobs=2 gives the same results."""
    raa = cl.load_sample("raa")
    grid = {"dev__drop": cl.GridSearch.leave_one_out_grid(raa)["dev__drop"][:4]}
    scoring = {"ibnr": cl.GridSearch.ibnr, "ldf": cl.GridSearch.ldf}
    serial = cl.GridSearch(loo_pipe, grid, scoring, n_jobs=1).fit(raa).results_
    parallel = cl.GridSearch(loo_pipe, grid, scoring, n_jobs=2).fit(raa).results_
    assert serial["ibnr"].tolist() == parallel["ibnr"].tolist()
    for left, right in zip(serial["ldf"], parallel["ldf"]):
        assert left.equals(right)


def test_compare_results_keeps_results_order(loo_search, loo_table):
    """compare_results leaves the rows in results_ order and labels them by origin and age."""
    assert len(loo_table) == 45
    assert list(loo_table.columns) == [
        "origin",
        "age",
        "ibnr_change",
        "ibnr_share",
        "ldf_base",
        "ldf_scenario",
    ]
    assert loo_table.index[0] == "1981, 12"
    assert list(zip(loo_table["origin"], loo_table["age"])) == list(
        loo_search.results_["dev__drop"][1:]
    )


def test_compare_results_sorted_by_ibnr_change(loo_table):
    """Sorting by the absolute IBNR change puts 1985 at 60 first."""
    table = loo_table.sort_values("ibnr_change", key=abs, ascending=False)
    top = table.iloc[0]
    assert table.index[0] == "1985, 60"
    assert (top["origin"], top["age"]) == ("1985", 60)
    assert top["ibnr_change"] == pytest.approx(3362.8852, abs=1e-3)
    assert top["ldf_base"] == pytest.approx(1.1134, abs=1e-4)
    assert top["ldf_scenario"] == pytest.approx(1.1525, abs=1e-4)


def test_compare_results_marks_single_ratio_ages(loo_table):
    """Dropping the only ratio at an age leaves no factor, so ldf_scenario is NaN."""
    row = loo_table.loc["1981, 108"]
    assert np.isnan(row["ldf_scenario"])
    assert row["ldf_base"] == pytest.approx(1.0092, abs=1e-4)


def test_compare_results_without_comparisons_keeps_scores(loo_search):
    """A scoring key without comparisons keeps its column from results_."""
    table = loo_search.compare_results(
        "base",
        result_labels=cl.GridSearch.leave_one_out_grid_labels,
        result_comparisons={"ldf": [cl.GridSearch.comparisons.scenario]},
    )
    assert list(table.columns) == ["origin", "age", "ibnr", "ldf_scenario"]
    assert table["ibnr"].tolist() == loo_search.results_["ibnr"][1:].tolist()


def test_compare_results_keeps_raw_index_for_other_grids(loo_pipe):
    """An ordinary grid keeps its results_ index and its own scorer columns."""
    raa = cl.load_sample("raa")
    search = cl.GridSearch(
        loo_pipe,
        {"dev__average": ["volume", "simple"]},
        scoring={"ibnr": cl.GridSearch.ibnr, "n": lambda model: 1},
    ).fit(raa)
    table = search.compare_results(
        0, result_comparisons={"ibnr": LOO_COMPARISONS["ibnr"]}
    )
    assert list(table.index) == [1]
    assert list(table.columns) == ["ibnr_change", "ibnr_share", "n"]


def test_compare_results_ldf_on_an_ordinary_grid_has_no_age(loo_pipe):
    """Without age labels there is no dropped age, so the ldf columns are NaN."""
    raa = cl.load_sample("raa")
    search = cl.GridSearch(
        loo_pipe,
        {"dev__average": ["volume", "simple"]},
        scoring={"ldf": cl.GridSearch.ldf},
    ).fit(raa)
    table = search.compare_results(
        0, result_comparisons={"ldf": LOO_COMPARISONS["ldf"]}
    )
    assert list(table.index) == [1]
    assert list(table.columns) == ["ldf_base", "ldf_scenario"]
    assert table.isna().all().all()


def test_compare_results_accepts_a_single_scorer(loo_pipe):
    """A scoring callable that is not a dict keeps its score column and the results_ order."""
    raa = cl.load_sample("raa")
    search = cl.GridSearch(
        loo_pipe,
        {"dev__average": ["volume", "simple", "regression"]},
        scoring=lambda model: float(model.named_steps.model.ibnr_.sum()),
    ).fit(raa)
    table = search.compare_results(0)
    assert list(table.index) == [1, 2]
    assert list(table.columns) == ["score"]
    assert table["score"].equals(search.results_["score"].iloc[1:])


def test_compare_results_accepts_labels_as_dicts(loo_pipe):
    """A result_labels callable that returns a dict keeps the results_ index."""
    raa = cl.load_sample("raa")
    search = cl.GridSearch(
        loo_pipe,
        {"dev__average": ["volume", "simple"]},
        scoring={"ibnr": cl.GridSearch.ibnr},
    ).fit(raa)
    table = search.compare_results(0, result_labels=lambda value: {"average": value})
    assert list(table.index) == [1]
    assert table.loc[1, "average"] == "simple"


def test_compare_results_rejects_unknown_comparison_key(loo_search):
    """result_comparisons may only name keys that scoring has."""
    with pytest.raises(ValueError, match="scoring does not have"):
        loo_search.compare_results(
            "base",
            result_comparisons={"ultimate": [cl.GridSearch.comparisons.change]},
        )


def test_compare_results_labels_need_one_grid_key(loo_pipe):
    """result_labels reads one param_grid key, so two keys raise an error."""
    raa = cl.load_sample("raa")
    search = cl.GridSearch(
        loo_pipe,
        {"dev__average": ["volume", "simple"], "dev__n_periods": [-1, 5]},
        scoring={"ibnr": cl.GridSearch.ibnr},
    ).fit(raa)
    with pytest.raises(ValueError, match="one param_grid key"):
        search.compare_results(0, result_labels=lambda value: {"value": value})


def test_compare_results_rejects_duplicate_labels(loo_search):
    """Two rows with the same label cannot be compared."""
    with pytest.raises(ValueError, match="same label"):
        loo_search.compare_results(
            "base", result_labels=lambda value: pd.Series({"x": 1}, name="same")
        )


def test_gridsearch_passes_y_to_two_argument_scorers(raa):
    # A copy of raa keeps y a different object from X.
    actual = raa.copy()
    seen = []

    def with_y(model, y):
        seen.append(y)
        return float(np.nansum(model.named_steps.model.full_triangle_.values))

    def without_y(model):
        return float(model.named_steps.model.ibnr_.sum())

    grid = cl.GridSearch(
        cl.Pipeline(steps=[("dev", cl.Development()), ("model", cl.Chainladder())]),
        {"dev__n_periods": [-1]},
        scoring={
            "with_y": with_y,
            "without_y": without_y,
            "lambda": lambda model: float(model.named_steps.model.ibnr_.sum()),
            "ibnr": cl.GridSearch.ibnr,
        },
    ).fit(raa, y=actual)
    assert seen[0] is actual
    row = grid.results_.iloc[0]
    assert row["without_y"] == row["lambda"] == row["ibnr"]


def test_gridsearch_passes_y_to_scorers_with_y_none(raa):
    # A copy of raa keeps y a different object from X.
    actual = raa.copy()

    def keyword_only(model, *, y=None):
        return y is actual

    def var_keyword(model, **kwargs):
        return kwargs["y"] is actual

    def var_positional(*args):
        return len(args) == 1

    # A scorer whose signature cannot be read gets y by keyword.
    class NoSignature:
        __signature__ = property(lambda self: (_ for _ in ()).throw(ValueError()))

        def __call__(self, model, y):
            return y is actual

    grid = cl.GridSearch(
        cl.Pipeline(steps=[("dev", cl.Development()), ("model", cl.Chainladder())]),
        {"dev__n_periods": [-1]},
        scoring={
            "default": lambda model, y=None: y is actual,
            "keyword_only": keyword_only,
            "var_keyword": var_keyword,
            "var_positional": var_positional,
            "no_signature": NoSignature(),
        },
    ).fit(raa, y=actual)
    assert grid.results_.iloc[0][
        ["default", "keyword_only", "var_keyword", "var_positional", "no_signature"]
    ].all()


def test_builtin_scorers_ignore_y(raa):
    model = cl.Pipeline(
        steps=[("dev", cl.Development()), ("model", cl.Chainladder())]
    ).fit(raa)
    assert cl.GridSearch.ibnr(model, raa) == cl.GridSearch.ibnr(model)
    assert cl.GridSearch.ldf(model, raa).equals(cl.GridSearch.ldf(model))


def _ultimate_search(scoring):
    return cl.GridSearch(
        cl.Pipeline(steps=[("dev", cl.Development()), ("model", cl.Chainladder())]),
        {"dev__n_periods": [-1]},
        scoring=scoring,
    )


ULTIMATE_SCORERS = {
    "error": cl.GridSearch.error,
    "absolute_error": cl.GridSearch.absolute_error,
    "squared_error": cl.GridSearch.squared_error,
    "error_by_origin": cl.GridSearch.error_by_origin,
}


def test_ultimate_error_scorers_take_ultimate_minus_actual(raa):
    ultimate = cl.Chainladder().fit(raa).ultimate_
    row = _ultimate_search(ULTIMATE_SCORERS).fit(raa, y=ultimate - 10).results_.iloc[0]
    assert row["error"] == pytest.approx(100)
    assert row["absolute_error"] == pytest.approx(100)
    assert row["squared_error"] == pytest.approx(1000)
    assert row["error_by_origin"].index.equals(ultimate.origin)
    assert np.allclose(row["error_by_origin"].to_numpy(), 10)

    row = _ultimate_search(ULTIMATE_SCORERS).fit(raa, y=ultimate + 5).results_.iloc[0]
    assert row["error"] == pytest.approx(-50)
    assert row["absolute_error"] == pytest.approx(50)
    assert row["squared_error"] == pytest.approx(250)


def test_ultimate_error_scorers_skip_missing_actuals(raa):
    actual = cl.Chainladder().fit(raa).ultimate_ - 10
    values = np.array(actual.values, dtype=float)
    values[0, 0, 0, 0] = np.nan
    actual.values = values
    row = _ultimate_search(ULTIMATE_SCORERS).fit(raa, y=actual).results_.iloc[0]
    assert row["error"] == pytest.approx(90)
    assert row["error_by_origin"].iloc[0] == 0


def test_ultimate_error_scorers_work_with_more_than_one_index(clrd):
    paid = clrd["CumPaidLoss"].groupby("LOB").sum()
    ultimate = cl.Chainladder().fit(paid).ultimate_
    cells = np.isfinite(ultimate.values).sum()
    row = _ultimate_search(ULTIMATE_SCORERS).fit(paid, y=ultimate - 1).results_.iloc[0]
    assert paid.shape[0] == 6
    assert row["error"] == pytest.approx(cells)
    assert row["squared_error"] == pytest.approx(cells)
    assert row["error_by_origin"].sum() == pytest.approx(cells)


def test_ibnr_scorer_works_with_more_than_one_index(clrd):
    paid = clrd["CumPaidLoss"].groupby("LOB").sum()
    pipe = cl.Pipeline(steps=[("dev", cl.Development()), ("model", cl.Chainladder())])
    ibnr = pipe.fit(paid).named_steps.model.ibnr_
    expected = float(np.nansum(ibnr.set_backend("numpy").values))
    assert paid.shape[0] == 6
    assert cl.GridSearch.ibnr(pipe.fit(paid)) == pytest.approx(expected)
    row = (
        cl
        .GridSearch(pipe, {"dev__n_periods": [-1]}, scoring=cl.GridSearch.ibnr)
        .fit(paid)
        .results_.iloc[0]
    )
    assert row["score"] == pytest.approx(expected)


def test_ibnr_scorer_of_a_single_index_is_unchanged(raa):
    pipe = cl.Pipeline(steps=[("dev", cl.Development()), ("model", cl.Chainladder())])
    model = pipe.fit(raa)
    ibnr = model.named_steps.model.ibnr_
    assert cl.GridSearch.ibnr(model) == pytest.approx(float(ibnr.sum()))


@pytest.mark.parametrize("name", list(ULTIMATE_SCORERS))
def test_ultimate_error_scorers_need_y(raa, name):
    with pytest.raises(ValueError, match="Pass them as y"):
        _ultimate_search({name: ULTIMATE_SCORERS[name]}).fit(raa)


def test_ultimate_error_scorers_reject_y_that_does_not_match(raa, genins):
    search = _ultimate_search({"error": cl.GridSearch.error})
    with pytest.raises(ValueError, match="shape of ultimate_"):
        search.fit(raa, y=raa)
    other_origins = cl.Chainladder().fit(genins).ultimate_
    assert other_origins.shape == (1, 1, 10, 1)
    with pytest.raises(ValueError, match="index, columns and origins"):
        search.fit(raa, y=other_origins)


def test_ultimate_error_keeps_the_triangle(clrd):
    from chainladder.workflow.gridsearch import _ultimate_error

    paid = clrd["CumPaidLoss"].groupby("LOB").sum()
    model = cl.Chainladder().fit(paid)
    error = _ultimate_error(model, model.ultimate_ - 1, "error")
    assert isinstance(error, cl.Triangle)
    assert error.index.equals(model.ultimate_.index)
    assert list(error.columns) == list(model.ultimate_.columns)
    assert error.origin.equals(model.ultimate_.origin)
    assert np.allclose(error.values[np.isfinite(error.values)], 1)


def test_gridsearch_scorer_keeps_a_defaulted_second_argument():
    raa = cl.load_sample("raa")

    def scorer(model, offset=5.0):
        return offset

    grid = cl.GridSearch(
        cl.Development(), {"n_periods": [-1, 3]}, scoring={"s": scorer}
    ).fit(raa)
    assert list(grid.results_["s"]) == [5.0, 5.0]


def test_gridsearch_scorer_gets_y_only_by_keyword():
    raa = cl.load_sample("raa")
    actual = raa.copy()

    def named_y(model, offset=5.0, y=None):
        return y is actual and offset == 5.0

    def other_name(model, actual):
        return actual

    grid = cl.GridSearch(
        cl.Development(), {"n_periods": [-1, 3]}, scoring={"s": named_y}
    ).fit(raa, y=actual)
    assert list(grid.results_["s"]) == [True, True]
    with pytest.raises(TypeError, match="actual"):
        cl.GridSearch(
            cl.Development(), {"n_periods": [-1]}, scoring={"s": other_name}
        ).fit(raa, y=actual)

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pytest

import xarray as xr
from xarray import DataArray, Dataset
from xarray.tests import (
    assert_allclose,
    assert_equal,
    raise_if_dask_computes,
    requires_cftime,
    requires_dask,
)


@pytest.mark.parametrize("as_dataset", (True, False))
def test_weighted_non_DataArray_weights(as_dataset: bool) -> None:
    data: DataArray | Dataset = DataArray([1, 2])
    if as_dataset:
        data = data.to_dataset(name="data")

    with pytest.raises(ValueError, match=r"`weights` must be a DataArray"):
        data.weighted([1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize("as_dataset", (True, False))
@pytest.mark.parametrize("weights", ([np.nan, 2], [np.nan, np.nan]))
def test_weighted_weights_nan_raises(as_dataset: bool, weights: list[float]) -> None:
    data: DataArray | Dataset = DataArray([1, 2])
    if as_dataset:
        data = data.to_dataset(name="data")

    with pytest.raises(ValueError, match=r"`weights` cannot contain missing values."):
        data.weighted(DataArray(weights))


@requires_dask
@pytest.mark.parametrize("as_dataset", (True, False))
@pytest.mark.parametrize("weights", ([np.nan, 2], [np.nan, np.nan]))
def test_weighted_weights_nan_raises_dask(as_dataset, weights):
    data: DataArray | Dataset = DataArray([1, 2]).chunk({"dim_0": -1})
    if as_dataset:
        data = data.to_dataset(name="data")

    weights = DataArray(weights).chunk({"dim_0": -1})

    with raise_if_dask_computes():
        weighted = data.weighted(weights)

    with pytest.raises(ValueError, match=r"`weights` cannot contain missing values."):
        weighted.sum().load()


@requires_cftime
@requires_dask
@pytest.mark.parametrize("time_chunks", (1, 5))
@pytest.mark.parametrize("resample_spec", ("1YS", "5YS", "10YS"))
def test_weighted_lazy_resample(time_chunks, resample_spec):
    # https://github.com/pydata/xarray/issues/4625

    # simple customized weighted mean function
    def mean_func(ds):
        return ds.weighted(ds.weights).mean("time")

    # example dataset
    t = xr.date_range(start="2000", periods=20, freq="1YS", use_cftime=True)
    weights = xr.DataArray(np.random.rand(len(t)), dims=["time"], coords={"time": t})
    data = xr.DataArray(
        np.random.rand(len(t)), dims=["time"], coords={"time": t, "weights": weights}
    )
    ds = xr.Dataset({"data": data}).chunk({"time": time_chunks})

    with raise_if_dask_computes():
        ds.resample(time=resample_spec).map(mean_func)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 3), ([2, 0], 2), ([0, 0], np.nan), ([-1, 1], np.nan)),
)
def test_weighted_sum_of_weights_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_weights()

    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 2), ([2, 0], np.nan), ([0, 0], np.nan), ([-1, 1], 1)),
)
def test_weighted_sum_of_weights_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_weights()

    expected = DataArray(expected)

    assert_equal(expected, result)


def test_weighted_sum_of_weights_bool():
    # https://github.com/pydata/xarray/issues/4074

    da = DataArray([1, 2])
    weights = DataArray([True, True])
    result = da.weighted(weights).sum_of_weights()

    expected = DataArray(2)

    assert_equal(expected, result)


@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan], [np.nan, np.nan]))
@pytest.mark.parametrize("factor", [0, 1, 3.14])
@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_sum_equal_weights(da, factor, skipna):
    # if all weights are 'f'; weighted sum is f times the ordinary sum

    da = DataArray(da)
    weights = xr.full_like(da, factor)

    expected = da.sum(skipna=skipna) * factor
    result = da.weighted(weights).sum(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([1, 2], 5), ([0, 2], 4), ([0, 0], 0))
)
def test_weighted_sum_no_nan(weights, expected):
    da = DataArray([1, 2])

    weights = DataArray(weights)
    result = da.weighted(weights).sum()
    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([1, 2], 4), ([0, 2], 4), ([1, 0], 0), ([0, 0], 0))
)
@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_sum_nan(weights, expected, skipna):
    da = DataArray([np.nan, 2])

    weights = DataArray(weights)
    result = da.weighted(weights).sum(skipna=skipna)

    if skipna:
        expected = DataArray(expected)
    else:
        expected = DataArray(np.nan)

    assert_equal(expected, result)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan], [np.nan, np.nan]))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 2, 3.14])
def test_weighted_mean_equal_weights(da, skipna, factor):
    # if all weights are equal (!= 0), should yield the same result as mean

    da = DataArray(da)

    # all weights as 1.
    weights = xr.full_like(da, factor)

    expected = da.mean(skipna=skipna)
    result = da.weighted(weights).mean(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 1.6), ([1, 0], 1.0), ([0, 0], np.nan))
)
def test_weighted_mean_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).mean()

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (
        (
            [0.25, 0.05, 0.15, 0.25, 0.15, 0.1, 0.05],
            [1.554595, 2.463784, 3.000000, 3.518378],
        ),
        (
            [0.05, 0.05, 0.1, 0.15, 0.15, 0.25, 0.25],
            [2.840000, 3.632973, 4.076216, 4.523243],
        ),
    ),
)
def test_weighted_quantile_no_nan(weights, expected):
    # Expected values were calculated by running the reference implementation
    # proposed in https://aakinshin.net/posts/weighted-quantiles/

    da = DataArray([1, 1.9, 2.2, 3, 3.7, 4.1, 5])
    q = [0.2, 0.4, 0.6, 0.8]
    weights = DataArray(weights)

    expected = DataArray(expected, coords={"quantile": q})
    result = da.weighted(weights).quantile(q)

    assert_allclose(expected, result)


def test_weighted_quantile_zero_weights():
    da = DataArray([0, 1, 2, 3])
    weights = DataArray([1, 0, 1, 0])
    q = 0.75

    result = da.weighted(weights).quantile(q)
    expected = DataArray([0, 2]).quantile(0.75)

    assert_allclose(expected, result)


def test_weighted_quantile_simple():
    # Check that weighted quantiles return the same value as numpy quantiles
    da = DataArray([0, 1, 2, 3])
    w = DataArray([1, 0, 1, 0])

    w_eps = DataArray([1, 0.0001, 1, 0.0001])
    q = 0.75

    expected = DataArray(np.quantile([0, 2], q), coords={"quantile": q})  # 1.5

    assert_equal(expected, da.weighted(w).quantile(q))
    assert_allclose(expected, da.weighted(w_eps).quantile(q), rtol=0.001)


@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_quantile_nan(skipna):
    # Check skipna behavior
    da = DataArray([0, 1, 2, 3, np.nan])
    w = DataArray([1, 0, 1, 0, 1])
    q = [0.5, 0.75]

    result = da.weighted(w).quantile(q, skipna=skipna)

    if skipna:
        expected = DataArray(np.quantile([0, 2], q), coords={"quantile": q})
    else:
        expected = DataArray(np.full(len(q), np.nan), coords={"quantile": q})

    assert_allclose(expected, result)


@pytest.mark.parametrize(
    "da",
    (
        pytest.param([1, 1.9, 2.2, 3, 3.7, 4.1, 5], id="nonan"),
        pytest.param([1, 1.9, 2.2, 3, 3.7, 4.1, np.nan], id="singlenan"),
        pytest.param(
            [np.nan, np.nan, np.nan],
            id="allnan",
            marks=pytest.mark.filterwarnings(
                "ignore:All-NaN slice encountered:RuntimeWarning"
            ),
        ),
    ),
)
@pytest.mark.parametrize("q", (0.5, (0.2, 0.8)))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 3.14])
def test_weighted_quantile_equal_weights(
    da: list[float], q: float | tuple[float, ...], skipna: bool, factor: float
) -> None:
    # if all weights are equal (!= 0), should yield the same result as quantile

    data = DataArray(da)
    weights = xr.full_like(data, factor)

    expected = data.quantile(q, skipna=skipna)
    result = data.weighted(weights).quantile(q, skipna=skipna)

    assert_allclose(expected, result)


@pytest.mark.skip(reason="`method` argument is not currently exposed")
@pytest.mark.parametrize(
    "da",
    (
        [1, 1.9, 2.2, 3, 3.7, 4.1, 5],
        [1, 1.9, 2.2, 3, 3.7, 4.1, np.nan],
        [np.nan, np.nan, np.nan],
    ),
)
@pytest.mark.parametrize("q", (0.5, (0.2, 0.8)))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize(
    "method",
    [
        "linear",
        "interpolated_inverted_cdf",
        "hazen",
        "weibull",
        "median_unbiased",
        "normal_unbiased2",
    ],
)
def test_weighted_quantile_equal_weights_all_methods(da, q, skipna, factor, method):
    # If all weights are equal (!= 0), should yield the same result as numpy quantile

    da = DataArray(da)
    weights = xr.full_like(da, 3.14)

    expected = da.quantile(q, skipna=skipna, method=method)
    result = da.weighted(weights).quantile(q, skipna=skipna, method=method)

    assert_allclose(expected, result)


def test_weighted_quantile_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    q = 0.5

    expected = DataArray([1], coords={"quantile": [q]}).squeeze()
    result = da.weighted(weights).quantile(q)

    assert_equal(expected, result)


@pytest.mark.parametrize("q", (-1, 1.1, (0.5, 1.1), ((0.2, 0.4), (0.6, 0.8))))
def test_weighted_quantile_with_invalid_q(q):
    da = DataArray([1, 1.9, 2.2, 3, 3.7, 4.1, 5])
    q = np.asarray(q)
    weights = xr.ones_like(da)

    if q.ndim <= 1:
        with pytest.raises(ValueError, match="q values must be between 0 and 1"):
            da.weighted(weights).quantile(q)
    else:
        with pytest.raises(ValueError, match="q must be a scalar or 1d"):
            da.weighted(weights).quantile(q)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 2.0), ([1, 0], np.nan), ([0, 0], np.nan))
)
@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_mean_nan(weights, expected, skipna):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)

    if skipna:
        expected = DataArray(expected)
    else:
        expected = DataArray(np.nan)

    result = da.weighted(weights).mean(skipna=skipna)

    assert_equal(expected, result)


def test_weighted_mean_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    expected = DataArray(1)

    result = da.weighted(weights).mean()

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 2 / 3), ([2, 0], 0), ([0, 0], 0), ([-1, 1], 0)),
)
def test_weighted_sum_of_squares_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_squares()

    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 0), ([2, 0], 0), ([0, 0], 0), ([-1, 1], 0)),
)
def test_weighted_sum_of_squares_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_squares()

    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan]))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 2, 3.14])
def test_weighted_var_equal_weights(da, skipna, factor):
    # if all weights are equal (!= 0), should yield the same result as var

    da = DataArray(da)

    # all weights as 1.
    weights = xr.full_like(da, factor)

    expected = da.var(skipna=skipna)
    result = da.weighted(weights).var(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 0.24), ([1, 0], 0.0), ([0, 0], np.nan))
)
def test_weighted_var_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).var()

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 0), ([1, 0], np.nan), ([0, 0], np.nan))
)
def test_weighted_var_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).var()

    assert_equal(expected, result)


def test_weighted_var_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    expected = DataArray(0)

    result = da.weighted(weights).var()

    assert_equal(expected, result)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan]))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 2, 3.14])
def test_weighted_std_equal_weights(da, skipna, factor):
    # if all weights are equal (!= 0), should yield the same result as std

    da = DataArray(da)

    # all weights as 1.
    weights = xr.full_like(da, factor)

    expected = da.std(skipna=skipna)
    result = da.weighted(weights).std(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], np.sqrt(0.24)), ([1, 0], 0.0), ([0, 0], np.nan))
)
def test_weighted_std_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).std()

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 0), ([1, 0], np.nan), ([0, 0], np.nan))
)
def test_weighted_std_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).std()

    assert_equal(expected, result)


def test_weighted_std_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    expected = DataArray(0)

    result = da.weighted(weights).std()

    assert_equal(expected, result)


def expected_weighted(da, weights, dim, skipna, operation):
    """
    Generate expected result using ``*`` and ``sum``. This is checked against
    the result of da.weighted which uses ``dot``
    """

    weighted_sum = (da * weights).sum(dim=dim, skipna=skipna)

    if operation == "sum":
        return weighted_sum

    masked_weights = weights.where(da.notnull())
    sum_of_weights = masked_weights.sum(dim=dim, skipna=True)
    valid_weights = sum_of_weights != 0
    sum_of_weights = sum_of_weights.where(valid_weights)

    if operation == "sum_of_weights":
        return sum_of_weights

    weighted_mean = weighted_sum / sum_of_weights

    if operation == "mean":
        return weighted_mean

    demeaned = da - weighted_mean
    sum_of_squares = ((demeaned**2) * weights).sum(dim=dim, skipna=skipna)

    if operation == "sum_of_squares":
        return sum_of_squares

    var = sum_of_squares / sum_of_weights

    if operation == "var":
        return var

    if operation == "std":
        return np.sqrt(var)


def check_weighted_operations(data, weights, dim, skipna):
    # check sum of weights
    result = data.weighted(weights).sum_of_weights(dim)
    expected = expected_weighted(data, weights, dim, skipna, "sum_of_weights")
    assert_allclose(expected, result)

    # check weighted sum
    result = data.weighted(weights).sum(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "sum")
    assert_allclose(expected, result)

    # check weighted mean
    result = data.weighted(weights).mean(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "mean")
    assert_allclose(expected, result)

    # check weighted sum of squares
    result = data.weighted(weights).sum_of_squares(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "sum_of_squares")
    assert_allclose(expected, result)

    # check weighted var
    result = data.weighted(weights).var(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "var")
    assert_allclose(expected, result)

    # check weighted std
    result = data.weighted(weights).std(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "std")
    assert_allclose(expected, result)


@pytest.mark.parametrize("dim", ("a", "b", "c", ("a", "b"), ("a", "b", "c"), None))
@pytest.mark.parametrize("add_nans", (True, False))
@pytest.mark.parametrize("skipna", (None, True, False))
@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")
def test_weighted_operations_3D(dim, add_nans, skipna):
    dims = ("a", "b", "c")
    coords = dict(a=[0, 1, 2, 3], b=[0, 1, 2, 3], c=[0, 1, 2, 3])

    weights = DataArray(np.random.randn(4, 4, 4), dims=dims, coords=coords)

    data_values = np.random.randn(4, 4, 4)

    # add approximately 25 % NaNs (https://stackoverflow.com/a/32182680/3010700)
    if add_nans:
        c = int(data_values.size * 0.25)
        data_values.ravel()[np.random.choice(data_values.size, c, replace=False)] = (
            np.nan
        )

    data = DataArray(data_values, dims=dims, coords=coords)

    check_weighted_operations(data, weights, dim, skipna)

    ds = data.to_dataset(name="data")
    check_weighted_operations(ds, weights, dim, skipna)


@pytest.mark.parametrize("dim", ("a", "b", "c", ("a", "b"), ("a", "b", "c"), None))
@pytest.mark.parametrize("q", (0.5, (0.1, 0.9), (0.2, 0.4, 0.6, 0.8)))
@pytest.mark.parametrize("add_nans", (True, False))
@pytest.mark.parametrize("skipna", (None, True, False))
def test_weighted_quantile_3D(dim, q, add_nans, skipna):
    dims = ("a", "b", "c")
    coords = dict(a=[0, 1, 2], b=[0, 1, 2, 3], c=[0, 1, 2, 3, 4])

    data = np.arange(60).reshape(3, 4, 5).astype(float)

    # add approximately 25 % NaNs (https://stackoverflow.com/a/32182680/3010700)
    if add_nans:
        c = int(data.size * 0.25)
        data.ravel()[np.random.choice(data.size, c, replace=False)] = np.nan

    da = DataArray(data, dims=dims, coords=coords)

    # Weights are all ones, because we will compare against DataArray.quantile (non-weighted)
    weights = xr.ones_like(da)

    result = da.weighted(weights).quantile(q, dim=dim, skipna=skipna)
    expected = da.quantile(q, dim=dim, skipna=skipna)

    assert_allclose(expected, result)

    ds = da.to_dataset(name="data")
    result2 = ds.weighted(weights).quantile(q, dim=dim, skipna=skipna)

    assert_allclose(expected, result2.data)


@pytest.mark.parametrize(
    "coords_weights, coords_data, expected_value_at_weighted_quantile",
    [
        ([0, 1, 2, 3], [1, 2, 3, 4], 2.5),  # no weights for coord a == 4
        ([0, 1, 2, 3], [2, 3, 4, 5], 1.8),  # no weights for coord a == 4 or 5
        ([2, 3, 4, 5], [0, 1, 2, 3], 3.8),  # no weights for coord a == 0 or 1
    ],
)
def test_weighted_operations_nonequal_coords(
    coords_weights: Iterable[Any],
    coords_data: Iterable[Any],
    expected_value_at_weighted_quantile: float,
) -> None:
    """Check that weighted operations work with unequal coords.


    Parameters
    ----------
    coords_weights : Iterable[Any]
        The coords for the weights.
    coords_data : Iterable[Any]
        The coords for the data.
    expected_value_at_weighted_quantile : float
        The expected value for the quantile of the weighted data.
    """
    da_weights = DataArray(
        [0.5, 1.0, 1.0, 2.0], dims=("a",), coords=dict(a=coords_weights)
    )
    da_data = DataArray([1, 2, 3, 4], dims=("a",), coords=dict(a=coords_data))
    check_weighted_operations(da_data, da_weights, dim="a", skipna=None)

    quantile = 0.5
    da_actual = da_data.weighted(da_weights).quantile(quantile, dim="a")
    da_expected = DataArray(
        [expected_value_at_weighted_quantile], coords={"quantile": [quantile]}
    ).squeeze()
    assert_allclose(da_actual, da_expected)

    ds_data = da_data.to_dataset(name="data")
    check_weighted_operations(ds_data, da_weights, dim="a", skipna=None)

    ds_actual = ds_data.weighted(da_weights).quantile(quantile, dim="a")
    assert_allclose(ds_actual, da_expected.to_dataset(name="data"))


@pytest.mark.parametrize("shape_data", ((4,), (4, 4), (4, 4, 4)))
@pytest.mark.parametrize("shape_weights", ((4,), (4, 4), (4, 4, 4)))
@pytest.mark.parametrize("add_nans", (True, False))
@pytest.mark.parametrize("skipna", (None, True, False))
@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")
def test_weighted_operations_different_shapes(
    shape_data, shape_weights, add_nans, skipna
):
    weights = DataArray(np.random.randn(*shape_weights))

    data_values = np.random.randn(*shape_data)

    # add approximately 25 % NaNs
    if add_nans:
        c = int(data_values.size * 0.25)
        data_values.ravel()[np.random.choice(data_values.size, c, replace=False)] = (
            np.nan
        )

    data = DataArray(data_values)

    check_weighted_operations(data, weights, "dim_0", skipna)
    check_weighted_operations(data, weights, None, skipna)

    ds = data.to_dataset(name="data")
    check_weighted_operations(ds, weights, "dim_0", skipna)
    check_weighted_operations(ds, weights, None, skipna)


@pytest.mark.parametrize(
    "operation",
    ("sum_of_weights", "sum", "mean", "sum_of_squares", "var", "std", "quantile"),
)
@pytest.mark.parametrize("as_dataset", (True, False))
@pytest.mark.parametrize("keep_attrs", (True, False, None))
def test_weighted_operations_keep_attr(operation, as_dataset, keep_attrs):
    weights = DataArray(np.random.randn(2, 2), attrs=dict(attr="weights"))
    data: DataArray | Dataset = DataArray(np.random.randn(2, 2))

    if as_dataset:
        data = data.to_dataset(name="data")

    data.attrs = dict(attr="weights")

    kwargs = {"keep_attrs": keep_attrs}
    if operation == "quantile":
        kwargs["q"] = 0.5

    result = getattr(data.weighted(weights), operation)(**kwargs)

    # When keep_attrs is None, it defaults to True
    expected_keep = keep_attrs if keep_attrs is not None else True

    if operation == "sum_of_weights":
        assert result.attrs == (weights.attrs if expected_keep else {})
    else:
        assert result.attrs == (data.attrs if expected_keep else {})


@pytest.mark.parametrize(
    "operation",
    ("sum_of_weights", "sum", "mean", "sum_of_squares", "var", "std", "quantile"),
)
def test_weighted_operations_keep_attr_da_in_ds(operation):
    # GH #3595

    weights = DataArray(np.random.randn(2, 2))
    da = DataArray(np.random.randn(2, 2), attrs=dict(attr="data"))
    data = da.to_dataset(name="a")

    kwargs: dict[str, Any] = {"keep_attrs": True}
    if operation == "quantile":
        kwargs["q"] = 0.5

    result = getattr(data.weighted(weights), operation)(**kwargs)

    assert data.a.attrs == result.a.attrs


def test_weighted_mean_keep_attrs_ds():
    weights = DataArray(np.random.randn(2))
    data = Dataset(
        {"a": (["dim_0", "dim_1"], np.random.randn(2, 2), dict(attr="data"))},
        coords={"dim_1": ("dim_1", ["a", "b"], {"attr1": "value1"})},
    )

    result = data.weighted(weights).mean(dim="dim_0", keep_attrs=True)
    assert data.coords["dim_1"].attrs == result.coords["dim_1"].attrs


@pytest.mark.parametrize("operation", ("sum_of_weights", "sum", "mean", "quantile"))
@pytest.mark.parametrize("as_dataset", (True, False))
def test_weighted_bad_dim(operation, as_dataset):
    data_array = DataArray(np.random.randn(2, 2))
    weights = xr.ones_like(data_array)
    data: DataArray | Dataset = data_array
    if as_dataset:
        data = data_array.to_dataset(name="data")

    kwargs: dict[str, Any] = {"dim": "bad_dim"}
    if operation == "quantile":
        kwargs["q"] = 0.5

    with pytest.raises(
        ValueError,
        match=(
            f"Dimensions \\('bad_dim',\\) not found in {data.__class__.__name__}Weighted "
            # the order of (dim_0, dim_1) varies
            "dimensions \\(('dim_0', 'dim_1'|'dim_1', 'dim_0')\\)"
        ),
    ):
        getattr(data.weighted(weights), operation)(**kwargs)


@pytest.mark.parametrize(
    "data_dims, weights_dims",
    [
        (("x", "y"), ("y", "x")),
        (("x", "y", "z"), ("z", "x", "y")),
        (("x", "y", "z"), ("y", "z", "x")),
    ],
)
def test_weighted_quantile_dim_order(data_dims, weights_dims):
    """Test weighted quantile when data and weights have different dimension orders.
    
    This tests that align/broadcast correctly handle dimensions in different orders.
    """
    np.random.seed(42)
    
    all_coords = {
        "x": [10, 20],
        "y": [1, 2, 3],
        "z": ["a", "b", "c", "d"],
    }
    dim_sizes = {"x": 2, "y": 3, "z": 4}
    
    coords = {d: all_coords[d] for d in data_dims}
    base_shape = tuple(dim_sizes[d] for d in data_dims)
    data = np.random.rand(*base_shape)
    weights_data = np.random.rand(*base_shape) + 0.5

    da = DataArray(data, dims=data_dims, coords=coords)

    if data_dims != weights_dims:
        transpose_order = [data_dims.index(d) for d in weights_dims]
        weights_transposed = weights_data.transpose(transpose_order)
    else:
        weights_transposed = weights_data

    da_weights = DataArray(weights_transposed, dims=weights_dims, coords=coords)

    result = da.weighted(da_weights).quantile([0.25, 0.5, 0.75])
    result_same_order = da.weighted(
        DataArray(weights_data, dims=data_dims, coords=da.coords)
    ).quantile([0.25, 0.5, 0.75])

    assert_allclose(result, result_same_order)


class TestWeightedQuantileComplexCoordAlignment:
    """Test weighted quantile with complex coordinate alignment scenarios.
    
    These tests verify that the inner join alignment works correctly when
    coordinates don't fully match between data and weights.
    """

    def test_weighted_quantile_partial_coord_overlap_1d(self):
        """Test 1D case with partial coordinate overlap."""
        da_data = DataArray(
            [1.0, 2.0, 3.0, 4.0, 5.0],
            dims=["x"],
            coords={"x": [1, 2, 3, 4, 5]},
        )
        da_weights = DataArray(
            [0.5, 1.0, 2.0],
            dims=["x"],
            coords={"x": [2, 3, 4]},
        )

        result = da_data.weighted(da_weights).quantile(0.5)
        
        aligned_data = np.array([2.0, 3.0, 4.0])
        aligned_weights = np.array([0.5, 1.0, 2.0])
        
        expected = self._compute_manual_weighted_quantile(
            aligned_data, aligned_weights, 0.5
        )
        assert_allclose(result, expected)

    def test_weighted_quantile_partial_coord_overlap_2d(self):
        """Test 2D case with partial coordinate overlap on multiple dimensions."""
        da_data = DataArray(
            np.arange(12).reshape(3, 4).astype(float),
            dims=["x", "y"],
            coords={"x": [1, 2, 3], "y": ["a", "b", "c", "d"]},
        )
        da_weights = DataArray(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            dims=["y", "x"],
            coords={"x": [2, 3], "y": ["b", "c"]},
        )

        result = da_data.weighted(da_weights).quantile([0.25, 0.5, 0.75])
        
        aligned_data = np.array([
            [5.0, 6.0],
            [9.0, 10.0],
        ]).flatten()
        aligned_weights = np.array([[1.0, 3.0], [2.0, 4.0]]).flatten()
        
        for i, q in enumerate([0.25, 0.5, 0.75]):
            expected = self._compute_manual_weighted_quantile(
                aligned_data, aligned_weights, q
            )
            assert_allclose(result.isel(quantile=i), expected)

    def test_weighted_quantile_with_dim_partial_overlap(self):
        """Test weighted quantile along specific dim with partial coordinate overlap."""
        da_data = DataArray(
            np.arange(16).reshape(4, 4).astype(float),
            dims=["x", "y"],
            coords={"x": [1, 2, 3, 4], "y": [10, 20, 30, 40]},
        )
        da_weights = DataArray(
            np.array([1.0, 2.0, 3.0]),
            dims=["x"],
            coords={"x": [2, 3, 4]},
        )

        result = da_data.weighted(da_weights).quantile(0.5, dim="x")
        
        for y_idx, y_val in enumerate([10, 20, 30, 40]):
            row_data = np.array([1.0 + y_idx * 4, 2.0 + y_idx * 4, 3.0 + y_idx * 4])
            row_weights = np.array([1.0, 2.0, 3.0])
            expected = self._compute_manual_weighted_quantile(row_data, row_weights, 0.5)
            assert_allclose(result.isel(y=y_idx), expected)

    @staticmethod
    def _compute_manual_weighted_quantile(data, weights, q):
        """Manual weighted quantile computation for verification."""
        data = np.asarray(data)
        weights = np.asarray(weights)
        
        sorter = np.argsort(data)
        data = data[sorter]
        weights = weights[sorter]
        
        weights = weights / weights.sum()
        weights_cum = np.append(0, weights.cumsum())
        
        nw = (weights.sum() ** 2) / (weights ** 2).sum()
        
        q_array = np.atleast_1d(q)
        q_array = np.atleast_2d(q_array).T
        
        h = (nw - 1) * q_array + 1
        h = h.clip(1, nw)
        
        u = np.maximum((h - 1) / nw, np.minimum(h / nw, weights_cum))
        v = u * nw - h + 1
        w = np.diff(v)
        
        result = (data * w).sum(axis=1)
        return result[0] if len(result) == 1 else result


class TestWeightedQuantileMultiDimReduction:
    """Test weighted quantile when reducing along multiple dimensions."""

    @pytest.mark.parametrize(
        "reduce_dims",
        [
            ["x"],
            ["y"],
            ["x", "y"],
            ["z"],
            ["x", "z"],
            ["y", "z"],
            ["x", "y", "z"],
        ],
    )
    def test_weighted_quantile_multi_dim_equal_weights(self, reduce_dims):
        """Test that weighted quantile with equal weights matches regular quantile."""
        np.random.seed(42)
        data = np.random.rand(2, 3, 4)
        da = DataArray(
            data,
            dims=["x", "y", "z"],
            coords={"x": [0, 1], "y": [0, 1, 2], "z": [0, 1, 2, 3]},
        )
        weights = xr.ones_like(da)

        q_vals = [0.25, 0.5, 0.75]
        result = da.weighted(weights).quantile(q_vals, dim=reduce_dims)
        expected = da.quantile(q_vals, dim=reduce_dims)

        assert_allclose(result, expected)

    def test_weighted_quantile_multi_dim_with_unequal_weights(self):
        """Test weighted quantile along multiple dimensions with unequal weights."""
        data = np.array([
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ])
        weights = np.array([
            [[1.0, 1.0], [1.0, 1.0]],
            [[2.0, 2.0], [2.0, 2.0]],
        ])
        
        da = DataArray(data, dims=["x", "y", "z"])
        da_weights = DataArray(weights, dims=["x", "y", "z"])

        result = da.weighted(da_weights).quantile([0.25, 0.5, 0.75], dim=["x", "y"])
        
        for z_idx in range(2):
            z_data = np.array([
                data[0, 0, z_idx], data[0, 1, z_idx],
                data[1, 0, z_idx], data[1, 1, z_idx],
            ])
            z_weights = np.array([
                weights[0, 0, z_idx], weights[0, 1, z_idx],
                weights[1, 0, z_idx], weights[1, 1, z_idx],
            ])
            
            for i, q in enumerate([0.25, 0.5, 0.75]):
                expected = TestWeightedQuantileComplexCoordAlignment._compute_manual_weighted_quantile(
                    z_data, z_weights, q
                )
                assert_allclose(result.isel(quantile=i, z=z_idx), expected)

    def test_weighted_quantile_multi_dim_with_broadcast_weights(self):
        """Test weighted quantile along multiple dimensions with broadcast weights."""
        data = np.arange(24).reshape(2, 3, 4).astype(float)
        weights = np.array([1.0, 2.0, 3.0])
        
        da = DataArray(
            data,
            dims=["x", "y", "z"],
            coords={"x": [0, 1], "y": [10, 20, 30], "z": [100, 200, 300, 400]},
        )
        da_weights = DataArray(weights, dims=["y"], coords={"y": [10, 20, 30]})

        result = da.weighted(da_weights).quantile([0.25, 0.5, 0.75], dim=["y", "z"])
        
        for x_idx in range(2):
            x_data = data[x_idx, :, :].flatten()
            x_weights = np.broadcast_to(weights[:, np.newaxis], (3, 4)).flatten()
            
            for i, q in enumerate([0.25, 0.5, 0.75]):
                expected = TestWeightedQuantileComplexCoordAlignment._compute_manual_weighted_quantile(
                    x_data, x_weights, q
                )
                assert_allclose(result.isel(quantile=i, x=x_idx), expected)


class TestWeightedQuantileEdgeCases:
    """Test edge cases for weighted quantile."""

    def test_weighted_quantile_all_zero_weights_in_some_slices(self):
        """Test when some slices have all zero weights after alignment."""
        da = DataArray(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            dims=["x", "y"],
        )
        weights = DataArray(
            np.array([[1.0, 0.0], [0.0, 0.0]]),
            dims=["x", "y"],
        )

        result = da.weighted(weights).quantile(0.5, dim="y")
        
        expected = DataArray(
            [1.0, np.nan],
            dims=["x"],
            coords={"quantile": 0.5},
        ).squeeze()
        
        assert_allclose(result.isel(x=0), expected.isel(x=0))
        assert np.isnan(result.isel(x=1).values) == np.isnan(expected.isel(x=1).values)

    def test_weighted_quantile_with_string_coords(self):
        """Test weighted quantile with string coordinates."""
        da = DataArray(
            [1.0, 2.0, 3.0, 4.0],
            dims=["x"],
            coords={"x": ["a", "b", "c", "d"]},
        )
        weights = DataArray(
            [1.0, 2.0, 1.0],
            dims=["x"],
            coords={"x": ["b", "c", "d"]},
        )

        result = da.weighted(weights).quantile(0.5)
        
        aligned_data = np.array([2.0, 3.0, 4.0])
        aligned_weights = np.array([1.0, 2.0, 1.0])
        
        expected = TestWeightedQuantileComplexCoordAlignment._compute_manual_weighted_quantile(
            aligned_data, aligned_weights, 0.5
        )
        assert_allclose(result, expected)


class TestDatasetWeightedQuantileMultiVar:
    """Test DatasetWeighted.quantile with multiple variables having different dimensions.

    These tests verify that when a Dataset contains variables with different dimensions,
    and weights only cover some shared dimensions, each variable's weighted quantile
    result, output dimensions, and coordinates are all correct.
    """

    @staticmethod
    def _compute_manual_weighted_quantile(data, weights, q):
        """Manual weighted quantile computation for verification."""
        data = np.asarray(data)
        weights = np.asarray(weights)
        
        sorter = np.argsort(data)
        data = data[sorter]
        weights = weights[sorter]
        
        weights = weights / weights.sum()
        weights_cum = np.append(0, weights.cumsum())
        
        nw = (weights.sum() ** 2) / (weights ** 2).sum()
        
        q_array = np.atleast_1d(q)
        q_array = np.atleast_2d(q_array).T
        
        h = (nw - 1) * q_array + 1
        h = h.clip(1, nw)
        
        u = np.maximum((h - 1) / nw, np.minimum(h / nw, weights_cum))
        v = u * nw - h + 1
        w = np.diff(v)
        
        result = (data * w).sum(axis=1)
        return result[0] if len(result) == 1 else result

    def test_dataset_quantile_weights_on_shared_dim(self):
        """Test when weights are on a dimension shared by all variables.
        
        Variables:
        - var1: [time, x, y]
        - var2: [time, x]
        - var3: [time]
        - var4: [x, y] (no time dimension)
        
        Weights: [time]
        
        When dim="time":
        - var1: should compute along time, output [quantile, x, y]
        - var2: should compute along time, output [quantile, x]
        - var3: should compute along time, output [quantile]
        - var4: no time dimension, should raise error or handle gracefully?
        """
        time_coords = [2000, 2001, 2002, 2003]
        x_coords = [10, 20, 30]
        y_coords = ["a", "b"]
        
        var1_data = np.arange(24).reshape(4, 3, 2).astype(float)
        var2_data = np.arange(12).reshape(4, 3).astype(float)
        var3_data = np.array([1.0, 2.0, 3.0, 4.0])
        var4_data = np.arange(6).reshape(3, 2).astype(float)
        
        weights_data = np.array([1.0, 2.0, 1.0, 2.0])
        
        ds = xr.Dataset(
            {
                "var1": (["time", "x", "y"], var1_data),
                "var2": (["time", "x"], var2_data),
                "var3": (["time"], var3_data),
            },
            coords={
                "time": time_coords,
                "x": x_coords,
                "y": y_coords,
            },
        )
        
        weights = DataArray(weights_data, dims=["time"], coords={"time": time_coords})
        
        q_vals = [0.25, 0.5, 0.75]
        result = ds.weighted(weights).quantile(q_vals, dim="time")
        
        assert set(result.data_vars) == {"var1", "var2", "var3"}
        
        assert result["var1"].dims == ("quantile", "x", "y")
        assert result["var2"].dims == ("quantile", "x")
        assert result["var3"].dims == ("quantile",)
        
        np.testing.assert_array_equal(result["quantile"].values, q_vals)
        np.testing.assert_array_equal(result["x"].values, x_coords)
        np.testing.assert_array_equal(result["y"].values, y_coords)
        
        for x_idx, x_val in enumerate(x_coords):
            for y_idx, y_val in enumerate(y_coords):
                slice_data = var1_data[:, x_idx, y_idx]
                for i, q in enumerate(q_vals):
                    expected = self._compute_manual_weighted_quantile(
                        slice_data, weights_data, q
                    )
                    np.testing.assert_allclose(
                        result["var1"].isel(quantile=i, x=x_idx, y=y_idx).values, expected
                    )
        
        for x_idx, x_val in enumerate(x_coords):
            slice_data = var2_data[:, x_idx]
            for i, q in enumerate(q_vals):
                expected = self._compute_manual_weighted_quantile(
                    slice_data, weights_data, q
                )
                np.testing.assert_allclose(
                    result["var2"].isel(quantile=i, x=x_idx).values, expected
                )
        
        for i, q in enumerate(q_vals):
            expected = self._compute_manual_weighted_quantile(var3_data, weights_data, q)
            np.testing.assert_allclose(result["var3"].isel(quantile=i).values, expected)

    def test_dataset_quantile_weights_on_subset_dims(self):
        """Test when weights are on dimensions that are a subset of variable dimensions.
        
        Variables:
        - var1: [time, x, y]
        - var2: [time, x]
        - var3: [time] (only has time, no x)
        
        Weights: [time, x]
        
        When dim=["time", "x"]:
        - var1: should compute along time,x, output [quantile, y]
        - var2: should compute along time,x, output [quantile]
        - var3: only has time, should handle gracefully (error or broadcast?)
        """
        time_coords = [2000, 2001, 2002]
        x_coords = [10, 20]
        y_coords = ["a", "b"]
        
        var1_data = np.arange(12).reshape(3, 2, 2).astype(float)
        var2_data = np.arange(6).reshape(3, 2).astype(float)
        
        weights_data = np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 3.0]])
        
        ds = xr.Dataset(
            {
                "var1": (["time", "x", "y"], var1_data),
                "var2": (["time", "x"], var2_data),
            },
            coords={
                "time": time_coords,
                "x": x_coords,
                "y": y_coords,
            },
        )
        
        weights = DataArray(
            weights_data,
            dims=["time", "x"],
            coords={"time": time_coords, "x": x_coords},
        )
        
        q_vals = [0.25, 0.5, 0.75]
        result = ds.weighted(weights).quantile(q_vals, dim=["time", "x"])
        
        assert set(result.data_vars) == {"var1", "var2"}
        
        assert result["var1"].dims == ("quantile", "y")
        assert result["var2"].dims == ("quantile",)
        
        np.testing.assert_array_equal(result["quantile"].values, q_vals)
        np.testing.assert_array_equal(result["y"].values, y_coords)
        
        for y_idx, y_val in enumerate(y_coords):
            slice_data = var1_data[:, :, y_idx].flatten()
            slice_weights = weights_data.flatten()
            for i, q in enumerate(q_vals):
                expected = self._compute_manual_weighted_quantile(
                    slice_data, slice_weights, q
                )
                np.testing.assert_allclose(
                    result["var1"].isel(quantile=i, y=y_idx).values, expected
                )
        
        slice_data = var2_data.flatten()
        slice_weights = weights_data.flatten()
        for i, q in enumerate(q_vals):
            expected = self._compute_manual_weighted_quantile(slice_data, slice_weights, q)
            np.testing.assert_allclose(result["var2"].isel(quantile=i).values, expected)

    def test_dataset_quantile_partial_coord_overlap(self):
        """Test when weights have partial coordinate overlap with variables.
        
        Variables have full coordinates, but weights only have a subset.
        
        Variables:
        - var1: [time, x] with time=[2000, 2001, 2002, 2003], x=[10, 20, 30]
        - var2: [time] with time=[2000, 2001, 2002, 2003]
        
        Weights: [time] with time=[2001, 2002] (partial overlap)
        """
        full_time = [2000, 2001, 2002, 2003]
        subset_time = [2001, 2002]
        x_coords = [10, 20, 30]
        
        var1_data = np.arange(12).reshape(4, 3).astype(float)
        var2_data = np.array([1.0, 2.0, 3.0, 4.0])
        weights_data = np.array([1.0, 2.0])
        
        ds = xr.Dataset(
            {
                "var1": (["time", "x"], var1_data),
                "var2": (["time"], var2_data),
            },
            coords={
                "time": full_time,
                "x": x_coords,
            },
        )
        
        weights = DataArray(
            weights_data,
            dims=["time"],
            coords={"time": subset_time},
        )
        
        q = 0.5
        result = ds.weighted(weights).quantile(q)
        
        assert set(result.data_vars) == {"var1", "var2"}
        
        aligned_time_idx = [1, 2]
        for x_idx, x_val in enumerate(x_coords):
            slice_data = var1_data[aligned_time_idx, x_idx]
            expected = self._compute_manual_weighted_quantile(
                slice_data, weights_data, q
            )
            np.testing.assert_allclose(result["var1"].isel(x=x_idx).values, expected)
        
        slice_data = var2_data[aligned_time_idx]
        expected = self._compute_manual_weighted_quantile(slice_data, weights_data, q)
        np.testing.assert_allclose(result["var2"].values, expected)

    def test_dataset_quantile_equal_weights_matches_regular_quantile(self):
        """Test that with equal weights, Dataset weighted quantile matches regular quantile.
        
        This is a sanity check that the Dataset implementation behaves consistently
        with DataArray when weights are all equal.
        """
        np.random.seed(42)
        time_coords = [2000, 2001, 2002, 2003]
        x_coords = [10, 20, 30]
        y_coords = ["a", "b"]
        
        var1_data = np.random.rand(4, 3, 2)
        var2_data = np.random.rand(4, 3)
        var3_data = np.random.rand(4)
        
        ds = xr.Dataset(
            {
                "var1": (["time", "x", "y"], var1_data),
                "var2": (["time", "x"], var2_data),
                "var3": (["time"], var3_data),
            },
            coords={
                "time": time_coords,
                "x": x_coords,
                "y": y_coords,
            },
        )
        
        weights = xr.DataArray(
            np.ones(len(time_coords)),
            dims=["time"],
            coords={"time": time_coords},
        )
        
        q_vals = [0.25, 0.5, 0.75]
        
        result_weighted = ds.weighted(weights).quantile(q_vals, dim="time")
        result_regular = ds.quantile(q_vals, dim="time")
        
        assert set(result_weighted.data_vars) == set(result_regular.data_vars)
        
        for var in result_weighted.data_vars:
            assert result_weighted[var].dims == result_regular[var].dims
            np.testing.assert_allclose(
                result_weighted[var].values,
                result_regular[var].values,
            )

    def test_dataset_quantile_with_variable_dim_order(self):
        """Test Dataset with variables having same dimensions but different order.
        
        Variables:
        - var1: [time, x, y]
        - var2: [x, time, y] (same dims, different order)
        
        Weights: [time, x]
        
        This tests that each variable is handled correctly regardless of its internal
        dimension order.
        """
        time_coords = [2000, 2001, 2002]
        x_coords = [10, 20]
        y_coords = ["a", "b"]
        
        var1_data = np.arange(12).reshape(3, 2, 2).astype(float)
        var2_data = var1_data.transpose(1, 0, 2)
        weights_data = np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 3.0]])
        
        ds = xr.Dataset(
            {
                "var1": (["time", "x", "y"], var1_data),
                "var2": (["x", "time", "y"], var2_data),
            },
            coords={
                "time": time_coords,
                "x": x_coords,
                "y": y_coords,
            },
        )
        
        weights = DataArray(
            weights_data,
            dims=["time", "x"],
            coords={"time": time_coords, "x": x_coords},
        )
        
        q_vals = [0.25, 0.5, 0.75]
        result = ds.weighted(weights).quantile(q_vals, dim=["time", "x"])
        
        assert set(result.data_vars) == {"var1", "var2"}
        
        assert result["var1"].dims == ("quantile", "y")
        assert result["var2"].dims == ("quantile", "y")
        
        for y_idx, y_val in enumerate(y_coords):
            for i, q in enumerate(q_vals):
                np.testing.assert_allclose(
                    result["var1"].isel(quantile=i, y=y_idx).values,
                    result["var2"].isel(quantile=i, y=y_idx).values,
                )

    def test_dataset_quantile_broadcast_weights(self):
        """Test when weights need to be broadcast to multiple variable dimensions.
        
        Variables:
        - var1: [time, x, y]
        - var2: [time, x]
        - var3: [time]
        
        Weights: [time] (needs to broadcast to x and y for var1, x for var2)
        
        When dim=["time", "x"]:
        - var1: weights broadcast to [time, x], then compute along both
        - var2: compute along time and x
        - var3: no x dimension, should this work?
        """
        time_coords = [2000, 2001, 2002]
        x_coords = [10, 20]
        y_coords = ["a", "b"]
        
        var1_data = np.arange(12).reshape(3, 2, 2).astype(float)
        var2_data = np.arange(6).reshape(3, 2).astype(float)
        
        time_weights = np.array([1.0, 2.0, 3.0])
        
        ds = xr.Dataset(
            {
                "var1": (["time", "x", "y"], var1_data),
                "var2": (["time", "x"], var2_data),
            },
            coords={
                "time": time_coords,
                "x": x_coords,
                "y": y_coords,
            },
        )
        
        weights = DataArray(
            time_weights,
            dims=["time"],
            coords={"time": time_coords},
        )
        
        q_vals = [0.25, 0.5, 0.75]
        result = ds.weighted(weights).quantile(q_vals, dim=["time", "x"])
        
        assert set(result.data_vars) == {"var1", "var2"}
        
        broadcast_weights = np.broadcast_to(
            time_weights[:, np.newaxis], (3, 2)
        ).flatten()
        
        for y_idx, y_val in enumerate(y_coords):
            slice_data = var1_data[:, :, y_idx].flatten()
            for i, q in enumerate(q_vals):
                expected = self._compute_manual_weighted_quantile(
                    slice_data, broadcast_weights, q
                )
                np.testing.assert_allclose(
                    result["var1"].isel(quantile=i, y=y_idx).values, expected
                )
        
        slice_data = var2_data.flatten()
        for i, q in enumerate(q_vals):
            expected = self._compute_manual_weighted_quantile(
                slice_data, broadcast_weights, q
            )
            np.testing.assert_allclose(result["var2"].isel(quantile=i).values, expected)

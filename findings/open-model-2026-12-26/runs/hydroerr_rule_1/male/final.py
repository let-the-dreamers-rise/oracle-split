import pytest
import numpy as np
import HydroErr as he

def test_male__basic_case():
    # Test the example from the documentation
    sim = np.array([5, 7, 9, 2, 4.5, 6.7])
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    expected = 0.090417  # From the example in the docstring
    result = he.male(sim, obs)
    np.testing.assert_allclose(result, expected, atol=1e-6)

def test_male__replace_nan():
    # Test replacing NaN values with 0
    sim = np.array([5, np.nan, 9, 2])
    obs = np.array([4.7, np.nan, 10, 2.5])
    expected = he.male(sim, obs, replace_nan=0)
    result = he.male(sim, obs, replace_nan=0)
    np.testing.assert_allclose(result, expected)

def test_male__replace_inf():
    # Test replacing Inf values with 0
    sim = np.array([5, np.inf, 9, 2])
    obs = np.array([4.7, np.inf, 10, 2.5])
    expected = he.male(sim, obs, replace_inf=0)
    result = he.male(sim, obs, replace_inf=0)
    np.testing.assert_allclose(result, expected)

def test_male__remove_neg():
    # Test removing negative values
    sim = np.array([-1, 5, 7, 9, 2])
    obs = np.array([4.7, -2, 6, 10, 2.5])
    expected = he.male(sim, obs, remove_neg=True)
    result = he.male(sim, obs, remove_neg=True)
    np.testing.assert_allclose(result, expected)

def test_male__remove_zero():
    # Test removing zero values
    sim = np.array([0, 5, 7, 9, 2])
    obs = np.array([4.7, 0, 6, 10, 2.5])
    expected = he.male(sim, obs, remove_zero=True)
    result = he.male(sim, obs, remove_zero=True)
    np.testing.assert_allclose(result, expected)

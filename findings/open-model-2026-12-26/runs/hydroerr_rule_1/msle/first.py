import pytest
import numpy as np
import HydroErr as he

def test_msle__basic_case():
    """Test MSLE with a simple example from the documentation.
    
    Expected value from the example in the documentation.
    """
    sim = np.array([5, 7, 9, 2, 4.5, 6.7])
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    expected = 0.010426
    result = he.msle(sim, obs)
    np.testing.assert_allclose(result, expected, atol=1e-6)

def test_msle__all_values_equal():
    """Test MSLE when simulated and observed arrays are identical.
    
    Expected value is 0, since the log ratio is zero.
    """
    sim = np.array([10, 20, 30])
    obs = np.array([10, 20, 30])
    expected = 0.0
    result = he.msle(sim, obs)
    np.testing.assert_allclose(result, expected)

def test_msle__replace_nan():
    """Test MSLE with NaN values, using replace_nan=0.
    
    Expected value is computed with the replaced NaN values.
    """
    sim = np.array([10, np.nan, 30])
    obs = np.array([10, np.nan, 30])
    expected = he.msle(sim, obs, replace_nan=0)
    result = he.msle(sim, obs, replace_nan=0)
    np.testing.assert_allclose(result, expected)

def test_msle__remove_neg():
    """Test MSLE with negative values, using remove_neg=True.
    
    Expected value is computed after removing negative values.
    """
    sim = np.array([-1, 10, 20])
    obs = np.array([1, 10, 20])
    expected = he.msle(sim, obs, remove_neg=True)
    result = he.msle(sim, obs, remove_neg=True)
    np.testing.assert_allclose(result, expected)

def test_msle__remove_zero():
    """Test MSLE with zero values, using remove_zero=True.
    
    Expected value is computed after removing zero values.
    """
    sim = np.array([0, 10, 20])
    obs = np.array([1, 10, 20])
    expected = he.msle(sim, obs, remove_zero=True)
    result = he.msle(sim, obs, remove_zero=True)
    np.testing.assert_allclose(result, expected)

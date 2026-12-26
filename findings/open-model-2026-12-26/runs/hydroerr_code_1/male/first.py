import pytest
import numpy as np
import HydroErr as he

def test_male__basic_case():
    sim = np.array([5, 7, 9, 2, 4.5, 6.7])
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    result = he.male(sim, obs)
    assert np.round(result, 6) == 0.090417

def test_male__with_nan_replacement():
    sim = np.array([5, np.nan, 9, 2, 4.5, 6.7])
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    result = he.male(sim, obs, replace_nan=0)
    assert np.round(result, 6) == 0.090417

def test_male__with_inf_replacement():
    sim = np.array([5, np.inf, 9, 2, 4.5, 6.7])
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    result = he.male(sim, obs, replace_inf=0)
    assert np.round(result, 6) == 0.090417

def test_male__with_negative_values_removed():
    sim = np.array([5, -1, 9, 2, 4.5, 6.7])
    obs = np.array([4.7, -2, 10, 2.5, 4, 6.8])
    result = he.male(sim, obs, remove_neg=True)
    assert np.round(result, 6) == 0.090417

def test_male__with_zero_values_removed():
    sim = np.array([5, 0, 9, 2, 4.5, 6.7])
    obs = np.array([4.7, 0, 10, 2.5, 4, 6.8])
    result = he.male(sim, obs, remove_zero=True)
    assert np.round(result, 6) == 0.090417

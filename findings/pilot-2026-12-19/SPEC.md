# Spec pack: `HydroErr.HydroErr:mle`

## Signature
```python
def mle(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the mean log error of the simulated and observed data.

.. math::

   MLE = \frac{1}{n} \sum_{i=0}^{n} ln(\frac{S_i}{O_i})

**Range:** -inf < MLE < inf, data units, closer to zero is better.

**Notes** Same as the mean erro (ME) only use log ratios as the error term. Limits the impact of
outliers, more evenly weights high and low data values.

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean log error value.

Examples
--------
Note that the value is very small because it is in log space.



References
----------
- Törnqvist, Leo, Pentti Vartia, and Yrjö O. Vartia. “How Should Relative Changes Be Measured?”
  The American Statistician 39, no. 1 (1985): 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
>>> he.mle(sim, obs)
0.002961767058151136
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:male`

## Signature
```python
def male(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the mean absolute log error of the simulated and observed data.

.. math::

   MALE = \frac{1}{n} \sum_{i=0}^{n} | ln(\frac{S_i}{O_i}) |

**Range:** 0 ≤ MALE < inf, data units squared, smaller is better.

**Notes** Same as MAE only use log ratios as the error term. Limits the impact of outliers,
more evenly weights high and low flows.

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean absolute log error value.

Examples
--------
Note that the value is very small because it is in log space.



References
----------
- Törnqvist, Leo, Pentti Vartia, and Yrjö O. Vartia. “How Should Relative Changes Be Measured?”
  The American Statistician 39, no. 1 (1985): 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
>>> np.round(he.male(sim, obs), 6)
0.090417
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:msle`

## Signature
```python
def msle(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the mean squared log error of the simulated and observed data.

.. math::

   MSLE = \frac{1}{n} \sum_{i=0}^{n} (ln(\frac{S_i}{O_i}))^2

**Range:** 0 ≤ MSLE < inf, data units squared, smaller is better.

**Notes** Same as the mean squared error (MSE) only use log ratios as the error term. Limits
the impact of outliers, more evenly weights high and low values.

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean squared log error value.

Examples
--------
Note that the value is very small because it is in log space.



References
----------
- Törnqvist, Leo, Pentti Vartia, and Yrjö O. Vartia. “How Should Relative Changes Be Measured?”
  The American Statistician 39, no. 1 (1985): 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
>>> np.round(he.msle(sim, obs), 6)
0.010426
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:acc`

## Signature
```python
def acc(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the the anomaly correlation coefficient (ACC).

.. math::

   ACC=\frac{1}{n}\frac{\sum_{i=1}^{n}(S_i-\overline{S})(O_i-\overline{O})}{\sigma_o\sigma_s}

**Range:** -1 ≤ ACC ≤ 1. -1 indicates perfect negative correlation of the variation
pattern of the anomalies, 0 indicates complete randomness of the variation patterns of the
anomalies, 1 indicates perfect correlation of the variation pattern of the anomalies.

**Notes:** Common measure in the verification of spatial fields. Measures the correlation
between the variation pattern of the simulated data compared to the observed data.

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The anomaly correlation coefficient.

Examples
--------


References
----------
- Langland, Rolf H., and Ryan N. Maue. “Recent Northern Hemisphere Mid-Latitude Medium-Range
  Deterministic Forecast Skill.” Tellus A: Dynamic Meteorology and Oceanography 64,
  no. 1 (2012): 17531.
- Miyakoda, K., G. D. Hembree, R. F. Strickler, and I. Shulman. “Cumulative Results of Extended
  Forecast Experiments I. Model Performance for Winter Cases.” Monthly Weather Review 100, no.
  12(1972): 836-55.
- Murphy, Allan H., and Edward S. Epstein. “Skill Scores and Correlation Coefficients in Model
  Verification.” Monthly Weather Review 117, no. 3 (1989): 572-82.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.acc(sim, obs)
0.8008994694029383
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:mapd`

## Signature
```python
def mapd(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the the mean absolute percentage deviation (MAPD).

.. math::

   MAPD=100\%\frac{\sum_{i=1}^{n}|S_i-O_i|}{\sum_{i=1}^{n}|O_i|}

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean absolute percentage deviation.

Examples
--------
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.mapd(sim, obs)
0.10526315789473682
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h7_mhe`

## Signature
```python
def h7_mhe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H7 mean error.

.. math::

   H_7 = \frac {S_i - O_i}{min(O_i,S_i)}

.. math::

   \text{Mean H Error} =\frac {1}{n}\sum_{i=1}^{n} H

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean H7 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h7_mhe(sim, obs)
0.0026331898007430263
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h7_mahe`

## Signature
```python
def h7_mahe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H7 mean absolute error.

.. math::

   H_7 = \frac {S_i - O_i}{min(O_i,S_i)}

.. math::

   \text{Absolute H Error} =\frac {1}{n}\sum_{i=1}^{n} |H|

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean absolute H7 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h7_mahe(sim, obs)
0.14549033265788583
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h7_rmshe`

## Signature
```python
def h7_rmshe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H7 root mean square error.

.. math::

   H_7 = \frac {S_i - O_i}{min(O_i,S_i)}

.. math::

   \text{Root Mean Squared H Error} = \sqrt{\frac {1}{n}\sum_{i=1}^{n} H^2}

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The root mean square H7 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h7_rmshe(sim, obs)
0.16081964067090945
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h8_mhe`

## Signature
```python
def h8_mhe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H8 mean error.

.. math::

   H_8 = \frac {S_i - O_i}{max(O_i,S_i)}

.. math::

   \text{Mean H Error} =\frac {1}{n}\sum_{i=1}^{n} H

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean H8 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h8_mhe(sim, obs)
0.0018056158633666466
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h8_mahe`

## Signature
```python
def h8_mahe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H8 mean absolute error.

.. math::

   H_8 = \frac {S_i - O_i}{max(O_i,S_i)}

.. math::

   \text{Absolute H Error} =\frac {1}{n}\sum_{i=1}^{n} |H|

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean absolute H8 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h8_mahe(sim, obs)
0.099764799536836
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h8_rmshe`

## Signature
```python
def h8_rmshe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H8 root mean square error.

.. math::

   H_8 = \frac {S_i - O_i}{max(O_i,S_i)}

.. math::

   \text{Root Mean Squared H Error} = \sqrt{\frac {1}{n}\sum_{i=1}^{n} H^2}

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The root mean square H8 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h8_rmshe(sim, obs)
0.11027632503148076
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h10_mhe`

## Signature
```python
def h10_mhe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H10 mean error.

.. math::

   H_{10} = \ln{ \frac {S_i}{O_i}}

.. math::

   \text{Mean H Error} =\frac {1}{n}\sum_{i=1}^{n} H

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean H10 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h10_mhe(sim, obs)
-0.0012578676058971154
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h10_mahe`

## Signature
```python
def h10_mahe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H10 mean absolute error.

.. math::

   H_{10} = \ln{ \frac {S_i}{O_i}}

.. math::

   \text{Absolute H Error} =\frac {1}{n}\sum_{i=1}^{n} |H|

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean absolute H10 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> np.round(he.h10_mahe(sim, obs), 6)
0.094636
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h10_rmshe`

## Signature
```python
def h10_rmshe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H10 root mean square error.

.. math::

   H_{10} = \ln{ \frac {S_i}{O_i}}

.. math::

   \text{Root Mean Squared H Error} = \sqrt{\frac {1}{n}\sum_{i=1}^{n} H^2}

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The root mean square H10 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> np.round(he.h10_rmshe(sim, obs), 6)
0.103161
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:mean_var`

## Signature
```python
def mean_var(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the mean variance.

.. math::

   MV = \text{var}\left(\ln(O_1), \ln(O_2),..., \ln(O_n)\right) - \text{var}\left(\ln(S_1),\ln(S_2),..., \ln(S_n)\right)

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean variance.

Examples
--------
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> np.round(he.mean_var(sim, obs), 6)
0.010641
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:rmse`

## Signature
```python
def rmse(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the root mean square error between the simulated and observed data.

.. math::

   RMSE = (\frac{1}{n} \sum_{i=0}^{n}(S_i-O_i)^2)^\frac{1}{2}

**Range** 0 ≤ RMSE < inf, smaller is better.

**Notes:** The standard deviation of the residuals. A lower spread indicates that the points
are better concentrated around the line of best fit (linear). Random errors do not cancel.
This metric will highlights larger errors.

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The root mean square error value.

Examples
--------


References
----------
- Willmott, C.J., Matsuura, K., 2005. Advantages of the mean absolute error (MAE) over the
  root mean square error (RMSE) in assessing average model performance.
  Climate Research 30(1) 79-82.
- Hyndman, R.J., Koehler, A.B., 2006. Another look at measures of forecast accuracy.
  International Journal of Forecasting 22(4) 679-688.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.rmse(sim, obs)
0.668331255192114
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:nse`

## Signature
```python
def nse(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the Nash-Sutcliffe Efficiency.

.. math::

   NSE=1-\frac{\sum_{i=1}^{n}(S_i-O_i)^2}{\sum_{i=1}^{n}(O_i-\overline{O})^2}

**Range:** -inf < NSE < 1, does not indicate bias, larger is better.

**Notes:** The Nash-Sutcliffe efficiency metric compares prediction values to naive predictions
(i.e. average value). One major flaw of this metric is that it punishes a higher variance in
the observed values (denominator). This metric is analogous to the mean absolute error skill
score (MAESS) using the mean flow as a benchmark.

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The Nash-Sutcliffe Efficiency value.

Examples
--------


References
----------
- Krause, P., Boyle, D., Bäse, F., 2005. Comparison of different efficiency criteria for
  hydrological model assessment. Advances in geosciences 5 89-97.
- McCuen, R.H., Knight, Z., Cutter, A.G., 2006. Evaluation of the Nash-Sutcliffe Efficiency
  Index. Journal of Hydraulic Engineering.
- Nash, J.E., Sutcliffe, J.V., 1970. River flow forecasting through conceptual models part
  I — A discussion of principles. Journal of Hydrology 282-290.
- Willmott, C.J., Robeson, S.M., Matsuura, K., 2012. A refined index of model performance.
  International Journal of Climatology 32(13) 2088-2094.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.nse(sim, obs)
0.922093023255814
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:mape`

## Signature
```python
def mape(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the the mean absolute percentage error (MAPE).

.. math::

   MAPE=\frac{100\%}{n}\sum_{i=1}^{n}|\frac{S_i-O_i}{O_i}|

**Range:** 0% ≤ MAPE ≤ inf. 0% indicates perfect correlation, a larger error indicates a
larger percent error in the data.

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean absolute percentage error.

Examples
--------
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.mape(sim, obs)
11.639226612630866
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:pearson_r`

## Signature
```python
def pearson_r(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the pearson correlation coefficient.

.. math::

   R_{Pearson}=\frac{\sum_{i=1}^{n}(O_i-\overline{O})(S_i-\overline{S})}{\sqrt{\sum_{i=1}^{n}(O_i-\overline{O})^2}\sqrt{\sum_{i=1}^{n}(S_i-\overline{S})^2}}

**Range:** -1 ≤ R (Pearson) ≤ 1. 1 indicates perfect postive correlation, 0 indicates
complete randomness, -1 indicate perfect negative correlation.

**Notes:** The pearson r coefficient measures linear correlation. It is sensitive to outliers.

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The Pearson correlation coefficient.

Examples
--------


References
----------
- Pearson, K. (1895). Note on regression and inheritance in the case of two parents.
  Proceedings of the Royal Society of London, 58, 240-242.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.pearson_r(sim, obs)
0.9610793632835262
```

## Module docstring
```
HydroErr metrics.
```


---
# Spec pack: `HydroErr.HydroErr:h1_mhe`

## Signature
```python
def h1_mhe(simulated_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], observed_array: NDArray[numpy.floating | numpy.integer] | collections.abc.Sequence[int | float], replace_nan: float | None = None, replace_inf: float | None = None, remove_neg: bool = False, remove_zero: bool = False) -> numpy.floating[typing.Any]
```

## Docstring (examples removed)
```
Compute the H1 mean error.

.. math::

   H_1 = \frac {S_i-O_i}{O_i}

.. math::

   \text{Mean H Error} =\frac {1}{n}\sum_{i=1}^{n} H

**Range:**

**Notes:**

Parameters
----------
simulated_array:
    An array of simulated data from the time series.

observed_array:
    An array of observed data from the time series.

replace_nan:
    If given, indicates which value to replace NaN values with in the two arrays. If None, when
    a NaN value is found at the i-th position in the observed OR simulated array, the i-th value
    of the observed and simulated array are removed before the computation.

replace_inf:
    If given, indicates which value to replace Inf values with in the two arrays. If None, when
    an inf value is found at the i-th position in the observed OR simulated array, the i-th
    value of the observed and simulated array are removed before the computation.

remove_neg:
    If True, when a negative value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

remove_zero:
    If true, when a zero value is found at the i-th position in the observed OR simulated
    array, the i-th value of the observed AND simulated array are removed before the
    computation.

Returns
-------
The mean H1 error.

Examples
--------


References
----------
- Tornquist, L., Vartia, P., Vartia, Y.O., 1985. How Should Relative Changes be Measured?
  The American Statistician 43-46.
```

## UNTRUSTED examples
Outputs below were most likely produced by running the code. Do not use them as expected values.
```
>>> import HydroErr as he
>>> import numpy as np
>>> sim = np.array([5, 7, 9, 2, 4.5, 6.7])
>>> obs = np.array([4.7, 6, 10, 2.5, 4, 7])
>>> he.h1_mhe(sim, obs)
0.002106551840594386
```

## Module docstring
```
HydroErr metrics.
```


---

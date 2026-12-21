# Spec pack: `spotpy.objectivefunctions:agreementindex`

## Signature
```python
def agreementindex(evaluation, simulation)
```

## Docstring (examples removed)
```
Agreement Index (d) developed by Willmott (1981)

    .. math::

     d = 1 - \frac{\sum_{i=1}^{N}(e_{i} - s_{i})^2}{\sum_{i=1}^{N}(\left | s_{i} - \bar{e} \right | + \left | e_{i} - \bar{e} \right |)^2}


:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Agreement Index
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:bias`

## Signature
```python
def bias(evaluation, simulation)
```

## Docstring (examples removed)
```
Bias as shown in Gupta in Sorooshian (1998), Toward improved calibration of hydrologic models:
Multiple  and noncommensurable measures of information, Water Resources Research

    .. math::

     Bias=\frac{1}{N}\sum_{i=1}^{N}(e_{i}-s_{i})

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Bias
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:correlationcoefficient`

## Signature
```python
def correlationcoefficient(evaluation, simulation)
```

## Docstring (examples removed)
```
Correlation Coefficient

    .. math::

     r = \frac{\sum ^n _{i=1}(e_i - \bar{e})(s_i - \bar{s})}{\sqrt{\sum ^n _{i=1}(e_i - \bar{e})^2} \sqrt{\sum ^n _{i=1}(s_i - \bar{s})^2}}

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Corelation Coefficient
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:covariance`

## Signature
```python
def covariance(evaluation, simulation)
```

## Docstring (examples removed)
```
Covariance

    .. math::
     Covariance = \frac{1}{N} \sum_{i=1}^{N}((e_{i} - \bar{e}) * (s_{i} - \bar{s}))

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Covariance
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:decomposed_mse`

## Signature
```python
def decomposed_mse(evaluation, simulation)
```

## Docstring (examples removed)
```
Decomposed MSE developed by Kobayashi and Salam (2000)

    .. math ::
     dMSE = (\frac{1}{N}\sum_{i=1}^{N}(e_{i}-s_{i}))^2 + SDSD + LCS

     SDSD = (\sigma(e) - \sigma(s))^2

     LCS = 2 \sigma(e) \sigma(s) * (1 - \frac{\sum ^n _{i=1}(e_i - \bar{e})(s_i - \bar{s})}{\sqrt{\sum ^n _{i=1}(e_i - \bar{e})^2} \sqrt{\sum ^n _{i=1}(s_i - \bar{s})^2}})

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Decomposed MSE
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:kge`

## Signature
```python
def kge(evaluation, simulation, return_all=False)
```

## Docstring (examples removed)
```
Kling-Gupta Efficiency

Corresponding paper:
Gupta, Kling, Yilmaz, Martinez, 2009, Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling

output:
    kge: Kling-Gupta Efficiency
optional_output:
    cc: correlation
    alpha: ratio of the standard deviation
    beta: ratio of the mean
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:kge_non_parametric`

## Signature
```python
def kge_non_parametric(evaluation, simulation, return_all=False)
```

## Docstring (examples removed)
```
Non parametric Kling-Gupta Efficiency

Corresponding paper:
Pool, Vis, and Seibert, 2018 Evaluating model performance: towards a non-parametric variant of the Kling-Gupta efficiency, Hydrological Sciences Journal.

output:
    kge: Kling-Gupta Efficiency

author: Nadine Maier and Tobias Houska
optional_output:
    cc: correlation
    alpha: ratio of the standard deviation
    beta: ratio of the mean
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:log_p`

## Signature
```python
def log_p(evaluation, simulation)
```

## Docstring (examples removed)
```
Logarithmic probability distribution

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Logarithmic probability distribution
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:lognashsutcliffe`

## Signature
```python
def lognashsutcliffe(evaluation, simulation, epsilon=0)
```

## Docstring (examples removed)
```
log Nash-Sutcliffe model efficiency

    .. math::

     NSE = 1-\frac{\sum_{i=1}^{N}(log(e_{i})-log(s_{i}))^2}{\sum_{i=1}^{N}(log(e_{i})-log(\bar{e})^2}-1)*-1

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:epsilon: Value which is added to simulation and evaluation data to errors when simulation or evaluation data has zero values
:type: float or list

:return: log Nash-Sutcliffe model efficiency
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:mae`

## Signature
```python
def mae(evaluation, simulation)
```

## Docstring (examples removed)
```
Mean Absolute Error

    .. math::

     MAE=\frac{1}{N}\sum_{i=1}^{N}(\left |  e_{i}-s_{i} \right |)

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Mean Absolute Error
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:mse`

## Signature
```python
def mse(evaluation, simulation)
```

## Docstring (examples removed)
```
Mean Squared Error

    .. math::

     MSE=\frac{1}{N}\sum_{i=1}^{N}(e_{i}-s_{i})^2

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Mean Squared Error
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:nashsutcliffe`

## Signature
```python
def nashsutcliffe(evaluation, simulation)
```

## Docstring (examples removed)
```
Nash-Sutcliffe model efficinecy

    .. math::

     NSE = 1-\frac{\sum_{i=1}^{N}(e_{i}-s_{i})^2}{\sum_{i=1}^{N}(e_{i}-\bar{e})^2}

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Nash-Sutcliff model efficiency
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:pbias`

## Signature
```python
def pbias(evaluation, simulation)
```

## Docstring (examples removed)
```
Procentual Bias

    .. math::

     PBias= 100 * \frac{\sum_{i=1}^{N}(e_{i}-s_{i})}{\sum_{i=1}^{N}(e_{i})}

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: PBias
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:rmse`

## Signature
```python
def rmse(evaluation, simulation)
```

## Docstring (examples removed)
```
Root Mean Squared Error

    .. math::

     RMSE=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(e_{i}-s_{i})^2}

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Root Mean Squared Error
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:rrmse`

## Signature
```python
def rrmse(evaluation, simulation)
```

## Docstring (examples removed)
```
Relative Root Mean Squared Error

    .. math::

     RRMSE=\frac{\sqrt{\frac{1}{N}\sum_{i=1}^{N}(e_{i}-s_{i})^2}}{\bar{e}}

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Relative Root Mean Squared Error
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:rsquared`

## Signature
```python
def rsquared(evaluation, simulation)
```

## Docstring (examples removed)
```
Coefficient of Determination

    .. math::

     r^2=(\frac{\sum ^n _{i=1}(e_i - \bar{e})(s_i - \bar{s})}{\sqrt{\sum ^n _{i=1}(e_i - \bar{e})^2} \sqrt{\sum ^n _{i=1}(s_i - \bar{s})^2}})^2

:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Coefficient of Determination
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:rsr`

## Signature
```python
def rsr(evaluation, simulation)
```

## Docstring (examples removed)
```
RMSE-observations standard deviation ratio

Corresponding paper:
Moriasi, Arnold, Van Liew, Bingner, Harmel, Veith, 2007, Model Evaluation Guidelines for Systematic Quantification of Accuracy in Watershed Simulations

output:
    rsr: RMSE-observations standard deviation ratio
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---
# Spec pack: `spotpy.objectivefunctions:volume_error`

## Signature
```python
def volume_error(evaluation, simulation)
```

## Docstring (examples removed)
```
Returns the Volume Error (Ve).
It is an indicator of the agreement between the averages of the simulated
and observed runoff (i.e. long-term water balance).
used in this paper:
Reynolds, J.E., S. Halldin, C.Y. Xu, J. Seibert, and A. Kauffeldt. 2017.
“Sub-Daily Runoff Predictions Using Parameters Calibrated on the Basis of Data with a
Daily Temporal Resolution.” Journal of Hydrology 550 (July):399–411.
https://doi.org/10.1016/j.jhydrol.2017.05.012.

    .. math::

     Sum(simulation-evaluation)/sum(simulation)
:evaluation: Observed data to compared with simulation data.
:type: list

:simulation: simulation data to compared with evaluation data
:type: list

:return: Volume Error
:rtype: float
```

## Module docstring
```
Copyright (c) 2015 by Tobias Houska

This file is part of Statistical Parameter Estimation Tool (SPOTPY).

:author: Tobias Houska

This tool holds functions for statistic analysis. It takes Python-lists and
returns the objective function value of interest.
```


---

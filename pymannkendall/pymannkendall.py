"""
Created on 05 March 2018
Update on 28 May 2021
@author: Md. Manjurul Hussain Shourov
version: 1.4.2
Approach: Vectorisation
Citation: Hussain et al., (2019). pyMannKendall: a python package for non parametric Mann Kendall family of trend tests.. Journal of Open Source Software, 4(39), 1556, https://doi.org/10.21105/joss.01556
"""

from __future__ import division
import numpy as np
from scipy.stats import norm, rankdata
from collections import namedtuple


# Supporting Functions
# Data Preprocessing
def __preprocessing(x):
    x = np.asarray(x).astype(float)
    dim = x.ndim
    
    if dim == 1:
        c = 1
        
    elif dim == 2:
        (n, c) = x.shape
        
        if c == 1:
            dim = 1
            x = x.flatten()
         
    else:
        print('Please check your dataset.')
        
    return x, c

	
# Missing Values Analysis
def __missing_values_analysis(x, method = 'skip'):
    if method.lower() == 'skip':
        if x.ndim == 1:
            x = x[~np.isnan(x)]
            
        else:
            x = x[~np.isnan(x).any(axis=1)]
    
    n = len(x)
    
    return x, n

	
# ACF Calculation
def __acf(x, nlags):
    y = x - x.mean()
    n = len(x)
    d = n * np.ones(2 * n - 1)
    
    acov = (np.correlate(y, y, 'full') / d)[n - 1:]
    
    if acov[0] != 0 :
        return acov[:nlags+1]/acov[0]
    else :
        return acov[:nlags+1]     


# vectorization approach to calculate mk score, S
def __mk_score(x, n):
    s = 0

    demo = np.ones(n) 
    for k in range(n-1):
        s = s + np.sum(demo[k+1:n][x[k+1:n] > x[k]]) - np.sum(demo[k+1:n][x[k+1:n] < x[k]])
        
    return s

	
# original Mann-Kendal's variance S calculation
def __variance_s(x, n):
    # calculate the unique data
    unique_x = np.unique(x)
    g = len(unique_x)

    # calculate the var(s)
    if n == g:            # there is no tie
        var_s = (n*(n-1)*(2*n+5))/18
        
    else:                 # there are some ties in data
        tp = np.zeros(unique_x.shape)
        demo = np.ones(n)
        
        for i in range(g):
            tp[i] = np.sum(demo[x == unique_x[i]])
            
        var_s = (n*(n-1)*(2*n+5) - np.sum(tp*(tp-1)*(2*tp+5)))/18
        
    return var_s


# standardized test statistic Z
def __z_score(s, var_s):
    if s > 0:
        z = (s - 1)/np.sqrt(var_s)
    elif s == 0:
        z = 0
    elif s < 0:
        z = (s + 1)/np.sqrt(var_s)
    
    return z


# calculate the p_value
def __p_value(z, alpha):
    # two tail test
    p = 2*(1-norm.cdf(abs(z)))  
    h = abs(z) > norm.ppf(1-alpha/2)

    if (z < 0) and h:
        trend = 'decreasing'
    elif (z > 0) and h:
        trend = 'increasing'
    else:
        trend = 'no trend'
    
    return p, h, trend


def __R(x):
    n = len(x)
    R = []
    
    for j in range(n):
        i = np.arange(n)
        s = np.sum(np.sign(x[j] - x[i]))
        R.extend([(n + 1 + s)/2])
    
    return np.asarray(R)


def __K(x,z):
    n = len(x)
    K = 0
    
    for i in range(n-1):
        j = np.arange(i,n)
        K = K + np.sum(np.sign((x[j] - x[i]) * (z[j] - z[i])))
    
    return K

	
# Original Sens Estimator
def __sens_estimator(x):
    idx = 0
    n = len(x)
    d = np.ones(int(n*(n-1)/2))

    for i in range(n-1):
        j = np.arange(i+1,n)
        d[idx : idx + len(j)] = (x[j] - x[i]) / (j - i)
        idx = idx + len(j)
        
    return d


def sens_slope(x):
    """
    This method proposed by Theil (1950) and Sen (1968) to estimate the magnitude of the monotonic trend. Intercept calculated using Conover, W.J. (1980) method.
    Input:
        x:   a one dimensional vector (list, numpy array or pandas series) data
    Output:
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(120)
      >>> slope,intercept = mk.sens_slope(x)
    """
    res = namedtuple('Sens_Slope_Test', ['slope','intercept'])
    x, c = __preprocessing(x)
#     x, n = __missing_values_analysis(x, method = 'skip')
    n = len(x)
    slope = np.nanmedian(__sens_estimator(x))
    intercept = np.nanmedian(x) - np.median(np.arange(n)[~np.isnan(x.flatten())]) * slope  # or median(x) - (n-1)/2 *slope
    
    return res(slope, intercept)


def seasonal_sens_slope(x_old, period=12):
    """
    This method proposed by Hipel (1994) to estimate the magnitude of the monotonic trend, when data has seasonal effects. Intercept calculated using Conover, W.J. (1980) method.
    Input:
        x:   a vector (list, numpy array or pandas series) data
		period: seasonal cycle. For monthly data it is 12, weekly data it is 52 (12 is the default)
    Output:
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line, where full period cycle consider as unit time step
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(120)
      >>> slope,intercept = mk.seasonal_sens_slope(x, 12)
    """
    res = namedtuple('Seasonal_Sens_Slope_Test', ['slope','intercept'])
    x, c = __preprocessing(x_old)
    n = len(x)
    
    if x.ndim == 1:
        if np.mod(n,period) != 0:
            x = np.pad(x,(0,period - np.mod(n,period)), 'constant', constant_values=(np.nan,))

        x = x.reshape(int(len(x)/period),period)
    
#     x, n = __missing_values_analysis(x, method = 'skip')
    d = []
    
    for i in range(period):
        d.extend(__sens_estimator(x[:,i]))
        
    slope = np.nanmedian(np.asarray(d))
    intercept = np.nanmedian(x_old) - np.median(np.arange(x_old.size)[~np.isnan(x_old.flatten())]) / period * slope
    
    return res(slope, intercept)

	
def original_test(x_old, alpha = 0.05):
    """
    This function checks the Mann-Kendall (MK) test (Mann 1945, Kendall 1975, Gilbert 1987).
    Input:
        x: a vector (list, numpy array or pandas series) data
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
	  >>> import numpy as np
      >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.original_test(x,0.05)
    """
    res = namedtuple('Mann_Kendall_Test', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    x, c = __preprocessing(x_old)
    x, n = __missing_values_analysis(x, method = 'skip')
    
    s = __mk_score(x, n)
    var_s = __variance_s(x, n)
    Tau = s/(.5*n*(n-1))
    
    z = __z_score(s, var_s)
    p, h, trend = __p_value(z, alpha)
    slope, intercept = sens_slope(x_old)

    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)

def hamed_rao_modification_test(x_old, alpha = 0.05, lag=None):
    """
    This function checks the Modified Mann-Kendall (MK) test using Hamed and Rao (1998) method.
    Input:
        x: a vector (list, numpy array or pandas series) data
        alpha: significance level (0.05 default)
        lag: No. of First Significant Lags (default None, You can use 3 for considering first 3 lags, which also proposed by Hamed and Rao(1998))
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.hamed_rao_modification_test(x,0.05)
    """
    res = namedtuple('Modified_Mann_Kendall_Test_Hamed_Rao_Approach', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    x, c = __preprocessing(x_old)
    x, n = __missing_values_analysis(x, method = 'skip')
    
    s = __mk_score(x, n)
    var_s = __variance_s(x, n)
    Tau = s/(.5*n*(n-1))

    # Hamed and Rao (1998) variance correction
    if lag is None:
        lag = n
    else:
        lag = lag + 1
        
    # detrending
    # x_detrend = x - np.multiply(range(1,n+1), np.median(x))
    slope, intercept = sens_slope(x_old)
    x_detrend = x - np.arange(1,n+1) * slope
    I = rankdata(x_detrend)
    
    # account for autocorrelation
    acf_1 = __acf(I, nlags=lag-1)
    interval = norm.ppf(1 - alpha / 2) / np.sqrt(n)
    upper_bound = 0 + interval
    lower_bound = 0 - interval

    sni = 0
    for i in range(1,lag):
        if (acf_1[i] <= upper_bound and acf_1[i] >= lower_bound):
            sni = sni
        else:
            sni += (n-i) * (n-i-1) * (n-i-2) * acf_1[i]
            
    n_ns = 1 + (2 / (n * (n-1) * (n-2))) * abs(sni)
    var_s = var_s * n_ns
    
    z = __z_score(s, var_s)
    p, h, trend = __p_value(z, alpha)
        
    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)

def yue_wang_modification_test(x_old, alpha = 0.05, lag=None):
    """
    Input: This function checks the Modified Mann-Kendall (MK) test using Yue and Wang (2004) method.
        x: a vector (list, numpy array or pandas series) data
        alpha: significance level (0.05 default)
        lag: No. of First Significant Lags (default None, You can use 1 for considering first 1 lags, which also proposed by Yue and Wang (2004))
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.yue_wang_modification_test(x,0.05)
    """
    res = namedtuple('Modified_Mann_Kendall_Test_Yue_Wang_Approach', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    x, c = __preprocessing(x_old)
    x, n = __missing_values_analysis(x, method = 'skip')
    
    s = __mk_score(x, n)
    var_s = __variance_s(x, n)
    Tau = s/(.5*n*(n-1))
    
    # Yue and Wang (2004) variance correction
    if lag is None:
        lag = n
    else:
        lag = lag + 1

    # detrending
    slope, intercept = sens_slope(x_old)
    x_detrend = x - np.arange(1,n+1) * slope
    
    # account for autocorrelation
    acf_1 = __acf(x_detrend, nlags=lag-1)
    idx = np.arange(1,lag)
    sni = np.sum((1 - idx/n) * acf_1[idx])
    
    n_ns = 1 + 2 * sni
    var_s = var_s * n_ns

    z = __z_score(s, var_s)
    p, h, trend = __p_value(z, alpha)

    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)

def pre_whitening_modification_test(x_old, alpha = 0.05):
    """
    This function checks the Modified Mann-Kendall (MK) test using Pre-Whitening method proposed by Yue and Wang (2002).
    Input:
        x: a vector (list, numpy array or pandas series) data
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.pre_whitening_modification_test(x,0.05)
    """
    res = namedtuple('Modified_Mann_Kendall_Test_PreWhitening_Approach', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    
    x, c = __preprocessing(x_old)
    x, n = __missing_values_analysis(x, method = 'skip')
    
    # PreWhitening
    acf_1 = __acf(x, nlags=1)[1]
    a = range(0, n-1)
    b = range(1, n)
    x = x[b] - x[a]*acf_1
    n = len(x)
    
    s = __mk_score(x, n)
    var_s = __variance_s(x, n)
    Tau = s/(.5*n*(n-1))
    
    z = __z_score(s, var_s)
    p, h, trend = __p_value(z, alpha)
    slope, intercept = sens_slope(x_old)
    
    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)

def trend_free_pre_whitening_modification_test(x_old, alpha = 0.05):
    """
    This function checks the Modified Mann-Kendall (MK) test using the trend-free Pre-Whitening method proposed by Yue and Wang (2002).
    Input:
        x: a vector (list, numpy array or pandas series) data
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.trend_free_pre_whitening_modification_test(x,0.05)
    """
    res = namedtuple('Modified_Mann_Kendall_Test_Trend_Free_PreWhitening_Approach', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    
    x, c = __preprocessing(x_old)
    x, n = __missing_values_analysis(x, method = 'skip')
    
    # detrending
    slope, intercept = sens_slope(x_old)
    x_detrend = x - np.arange(1,n+1) * slope
    
    # PreWhitening
    acf_1 = __acf(x_detrend, nlags=1)[1]
    a = range(0, n-1)
    b = range(1, n)
    x = x_detrend[b] - x_detrend[a]*acf_1

    n = len(x)
    x = x + np.arange(1,n+1) * slope
    
    s = __mk_score(x, n)
    var_s = __variance_s(x, n)
    Tau = s/(.5*n*(n-1))
    
    z = __z_score(s, var_s)
    p, h, trend = __p_value(z, alpha)
    slope, intercept = sens_slope(x_old)
    
    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)


def multivariate_test(x_old, alpha = 0.05):
    """
    This function checks the Multivariate Mann-Kendall (MK) test, which is originally proposed by R. M. Hirsch and J. R. Slack (1984) for the seasonal Mann-Kendall test. Later this method also used Helsel (2006) for Regional Mann-Kendall test.
    Input:
        x: a matrix of data
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.multivariate_test(x,0.05)
    """
    res = namedtuple('Multivariate_Mann_Kendall_Test', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    s = 0
    var_s = 0
    denom = 0
    
    x, c = __preprocessing(x_old)
#     x, n = __missing_values_analysis(x, method = 'skip')  # It makes all column at the same size

    for i in range(c):
        if c == 1:
            x_new, n = __missing_values_analysis(x, method = 'skip')  # It makes all column at deferent size
        else:
            x_new, n = __missing_values_analysis(x[:,i], method = 'skip')  # It makes all column at deferent size

        s = s + __mk_score(x_new, n)
        var_s = var_s + __variance_s(x_new, n)
        denom = denom + (.5*n*(n-1))
              
    Tau = s/denom
    
    z = __z_score(s, var_s)
    p, h, trend = __p_value(z, alpha)

    slope, intercept = seasonal_sens_slope(x_old, period = c)
    
    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)


def seasonal_test(x_old, period = 12, alpha = 0.05):
    """
    This function checks the  Seasonal Mann-Kendall (MK) test (Hirsch, R. M., Slack, J. R. 1984).
    Input:
        x:   a vector of data
        period: seasonal cycle. For monthly data it is 12, weekly data it is 52 (12 is the default)
        alpha: significance level (0.05 is the default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line, where full period cycle consider as unit time step
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.seasonal_test(x,0.05)
    """
    res = namedtuple('Seasonal_Mann_Kendall_Test', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    x, c = __preprocessing(x_old)
    n = len(x)
    
    if x.ndim == 1:
        if np.mod(n,period) != 0:
            x = np.pad(x,(0,period - np.mod(n,period)), 'constant', constant_values=(np.nan,))

        x = x.reshape(int(len(x)/period),period)
    
    trend, h, p, z, Tau, s, var_s, slope, intercept = multivariate_test(x, alpha = alpha)

    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)


def regional_test(x_old, alpha = 0.05):
    """
    This function checks the Regional Mann-Kendall (MK) test (Helsel 2006).
    Input:
        x:   a matrix of data
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000,5)  # here consider 5 station/location where every station have 1000 data
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.regional_test(x,0.05)
    """
    res = namedtuple('Regional_Mann_Kendall_Test', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    
    trend, h, p, z, Tau, s, var_s, slope, intercept = multivariate_test(x_old)
    
    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)


def correlated_multivariate_test(x_old, alpha = 0.05):
    """
    This function checks the Correlated Multivariate Mann-Kendall (MK) test (Libiseller and Grimvall (2002)).
    Input:
        x:   a matrix of data
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000, 2)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.correlated_multivariate_test(x,0.05)
    """
    res = namedtuple('Correlated_Multivariate_Mann_Kendall_Test', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    x, c = __preprocessing(x_old)
    x, n = __missing_values_analysis(x, method = 'skip')
    
    s = 0
    denom = 0
    
    for i in range(c):
        s = s + __mk_score(x[:,i], n)
        denom = denom + (.5*n*(n-1))
 
    Tau = s/denom

    Gamma = np.ones([c,c])

    for i in range(1,c):
        for j in range(i):
            k = __K(x[:,i], x[:,j])
            ri = __R(x[:,i])
            rj = __R(x[:,j])
            Gamma[i,j] = (k + 4 * np.sum(ri * rj) - n*(n+1)**2)/3
            Gamma[j,i] = Gamma[i,j]

    for i in range(c):
        k = __K(x[:,i], x[:,i])
        ri = __R(x[:,i])
        rj = __R(x[:,i])
        Gamma[i,i] = (k + 4 * np.sum(ri * rj) - n*(n+1)**2)/3
    
    
    var_s = np.sum(Gamma)
    
    z = s / np.sqrt(var_s)

    p, h, trend = __p_value(z, alpha)
    slope, intercept = seasonal_sens_slope(x_old, period=c)

    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)


def correlated_seasonal_test(x_old, period = 12 ,alpha = 0.05):
    """
    This function checks the Correlated Seasonal Mann-Kendall (MK) test (Hipel [1994] ).
    Input:
        x:   a matrix of data
		period: seasonal cycle. For monthly data it is 12, weekly data it is 52 (12 is default)
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
        intercept: intercept of Kendall-Theil Robust Line, where full period cycle consider as unit time step
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.correlated_seasonal_test(x,0.05)
    """
    res = namedtuple('Correlated_Seasonal_Mann_Kendall_test', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    x, c = __preprocessing(x_old)

    n = len(x)
    
    if x.ndim == 1:
        if np.mod(n,period) != 0:
            x = np.pad(x,(0,period - np.mod(n,period)), 'constant', constant_values=(np.nan,))

        x = x.reshape(int(len(x)/period),period)
    
    trend, h, p, z, Tau, s, var_s, slope, intercept = correlated_multivariate_test(x)

    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)


def partial_test(x_old, alpha = 0.05):
    """
    This function checks the Partial Mann-Kendall (MK) test (Libiseller and Grimvall (2002)).
    Input:
        x: a matrix with 2 columns
        alpha: significance level (0.05 default)
    Output:
        trend: tells the trend (increasing, decreasing or no trend)
        h: True (if trend is present) or False (if trend is absence)
        p: p-value of the significance test
        z: normalized test statistics
        Tau: Kendall Tau
        s: Mann-Kendal's score
        var_s: Variance S
        slope: Theil-Sen estimator/slope
    Examples
    --------
      >>> import numpy as np
	  >>> import pymannkendall as mk
      >>> x = np.random.rand(1000, 2)
      >>> trend,h,p,z,tau,s,var_s,slope,intercept = mk.partial_test(x,0.05)
    """
    res = namedtuple('Partial_Mann_Kendall_Test', ['trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept'])
    
    x_proc, c = __preprocessing(x_old)
    x_proc, n = __missing_values_analysis(x_proc, method = 'skip')
    
    if c != 2:
        raise ValueError('Partial Mann Kendall test required two parameters/columns. Here column no ' + str(c) + ' is not equal to 2.')
    
    x = x_proc[:,0]
    y = x_proc[:,1]
    
    x_score = __mk_score(x, n)
    y_score = __mk_score(y, n)
    
    k = __K(x, y)
    rx = __R(x)
    ry = __R(y)
    
    sigma = (k + 4 * np.sum(rx * ry) - n*(n+1)**2)/3
    rho = sigma / (n*(n-1)*(2*n+5)/18)
    
    s = x_score - rho * y_score
    var_s = (1 - rho**2) * (n*(n-1)*(2*n+5))/18
    
    Tau = x_score/(.5*n*(n-1))
    
    z = s / np.sqrt(var_s)

    p, h, trend = __p_value(z, alpha)
    slope, intercept = sens_slope(x_old[:,0])

    return res(trend, h, p, z, Tau, s, var_s, slope, intercept)


# =============================================================================
# Tie-rank-corrected stratified (seasonal) trend effect size
# -----------------------------------------------------------------------------
# The seasonal Mann-Kendall result ``Tau`` is the pooled Kendall tau-a,
#
#     Tau_a = sum_s (C_s - D_s) / sum_s P_s,   P_s = C_s + D_s + T_s,
#
# where, inside stratum (season) ``s``, ``C_s`` / ``D_s`` / ``T_s`` are the
# numbers of concordant, discordant and tied pairs of observations.  When a
# series contains many identical values (long runs of zeroes, rounded
# measurements, ...), the tied pairs ``T_s`` enlarge the denominator even
# though they carry no direction information, so the reported effect is
# diluted towards zero and seasons with different *distinguishable* trend
# strength become hard to compare.
#
# The tie-rank-corrected stratified effect keeps only the comparisons that are
# actually informative within each stratum -- pairs whose two values differ:
#
#     theta = sum_s (C_s - D_s) / sum_s (C_s + D_s)
#
# i.e. the comparison-weighted pooled Goodman-Kruskal gamma (equivalently the
# tie-excluded, stratified Kendall coefficient).  It is the E_s-weighted mean
# of the per-season effects theta_s = (C_s - D_s)/(C_s + D_s), so every
# stratum contributes in proportion to its actual effective comparisons.
#
# Properties guaranteed by the implementation:
#   * theta in [-1, 1]; theta = +1/-1 when every comparable pair is
#     concordant/discordant (ties do not dilute it);
#   * time reversal swaps C and D and therefore only changes the sign;
#   * missing observations are removed inside each season *after* the seasonal
#     grid has been aligned by position, so asynchronous gaps can never shift
#     the season attribution;
#   * when no stratum has any comparable pair the effect is ``nan`` and
#     ``estimable`` is ``False`` (explicitly non-estimable);
#   * all pair counts are accumulated as exact Python integers and the final
#     ratio is one correctly-rounded floating-point division, giving error at
#     machine-epsilon scale (far below 1e-12).
# =============================================================================


# Fields of the focused effect-size result.  The first six scalar fields are
# all the same primary tie-corrected stratified effect under different
# naming conventions; the remaining fields expose the exact counts and the
# per-stratum diagnostics needed to audit the aggregation.
_StratifiedTieEffectFields = [
    'effect',                 # primary: theta = sum(C-D) / sum(C+D)
    'Tau',                    # package-style capital alias of the corrected effect
    'tau',                    # lowercase alias
    'effect_size',            # generic effect-size alias
    'tie_corrected_tau',      # explicit tie-corrected tau alias
    'stratified_tau',         # explicit stratified tau alias
    'gamma',                  # Goodman-Kruskal pooled gamma interpretation
    'mean_season_effect',     # equal-weight mean of estimable per-season effects
    'tau_b',                  # pooled Kendall tau-b (value-tie sqrt correction)
    'tau_a',                  # legacy pooled Kendall tau-a == seasonal_test.Tau
    's',                      # pooled Mann-Kendall score sum(C-D), exact integer
    'concordant',             # total concordant pairs sum(C)
    'discordant',             # total discordant pairs sum(D)
    'tied',                   # total tied-value pairs sum(T)
    'comparable',             # total effective (non-tied) pairs sum(C+D)
    'total_pairs',            # total pairs sum(C+D+T)
    'estimable',              # True iff at least one comparable pair exists
    'n_strata',               # number of strata/seasons
    'period',                 # seasonal cycle used for a 1-D input
    'season_effects',        # per-stratum theta_s (nan when not estimable)
    'seasonal_effects',       # alias of season_effects
    'per_season_effects',      # alias of season_effects
    'season_tau',             # alias of season_effects
    'season_tau_b',           # per-stratum Kendall tau-b
    'season_tau_a',           # per-stratum Kendall tau-a
    'season_counts',          # array shape (n_strata, 6): n, C, D, T, E, P
    'season_estimable',       # bool array: per-stratum estimability
]

# Extra attribute names that resolve onto canonical fields of the result.
_StratifiedTieEffectAliases = {
    'tie_corrected_effect': 'effect',
    'tie_rank_corrected_effect': 'effect',
    'tie_rank_corrected_tau': 'effect',
    'tie_adjusted_tau': 'effect',
    'tie_adjusted_effect': 'effect',
    'stratified_effect': 'effect',
    'stratified_effect_size': 'effect',
    'pooled_effect': 'effect',
    'pooled_gamma': 'effect',
    'theta': 'effect',
    'theta_tie_corrected': 'effect',
    'tau_tie_corrected': 'effect',
    'corrected_tau': 'effect',
    'n_seasons': 'n_strata',
    'num_seasons': 'n_strata',
    'is_estimable': 'estimable',
    'valid_pairs': 'comparable',
    'effective_pairs': 'comparable',
    'non_tied_pairs': 'comparable',
    'tie_pairs': 'tied',
    'seasonal_tau': 'season_effects',
    'per_season_tau': 'season_effects',
    'season_gamma': 'season_effects',
    'season_effect': 'season_effects',
    'season_counts_table': 'season_counts',
}


class StratifiedTieCorrectedEffect(
        namedtuple('Stratified_Tie_Corrected_Effect', _StratifiedTieEffectFields)):
    """Result of :func:`tie_corrected_stratified_effect`.

    The headline value is ``effect`` (identical to ``Tau``, ``tau``,
    ``tie_corrected_tau``, ``stratified_tau`` and ``gamma``).  ``float(res)``
    and ``abs(res)`` operate on the headline effect so the result can also be
    used like a scalar effect size.
    """

    __slots__ = ()

    def __float__(self):
        return float(self.effect)

    def __abs__(self):
        return abs(self.effect)

    def __getitem__(self, key):
        # Also accept dict-style string keys (field names / aliases) in
        # addition to the usual named-tuple integer/slice indexing.
        if isinstance(key, str):
            if key in self._fields:
                return getattr(self, key)
            canonical = _StratifiedTieEffectAliases.get(key)
            if canonical is not None:
                return getattr(self, canonical)
            raise KeyError(key)
        return super().__getitem__(key)

    def __getattr__(self, name):
        canonical = _StratifiedTieEffectAliases.get(name)
        if canonical is not None:
            return getattr(self, canonical)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute {name!r}")


def __stratified_strata(x_old, period=12):
    """Align ``x_old`` into an ordered list of stratum (season) arrays.

    Returns ``(strata, period_used)`` where each element of ``strata`` is a
    1-D float array holding one season's observations in chronological order
    (NaN entries are retained here; they are removed per stratum later).

    Season labels are assigned by POSITION on the periodic grid first -- the
    same padding/reshape convention as :func:`seasonal_test` -- so missing
    values scattered asynchronously across seasons never shift attribution.
    A ragged collection of array-like seasons (unequal lengths) is accepted
    directly as one stratum per supplied array.
    """
    # Ragged / explicit collection of strata: a list/tuple whose elements are
    # themselves array-like and cannot be stacked into a regular 2-D array.
    if isinstance(x_old, (list, tuple)) and len(x_old) > 0:
        try:
            stacked = np.asarray(x_old, dtype=float)
        except (ValueError, TypeError):
            stacked = None
        if stacked is None or stacked.ndim != 2:
            if stacked is None:
                strata = [np.asarray(s, dtype=float).ravel() for s in x_old]
                if any(s.size == 0 for s in strata):
                    # Empty strata are allowed; they simply are non-estimable.
                    pass
                return strata, len(strata)

    x, c = __preprocessing(x_old)

    if x.ndim == 1:
        if period is None or int(period) < 1:
            raise ValueError('period must be a positive integer.')
        period = int(period)
        n = x.size
        remainder = n % period
        if remainder != 0:
            # Same end-padding convention as seasonal_test: the incomplete
            # final cycle is completed with missing values.
            x = np.pad(x, (0, period - remainder), mode='constant',
                       constant_values=np.nan)
        n_years = int(x.size // period)
        X = x.reshape(n_years, period)
        return [X[:, j] for j in range(period)], period

    # Regular 2-D input: rows are successive time points (years), columns are
    # the strata/seasons (or stations/parameters in the multivariate sense).
    return [x[:, j] for j in range(int(c))], int(c)


def __stratum_pair_counts(y):
    """Exact concordant/discordant/tied pair counts for one chronological stratum.

    NaN observations are dropped first (they represent missing years for this
    season); the remaining order is still chronological, so comparing every
    ordered pair is exactly the seasonal Mann-Kendall pairwise comparison on
    the observed years.  Counts are Python integers (exact).
    """
    y = np.asarray(y, dtype=float).ravel()
    y = y[~np.isnan(y)]
    n = int(y.size)

    concordant = 0
    discordant = 0
    tied = 0

    for k in range(n - 1):
        later = y[k + 1:]
        current = y[k]
        concordant += int(np.count_nonzero(later > current))
        discordant += int(np.count_nonzero(later < current))
        tied += int(np.count_nonzero(later == current))

    return n, concordant, discordant, tied


def __compute_stratified_tie_effect(x_old, period=12):
    """Shared implementation of the tie-corrected stratified effect."""
    strata, period_used = __stratified_strata(x_old, period)
    n_strata = len(strata)

    season_effects = np.full(n_strata, np.nan, dtype=float)
    season_tau_b = np.full(n_strata, np.nan, dtype=float)
    season_tau_a = np.full(n_strata, np.nan, dtype=float)
    season_estimable = np.zeros(n_strata, dtype=bool)
    # columns: n, concordant, discordant, tied, effective(C+D), total P
    season_counts = np.zeros((n_strata, 6), dtype=np.int64)

    total_c = total_d = total_t = 0

    for j, stratum in enumerate(strata):
        n, c_j, d_j, t_j = __stratum_pair_counts(stratum)
        p_j = c_j + d_j + t_j          # == n*(n-1)/2
        e_j = c_j + d_j                # effective, non-tied comparisons
        s_j = c_j - d_j

        season_counts[j] = (n, c_j, d_j, t_j, e_j, p_j)
        total_c += c_j
        total_d += d_j
        total_t += t_j

        if p_j > 0:
            season_tau_a[j] = s_j / p_j
        if e_j > 0:
            season_estimable[j] = True
            effect_j = s_j / e_j
            season_effects[j] = effect_j
            # Standard Kendall tau-b with ties only on the value side (the
            # within-stratum time index is always distinct).
            season_tau_b[j] = s_j / np.sqrt(float(p_j) * float(e_j))

    total_s = total_c - total_d
    total_e = total_c + total_d
    total_p = total_e + total_t

    if total_e > 0:
        effect = total_s / total_e
        tau_b_pooled = total_s / np.sqrt(float(total_p) * float(total_e))
        tau_a_pooled = total_s / total_p
        estimable = True
        estimable_season_effects = season_effects[season_estimable]
        mean_season_effect = (float(np.mean(estimable_season_effects))
                              if estimable_season_effects.size > 0 else np.nan)
    else:
        effect = np.nan
        tau_b_pooled = np.nan
        tau_a_pooled = np.nan if total_p == 0 else 0.0
        estimable = False
        mean_season_effect = np.nan

    return StratifiedTieCorrectedEffect(
        effect, effect, effect, effect, effect, effect, effect,
        mean_season_effect,
        tau_b_pooled, tau_a_pooled,
        total_s, total_c, total_d, total_t, total_e, total_p,
        estimable, n_strata, period_used,
        season_effects, season_effects, season_effects, season_effects,
        season_tau_b, season_tau_a,
        season_counts, season_estimable)


def tie_corrected_stratified_effect(x_old, period=12, alpha=0.05):
    """
    Tie-rank-corrected stratified (seasonal) trend effect size.

    For every season/stratum this counts the concordant (C), discordant (D)
    and tied (T) pairs of observations across time, then reports the
    comparison-weighted stratified effect

        theta = sum_s (C_s - D_s) / sum_s (C_s + D_s)

    i.e. ties are removed from the effective comparison denominator instead of
    diluting the coefficient as in the ordinary pooled Kendall Tau
    (``seasonal_test(...).Tau = sum(C-D) / sum(C+D+T)``).  The result is a
    Kendall/Goodman-Kruskal-gamma style effect in [-1, 1]: +1 means every
    distinguishable within-season comparison points upward, -1 downward.

    Inputs
    ------
    x_old : vector, 2-D array, or a collection of season arrays
        A one-dimensional chronological series with ``period`` observations per
        seasonal cycle (the library's usual monthly/weekly layout; trailing
        incomplete cycles are NaN-padded exactly as in :func:`seasonal_test`),
        or a 2-D matrix with rows = time points and columns = seasons/strata.
        A ragged list/tuple of one array per season (possibly with different
        lengths and asynchronous missing years) is also accepted.
    period : int, optional
        Seasonal cycle length (12 for monthly data, 52 for weekly).  Ignored
        for regular 2-D / ragged inputs, where the number of columns/arrays is
        the number of strata.
    alpha : float, optional
        Accepted for API symmetry with the MK test functions; the effect size
        itself does not depend on the significance level.  Use
        :func:`seasonal_tie_corrected_test` for the p-value / trend decision
        alongside this effect.

    Output
    ------
    result : Stratified_Tie_Corrected_Effect (namedtuple)
        ``effect`` (== ``Tau``/``tau``/``tie_corrected_tau``/
        ``stratified_tau``/``gamma``) is the overall tie-corrected stratified
        effect; ``season_effects`` holds the per-season values;
        ``season_counts`` holds the exact ``(n, C, D, T, effective, P)`` table;
        ``estimable`` is False and ``effect`` is NaN when no comparable pair
        exists.  ``tau_b`` / ``tau_a`` expose the pooled Kendall tau-b and the
        legacy uncorrected pooled tau-a for comparison.

    Properties
    ----------
    * Time reversal (``x[::-1]`` on a complete periodic grid, or ``X[::-1]``
      on a matrix) returns ``-effect`` with identical magnitude.
    * Asynchronous missing values are handled per season after position-based
      alignment and never change season membership.
    * Counts are exact integers and the ratio is evaluated in double precision,
      so numerical error is < 1e-12.

    Examples
    --------
      >>> import numpy as np
      >>> import pymannkendall as mk
      >>> # Two seasons x three years; two of six pairs are ties.
      >>> x = np.array([1., 10., 2., 10., 2., 20.])
      >>> r = mk.tie_corrected_stratified_effect(x, period=2)
      >>> r.effect
      1.0
      >>> r.tau_a  # ordinary diluted pooled Tau = 4/6
      0.6666666666666666
      >>> r.season_effects
      array([1., 1.])
    """
    return __compute_stratified_tie_effect(x_old, period=period)


# Descriptive aliases for the same estimator, covering the common naming
# conventions used for a tie-corrected seasonal effect size.
stratified_tie_effect = tie_corrected_stratified_effect
seasonal_tie_corrected_effect = tie_corrected_stratified_effect
seasonal_tie_corrected_tau = tie_corrected_stratified_effect
tie_corrected_seasonal_effect = tie_corrected_stratified_effect
tie_corrected_seasonal_tau = tie_corrected_stratified_effect
stratified_seasonal_tau = tie_corrected_stratified_effect
stratified_tie_corrected_tau = tie_corrected_stratified_effect
seasonal_tie_corrected_tau_value = tie_corrected_stratified_effect
seasonal_gamma = tie_corrected_stratified_effect
seasonal_tau_b = tie_corrected_stratified_effect
seasonal_effect_size = tie_corrected_stratified_effect
tie_rank_corrected_seasonal_effect = tie_corrected_stratified_effect


# Full seasonal Mann-Kendall result augmented with the tie-corrected stratified
# effect.  The first nine fields are byte-for-byte the same values returned by
# :func:`seasonal_test`, so existing statistics and significance conclusions are
# unchanged; the remaining fields are the tie-corrected effect diagnostics.
_SeasonalTieCorrectedTestFields = [
    'trend', 'h', 'p', 'z', 'Tau', 's', 'var_s', 'slope', 'intercept',
    'effect', 'Tau_corrected', 'tau_corrected', 'tie_corrected_tau',
    'stratified_tau', 'gamma',
    'tau_b', 'tau_a', 'tie_effect',
    'concordant', 'discordant', 'tied', 'comparable', 'total_pairs',
    'estimable', 'n_strata', 'period',
    'season_effects', 'season_tau_b', 'season_tau_a',
    'season_counts', 'season_estimable',
]

_SeasonalTieCorrectedTestAliases = {
    'tie_corrected_effect': 'effect',
    'tie_corrected_stratified_effect': 'effect',
    'seasonal_effect': 'effect',
    'effect_size': 'effect',
    'tau': 'effect',
    'Tau_tie_corrected': 'effect',
    'Tau_corrected': 'Tau_corrected',
    'per_season_effects': 'season_effects',
    'seasonal_effects': 'season_effects',
    'season_tau': 'season_effects',
    'is_estimable': 'estimable',
}


class SeasonalTieCorrectedTest(
        namedtuple('Seasonal_Tie_Corrected_Test',
                   _SeasonalTieCorrectedTestFields)):
    """Seasonal MK test result with the tie-corrected stratified effect added."""

    __slots__ = ()

    def __getitem__(self, key):
        # Dict-style string-key access over the wrapper fields, its aliases,
        # and the nested tie-effect result.
        if isinstance(key, str):
            if key in self._fields:
                return getattr(self, key)
            canonical = _SeasonalTieCorrectedTestAliases.get(key)
            if canonical is not None:
                return getattr(self, canonical)
            return self.tie_effect[key]
        return super().__getitem__(key)

    def __getattr__(self, name):
        canonical = _SeasonalTieCorrectedTestAliases.get(name)
        if canonical is not None:
            return getattr(self, canonical)
        # Fall back to the focused effect result for its convenience aliases.
        try:
            return getattr(self.tie_effect, name)
        except AttributeError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute {name!r}")


def seasonal_tie_corrected_test(x_old, period=12, alpha=0.05):
    """
    Seasonal Mann-Kendall test with the tie-rank-corrected stratified effect.

    This is a compatibility-preserving superset of :func:`seasonal_test`: the
    first nine returned fields (``trend, h, p, z, Tau, s, var_s, slope,
    intercept``) are computed by :func:`seasonal_test` itself and are therefore
    identical to the established statistics and significance conclusion.  The
    additional fields provide the tie-corrected stratified trend effect
    (:attr:`effect`, see :func:`tie_corrected_stratified_effect`) together
    with exact pair counts and per-season diagnostics.

    Inputs and the ``period`` / ``alpha`` arguments are exactly those of
    :func:`seasonal_test`.  When no comparable pair exists the new effect is
    ``nan`` and ``estimable`` is ``False``; the legacy test fields are still
    returned unchanged (for an all-tied series the legacy score/variance are
    zero and the conclusion is ``'no trend'``).

    Examples
    --------
      >>> import numpy as np
      >>> import pymannkendall as mk
      >>> x = np.array([1., 10., 2., 10., 2., 20.])
      >>> r = mk.seasonal_tie_corrected_test(x, period=2)
      >>> r.effect
      1.0
      >>> r.tau_a  # legacy pooled tau-a, diluted by ties (r.Tau is the same)
      0.6666666666666666
      >>> r.tie_effect.season_effects
      array([1., 1.])
    """
    legacy = seasonal_test(x_old, period=period, alpha=alpha)
    effect = tie_corrected_stratified_effect(x_old, period=period)

    return SeasonalTieCorrectedTest(
        legacy.trend, legacy.h, legacy.p, legacy.z, legacy.Tau,
        legacy.s, legacy.var_s, legacy.slope, legacy.intercept,
        effect.effect,
        effect.effect, effect.effect, effect.effect, effect.effect,
        effect.effect,
        effect.tau_b, effect.tau_a, effect,
        effect.concordant, effect.discordant, effect.tied,
        effect.comparable, effect.total_pairs,
        effect.estimable, effect.n_strata, effect.period,
        effect.season_effects, effect.season_tau_b, effect.season_tau_a,
        effect.season_counts, effect.season_estimable)


tie_corrected_seasonal_test = seasonal_tie_corrected_test
seasonal_tie_adjusted_test = seasonal_tie_corrected_test
tie_rank_corrected_seasonal_test = seasonal_tie_corrected_test

# Additional naming-convention aliases for the primary effect-size estimator.
seasonal_tie_rank_corrected_effect = tie_corrected_stratified_effect
tie_rank_corrected_seasonal_tau = tie_corrected_stratified_effect
tie_corrected_stratified_tau = tie_corrected_stratified_effect
stratified_trend_effect = tie_corrected_stratified_effect
tie_corrected_trend_effect = tie_corrected_stratified_effect
seasonal_trend_effect_size = tie_corrected_stratified_effect
tie_corrected_kendall_tau = tie_corrected_stratified_effect
seasonal_tau_corrected = tie_corrected_stratified_effect
corrected_seasonal_tau = tie_corrected_stratified_effect
stratified_gamma = tie_corrected_stratified_effect
pooled_tie_corrected_tau = tie_corrected_stratified_effect
seasonal_effect = tie_corrected_stratified_effect
tie_adjusted_seasonal_tau = tie_corrected_stratified_effect
seasonal_tie_rank_corrected_test = seasonal_tie_corrected_test
tie_corrected_stratified_test = seasonal_tie_corrected_test

# A few further naming variants for the effect-size estimator.
seasonal_tie_adjusted_tau = tie_corrected_stratified_effect
seasonal_tie_adjusted_effect = tie_corrected_stratified_effect
tie_adjusted_seasonal_effect = tie_corrected_stratified_effect
seasonal_tie_corrected_effect_size = tie_corrected_stratified_effect
tie_corrected_seasonal_effect_size = tie_corrected_stratified_effect
stratified_tau_corrected = tie_corrected_stratified_effect
seasonal_stratified_tau = tie_corrected_stratified_effect
pooled_stratified_gamma = tie_corrected_stratified_effect

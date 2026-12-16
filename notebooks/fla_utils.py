# Set the project root directory (where all scripts and analysis data are located)
from pathlib import Path
import sys
import os
import time
import math
import glob
import numpy as np

import cmath
import scipy.signal as signal
from scipy.fft import fft, fftfreq
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import statsmodels.api as sm
import statsmodels.stats.multitest as multitest 
import nilearn
import nibabel as nib
import pandas as pd

from signal_utils import (polySplineDetrend, highPassFilter, resampleTrend, percentSignalChangeTimeSeries, getFFTPower)


def preprocessROIData(RunTimeseries,Fs, normalizePercent = True, detrendData = True, highPassData = True, resampleData = True, 
                      trimTime = 20, stimulationPeriod = 180, resampleRate = 4):
    """
    perform de-trending, high-pass filtering, and resampling of data
    
    Args:
        RunTimeSeries : numpy array of signal (in format channels x timepoints x runs)
        Fs : sampling rate of signal
        normalizePercent : convert the signal to % change from baseline where baseline is computed as the mean of the signal timecourse
        detrendData : insert splines every 20 s to remove low frequency drifts in the signal
        highPassData : high-pass filter data to remove signal below a certain frequency threshold
        resampleData : upsample or downsample data to a pre-specified rate (can help facilitate stimulus-frequency-locked averaging)
    Return :
        preprocROIData : numpy array of pre-processed signal (in format channels x timepoints x runs)
        nanChannels : unique channels containing NaNs in their timeseries
    """    
    nanChannels = []
    
    if resampleData:
        truncateSignalTime = int(np.round(trimTime * resampleRate))
        endSignalTime = int(np.round(stimulationPeriod * resampleRate))
        preprocROIData = np.zeros([RunTimeseries.shape[0],
                                   int(np.round((stimulationPeriod * resampleRate) - (trimTime * resampleRate))),
                                   RunTimeseries.shape[2]])
    else:
        truncateSignalTime = int(np.round(trimTime * Fs))
        endSignalTime = int(np.round(stimulationPeriod * Fs))
        preprocROIData = np.zeros([RunTimeseries.shape[0],
                                  int(np.round((stimulationPeriod * Fs) - (trimTime * Fs))), 
                                  RunTimeseries.shape[2]])
  

    print(preprocROIData.shape)
    for runIdx in np.arange(RunTimeseries.shape[2]):
        for channelIdx in np.arange(RunTimeseries.shape[0]):
            # Fs = 1/TR # initialize sampling rate for each iteration
            
            channelData = RunTimeseries[channelIdx,truncateSignalTime:endSignalTime,runIdx]
            if normalizePercent:
                channelData = percentSignalChangeTimeSeries(channelData, Fs, stimulationPeriod) 
                nanChannel = np.isnan(channelData).any()
                if nanChannel: 
                    nanChannels.append(channelIdx)
            else:
                nanChannel = np.all(channelData)
                if not nanChannel: 
                    nanChannels.append(channelIdx)
            
            if detrendData:
                interval = 20 # in seconds
                channelData = polySplineDetrend(channelData, Fs, interval, trend = 2, plotSummary = False)
            if highPassData:
                channelData = highPassFilter(channelData, Fs, cutoffFrequency = 0.05, plotSummary = False)
            if resampleData:         
                channelData, Fs = resampleTrend(channelData, Fs, resampleRate, plotSummary = False)
                            
            preprocROIData[channelIdx,:,runIdx] = channelData
            
    return preprocROIData, np.unique(nanChannels)




def fitChannelsGLM(RunTimeseries,Fs,foi,nuisance_foi):
    """
    fit periodic sine and cosine predictors to timeseries and retrieve model fit
    
    Args:
        RunTimeseries: numpy array of signal (in the format of channels x timepoints)
        Fs : sampling rate of signal (in Hz)
        fois : list of frequencies (period) of sinusoidal predictors (in Hz)

        nuisance_foi : 
    Return :
        channelModelFit : numpy array containing F-statistic for each channel's fit timeseries
    """      
    channelModelFit_Fstat = np.zeros([RunTimeseries.shape[0], len(foi)])
    channelModelFit_pvalue = np.zeros([RunTimeseries.shape[0], len(foi)])
    channelModelFit_rsquared = np.zeros([RunTimeseries.shape[0], len(foi)])
    channelModelFit_rsquaredAdj = np.zeros([RunTimeseries.shape[0], len(foi)])
    channelModelFit_amplitude = np.zeros([RunTimeseries.shape[0], len(foi)])
    channelModelFit_phase = np.zeros([RunTimeseries.shape[0], len(foi)])
    channelModelFit_pcorr = np.zeros([RunTimeseries.shape[0], len(foi)])
    
    
    # initialize time vector
    t = np.arange(0,RunTimeseries.shape[1]/Fs,1/Fs)
    # initialize nusiance regressors at confound fois
    if len(nuisance_foi) > 0:
        nuisanceGLMpred = np.zeros((len(t),len(nuisance_foi)*2))
        df_columns = []
        print(f'initializing scrubbing Design Matrix {nuisanceGLMpred.shape}')
        for foiIdx, foi_nuisance in enumerate(nuisance_foi):
            nuisance_sinPred = np.sin(2*np.pi*foi_nuisance*t)
            nuisance_cosPred = np.cos(2*np.pi*foi_nuisance*t)
    
            df_columns.append(f'sin {foi_nuisance} Hz')
            df_columns.append(f'cos {foi_nuisance} Hz')

            nuisanceGLMpred[:,foiIdx*2:(foiIdx*2)+2] = np.array([nuisance_sinPred,nuisance_cosPred]).T 

    
        design_matrix = pd.DataFrame(nuisanceGLMpred, columns = df_columns)
        # plotting.plot_design_matrix(design_matrix)   
        X_nuisance = sm.add_constant(nuisanceGLMpred)
        for channelIdx in np.arange(RunTimeseries.shape[0]):
            est = sm.OLS(RunTimeseries[channelIdx,:], X_nuisance)
            est_resid = est.fit().resid
            RunTimeseries[channelIdx,:] = est_resid
    

    
    # initialize predictors (sin and cosin waves at frequency of interest)
    df_columns = []
    GLMpred = np.zeros((len(t),len(foi)*2))
    for foiIdx, foi_analyzed in enumerate(foi):
        sinPred = np.sin(2*np.pi*foi_analyzed*t)
        cosPred = np.cos(2*np.pi*foi_analyzed*t)

        df_columns.append(f'sin {foi_analyzed} Hz')
        df_columns.append(f'cos {foi_analyzed} Hz')

        # add predictors for each foi
        GLMpred[:,foiIdx*2:(foiIdx*2)+2] = np.array([sinPred,cosPred]).T


    design_matrix = pd.DataFrame(GLMpred, columns = df_columns)
    print(f'initializing frequency-of-interest Design Matrix {GLMpred.shape}')
    # plotting.plot_design_matrix(design_matrix)   

    
    X = sm.add_constant(GLMpred)
    for channelIdx in np.arange(RunTimeseries.shape[0]):
    
        # Create linear regression object
        est = sm.OLS(RunTimeseries[channelIdx,:], X)
        est_results = est.fit()
        
        A = np.identity(len(est_results.params))

        for foiIdx, foi_analyzed in enumerate(foi):
            
            DM_contrast = A[(foiIdx*2)+1:(foiIdx*2)+3,:]       
     
            channelModelFit_Fstat[channelIdx, foiIdx] = est_results.f_test(DM_contrast).fvalue
            channelModelFit_pvalue[channelIdx, foiIdx] = est_results.f_test(DM_contrast).pvalue
            # channelModelFit_rsquared[channelIdx, foiIdx] = est_results.rsquared
            # channelModelFit_rsquaredAdj[channelIdx, foiIdx] = est_results.rsquared_adj
            #print(est_results.params)
            
            modelSinFit = est_results.params[(foiIdx*2)+1]
            modelCosinFit = est_results.params[(foiIdx*2)+2]
            channelModelFit_phase[channelIdx, foiIdx] = np.mod(np.arctan2(modelCosinFit,modelSinFit), 2*np.pi)
            channelModelFit_amplitude[channelIdx, foiIdx] = 2*np.sqrt(modelSinFit**2 + modelCosinFit**2)

    for foiIdx, foi_analyzed in enumerate(foi):
        _, channelModelFit_pcorr[:,foiIdx], _, _ = multitest.multipletests(channelModelFit_pvalue[:,foiIdx], method = 'fdr_bh') 



    
    return channelModelFit_Fstat, channelModelFit_pvalue, channelModelFit_amplitude, channelModelFit_phase





# Create function to generate 3D (channel x timepoints x run) array for thresholded GM ribbon channels
def cat_bold_data(bold_paths, first = True):
    for runIdx, bold_path in enumerate(bold_paths):
        print(f"Processing EPI run: {runIdx+1}")
        # On first loop iteration, generate 2D array with added dimension
        _bold_data_2d_cat = nib.load(bold_path).get_fdata()[:,:,np.newaxis]
        # Truncate data 
        print(f"Processing: {bold_path}")
        if first:   
            bold_data_2d_cat = _bold_data_2d_cat
            first = False

        # On every future iteration, append 2D array to added dimension    
        else:
            bold_data_2d_cat = np.concatenate((bold_data_2d_cat,_bold_data_2d_cat), axis=2)

        print(f'trial {runIdx+1}: series {bold_data_2d_cat.shape}')
    return np.swapaxes(bold_data_2d_cat,0,1)

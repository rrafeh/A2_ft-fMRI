#### This script generates bootstrapped (fractional overlap, F-statistic, amplitude, phase etc.) metric maps for further analyses (Project ft-fMRI: A0).
#### This uses a Monte Carlo approach to generte statistics maps by resampling the data using a 50/50 train-test split
# Author: Reebal Rafeh (03-2024). Do not reuse or redistribute without express permission

# set up libraries
from pathlib import Path
import os
import time
import math
import glob
import pickle

import numpy as np
import pandas as pd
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
from sklearn.model_selection import ShuffleSplit

import statsmodels.api as sm
import statsmodels.stats.multitest as multitest

import nibabel as nib
import nilearn
# from nilearn import plotting

### Initialize data pre-processing and analysis procedures

from signal_utils import (polySplineDetrend, highPassFilter, resampleTrend, percentSignalChangeTimeSeries, getFFTPower, getFourierSNR, collapseChannelTimeseries,
                            signalPhaseCoherence, phaseShiftSignal, phaseAlignSignal, getHarmonics, getSimFourierSNR)
   

from plot_utils import plot_mean_and_sem

from circ_utils import circular_dist

from fla_utils import preprocessROIData, fitChannelsGLM, cat_bold_data



#### Organize subject pre-processed 7T attention data from the oscprep workflow into 3D (channels x timepoints x task-run) arrays for further analysis
# Set the project root directory (where all scripts and analysis data are located)
projectDir = '/mnt/d/A1'
templateDir = f'{projectDir}/template'

# Control variables
TR = 0.25 # acquisition repitition time (in seconds)
Fs = 1/TR # sampling rate (in Hz)
fois = [.05, .075, .125, .2, .25, .325, .4, .45]
foi_nuisance = []

# Restriction of analysis period
stimulationPeriod = 180 # duration of stimulus protocol (in seconds)
trimTime = 20 # time at the beginning of each run that is truncated or excluded from analyses (in seconds)


# Signal resampling rate (if opted) to facilitate the examination of periodic components
resampleRate = 4 # resample rate of signal to facilitate stimulus-locked averaging (in Hz)
reFs = resampleRate


condLabels = ['AttendInF1F2Q', 'AttendInF1Q', 'AttendInF2Q']



sub_ids = ['010','011','013','014','015','016','017']
ses_ids = ['01','02','03','04']

derivativesDir = f'{projectDir}/outputs/fastfmri' # where to store outputs

for sub_id in sub_ids:

    outputDir = f'{projectDir}/outputs/sessionMaps'
    outputDir = Path(outputDir)
    if not outputDir.exists():
        outputDir.mkdir(parents=True)
    
    print(outputDir)
      
  
    
    for sesIdx, ses_id in enumerate(ses_ids):
    
    
        for condString in condLabels:
        
            #################### Aggregate sorted trial data paths ####################
            task_bold_paths = sorted(glob.glob(f'{derivativesDir}/sub-{sub_id}_ses-{ses_id}_task-{condString}*_desc-denoised_bold.dtseries.nii'))
            # task_bold_paths = sorted(glob.glob(f'{derivativesDir}/sub-{sub_id}_ses-*_task-{condString}*_desc-denoised_bold.dtseries.nii'))
        
            # Print some task paths to ensure that the correct files are sorted 
            print('======== BOLD trial paths ==========')
            for i,_p in enumerate(task_bold_paths):
                '\n\n'
                print(i+1, _p)
            
            #################### Aggregate trial data ####################
            boldData = cat_bold_data(task_bold_paths)
            print(f"Total number of {condString} trials: {boldData.shape[2]}")
        
        
            
            #################### Pre-process task data ####################
            preprocSeries, nanChannels = preprocessROIData(boldData,1/TR,True,False,False,False,trimTime = trimTime, stimulationPeriod = stimulationPeriod)
            del boldData
            
            #################### Initialize nan channels and non-nan channels across all runs and conditions ####################
            print(nanChannels)
            print(f' There are {len(nanChannels)} channels excluded from the analysis')
            AllChannels = np.arange(preprocSeries.shape[0])
            nonnanChannels = np.setdiff1d(AllChannels,nanChannels)
            print(f' There are {len(nonnanChannels)} channels included in the analysis')
            
            
            pFDRThresh = 0.05
            
            
            #################### Initialize series map to save out stat maps across bootstraps ####################
            temp_seriesMapPath = task_bold_paths[0]
            temp_seriesMap = nib.load(temp_seriesMapPath).get_fdata()
            temp_seriesMap[:,:] = np.nan
            print(f' Series map includes {temp_seriesMap.shape} vertices')
        
            temp_statsMapPath = f'{templateDir}/temp_statsMap.dscalar.nii'
            temp_statsMap = nib.load(temp_statsMapPath).get_fdata()
            # temp_statsMap = temp_seriesMap[np.newaxis,0,:]
            temp_statsMap[:,:] = np.nan
            print(f' Stats map includes {temp_statsMap.shape} vertices')
            print(f' Stats map includes {len(temp_statsMap[0])} vertices')
        
            #################### Select condition-specific frequency of interest to examine ####################
            foix = fois.copy()
            
            #################### Loop over frequencies of interest and save out train/test data metric maps ####################
        
            print(f"=================================Started: sub-{sub_id} for condition:{condString} =================================")
            
            t0 = time.time() # initialize timer to time each iteration
            # Get representative timecourse for each channel by averaging data across runs
            if nanChannels.size > 0:
                tempSeries = np.nanmean(np.delete(preprocSeries,nanChannels,axis=0), axis = 2)
            else:
                tempSeries = np.nanmean(preprocSeries, axis = 2)
            
            print(f"=================================Started: ses-{ses_id} for condition:{condString} =================================")
        
            
            # Fit GLM to each channel's timeseries
            channelModelFit_Fstat, channelModelFit_pFDR, channelModelFit_Amplitude, channelModelFit_Phase = fitChannelsGLM(tempSeries,Fs,fois,foi_nuisance)
            channelModelFit = stats.zscore(channelModelFit_Fstat, axis = 0)
                
    
                ############################################### Session metrics #################################################  
            
            for foiIdx, foi in enumerate(fois):
    
                tempStatsFMap_foi = temp_statsMap.copy()
                print(f'Session {condString} F-stat Map initialized: {tempStatsFMap_foi.shape}')
                tempStatspFDRMap_foi = temp_statsMap.copy()
                print(f'Session {condString} FDR-corrected p-value Map initialized: {tempStatspFDRMap_foi.shape}')
                tempStatsBOLDAmplitudeMap_foi = temp_statsMap.copy()
                print(f'Session {condString} BOLD amplitude Map initialized: {tempStatsBOLDAmplitudeMap_foi.shape}')
                tempStatsBOLDPhaseMap_foi = temp_statsMap.copy()
                print(f'Session {condString} BOLD phase Map initialized: {tempStatsBOLDPhaseMap_foi.shape}')
                tempStatsBOLDPhaseSecondsMap_foi = temp_statsMap.copy()
                print(f'Session {condString} BOLD phase delay Map initialized: {tempStatsBOLDPhaseSecondsMap_foi.shape}')
                tempStatsZMap_foi = temp_statsMap.copy()
                print(f'Session {condString} Z-score Map initialized: {tempStatsZMap_foi.shape}')
                tempStatsFourierZMap_foi = temp_statsMap.copy()
                print(f'Session {condString} Fourier Z-score Map initialized: {tempStatsZMap_foi.shape}')
    
    
                
                ############################################### Fstat map ################################################# 
                tempStatsFMap_foi[0,nonnanChannels] = channelModelFit_Fstat[:,foiIdx]
                base_img = nib.load(temp_statsMapPath)
                new_img = tempStatsFMap_foi
                new_img_filename = f'sub-{sub_id}_task-{condString}_ses-{str(sesIdx+1).zfill(2)}_frequency-{foi}_averageFstat.dscalar.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving average F-stat map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
    
    
                ############################################### p-value map #################################################                 
                tempStatspFDRMap_foi[0,nonnanChannels] = channelModelFit_pFDR[:,foiIdx]
                base_img = nib.load(temp_statsMapPath)
                new_img = tempStatspFDRMap_foi
                new_img_filename = f'sub-{sub_id}_task-{condString}_ses-{str(sesIdx+1).zfill(2)}_frequency-{foi}_averagepFDR.dscalar.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving average FDR-corrected p-value map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
    
                
                ############################################### BOLD amplitude map #################################################                 
                tempStatsBOLDAmplitudeMap_foi[0,nonnanChannels] = channelModelFit_Amplitude[:,foiIdx]
                base_img = nib.load(temp_statsMapPath)
                new_img = tempStatsBOLDAmplitudeMap_foi
                new_img_filename = f'sub-{sub_id}_task-{condString}_ses-{str(sesIdx+1).zfill(2)}_frequency-{foi}_averageAmplitudeBOLD.dscalar.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving average BOLD amplitude map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
    
                
                ############################################### BOLD phase map (in radians) #################################################                 
                tempStatsBOLDPhaseMap_foi[0,nonnanChannels] = channelModelFit_Phase[:,foiIdx]
                base_img = nib.load(temp_statsMapPath)
                new_img = tempStatsBOLDPhaseMap_foi
                new_img_filename = f'sub-{sub_id}_task-{condString}_ses-{str(sesIdx+1).zfill(2)}_frequency-{foi}_averagePhaseRadBOLD.dscalar.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving average BOLD phase map (in radians): {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
    
                
                ############################################### z-score map #################################################                
                tempStatsZMap_foi[0,nonnanChannels] = channelModelFit[:,foiIdx]
                base_img = nib.load(temp_statsMapPath)
                new_img = tempStatsZMap_foi
                new_img_filename = f'sub-{sub_id}_task-{condString}_ses-{str(sesIdx+1).zfill(2)}_frequency-{foi}_zscore.dscalar.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving z-scored Fstat map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename))          
    
    
                ############################################### Fourier z-score map #################################################    
                if len(fois) > 1:
                    _, channelFourierFit = getSimFourierSNR(tempSeries,Fs,foi,fois[fois != foi])   
                else:
                    _, channelFourierFit = getFourierSNR(tempSeries,Fs,fois[0])
                    
                tempStatsZMap_foi[0,nonnanChannels] = channelFourierFit
                base_img = nib.load(temp_statsMapPath)
                new_img = tempStatsZMap_foi
                new_img_filename = f'sub-{sub_id}_task-{condString}_ses-{str(sesIdx+1).zfill(2)}_frequency-{foi}_FourierZscore.dscalar.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving z-scored Fstat map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename))      
    
                ##############################################################################                    
    
                
                ############################################### BOLD phase delay map (in seconds) ################################################# 
                # get phase delay map in seconds from stimulus phase
                channelPhases = np.mod(channelModelFit_Phase[:,foiIdx] + (np.pi/2),2*np.pi)
    
                
                tempStatsBOLDPhaseSecondsMap_foi[0,nonnanChannels] = (channelPhases/(2*np.pi))/foi                
                base_img = nib.load(temp_statsMapPath)
                new_img = tempStatsBOLDPhaseSecondsMap_foi
                new_img_filename = f'sub-{sub_id}_task-{condString}_ses-{str(sesIdx+1).zfill(2)}_frequency-{foi}_averagePhaseDelayBOLD.dscalar.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving average BOLD phase delay  map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename))
                
    
                # time for one iteration
                t1 = time.time()
                print(f"=========================Ended: time lapsed = {t1-t0} seconds=========================")
            
            # plt.close('all')
        del preprocSeries
    
    
    














    
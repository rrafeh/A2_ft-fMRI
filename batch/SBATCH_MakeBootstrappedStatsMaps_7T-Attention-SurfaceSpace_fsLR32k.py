#### This script generates bootstrapped (fractional overlap, F-statistic, amplitude, phase etc.) metric maps for further analyses (Project ft-fMRI: A1).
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



#### Organize subject pre-processed 3T attention data from the oscprep workflow into 3D (channels x timepoints x task-run) arrays for further analysis
# Set the project root directory (where all scripts and analysis data are located)
projectDir = '/opt/app_test'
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




sub_id = '010'


derivativesDir = f'{projectDir}/outputs/fastfmri' # where to store outputs
outputDir = f'{projectDir}/outputs/sub-{sub_id}/normalized_bootstrap'
outputDir = Path(outputDir)
if not outputDir.exists():
    outputDir.mkdir(parents=True)

print(outputDir)

for condString in condLabels:

        #################### Aggregate sorted trial data paths ####################
        task_bold_paths = sorted(glob.glob(f'{derivativesDir}/sub-{sub_id}_ses-*_task-{condString}*_desc-denoised_bold.dtseries.nii'))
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
        
        #################### Generate train-test splits ####################
        X = np.ones([preprocSeries.shape[2]])
        n_cv = 500
        rs = ShuffleSplit(n_splits=n_cv, test_size=.5, random_state=0)
        rs.get_n_splits(X)
        
        pFDRThresh = 0.05
        
        
        #################### Initialize series map to save out stat maps across bootstraps ####################
        temp_seriesMapPath = task_bold_paths[0]
        temp_seriesMap = nib.load(temp_seriesMapPath).get_fdata()[:n_cv,:]
        temp_seriesMap[:,:] = np.nan
        print(f' Series map includes {temp_seriesMap.shape} vertices')
        
        temp_statsMapPath = f'{templateDir}/temp_statsMap.dscalar.nii'
        temp_statsMap = nib.load(temp_statsMapPath).get_fdata()
        # temp_statsMap = temp_seriesMap[np.newaxis,0,:]
        temp_statsMap[:,:] = np.nan
        print(f' Stats map includes {temp_statsMap.shape} vertices')
        print(f' Stats map includes {len(temp_statsMap[0])} vertices')
        
        ## Initialize arrays to store resampled maps (training set)
        bootstrapped_tempStatsFMap_foi_train = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsFMap_foi_train = np.repeat(bootstrapped_tempStatsFMap_foi_train[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'Train: resampled {condString} F-stat Map initialized: {bootstrapped_tempStatsFMap_foi_train.shape}')
        
        bootstrapped_tempStatspFDRMap_foi_train = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatspFDRMap_foi_train = np.repeat(bootstrapped_tempStatspFDRMap_foi_train[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'Train: resampled {condString} FDR-corrected p-value Map initialized: {bootstrapped_tempStatspFDRMap_foi_train.shape}')
        
        bootstrapped_tempStatsBOLDAmplitudeMap_foi_train = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsBOLDAmplitudeMap_foi_train = np.repeat(bootstrapped_tempStatsBOLDAmplitudeMap_foi_train[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'Train: resampled  {condString} BOLD amplitude Map initialized: {bootstrapped_tempStatsBOLDAmplitudeMap_foi_train.shape}')
        
        bootstrapped_tempStatsBOLDPhaseMap_foi_train = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsBOLDPhaseMap_foi_train = np.repeat(bootstrapped_tempStatsBOLDPhaseMap_foi_train[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'Train: resampled {condString} BOLD phase Map initialized: {bootstrapped_tempStatsBOLDPhaseMap_foi_train.shape}')
        
        bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_train = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_train = np.repeat(bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_train[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'Train: resampled {condString} BOLD phase delay Map initialized: {bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_train.shape}')
        
        bootstrapped_tempStatsZMap_foi_train = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsZMap_foi_train = np.repeat(bootstrapped_tempStatsZMap_foi_train[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'Train: resampled {condString} Z-score Map initialized: {bootstrapped_tempStatsZMap_foi_train.shape}')
        
        bootstrapped_tempStatsFourierZMap_foi_train = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsFourierZMap_foi_train = np.repeat(bootstrapped_tempStatsFourierZMap_foi_train[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'Train: resampled {condString} Fourier Z-score Map initialized: {bootstrapped_tempStatsZMap_foi_train.shape}')
        
        ## Initialize arrays to store resampled maps (test set)
        bootstrapped_tempStatsFMap_foi_test = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsFMap_foi_test = np.repeat(bootstrapped_tempStatsFMap_foi_test[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'test: resampled {condString} F-stat Map initialized: {bootstrapped_tempStatsFMap_foi_test.shape}')
        
        bootstrapped_tempStatspFDRMap_foi_test = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatspFDRMap_foi_test = np.repeat(bootstrapped_tempStatspFDRMap_foi_test[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'test: resampled {condString} FDR-corrected p-value Map initialized: {bootstrapped_tempStatspFDRMap_foi_test.shape}')
        
        bootstrapped_tempStatsBOLDAmplitudeMap_foi_test = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsBOLDAmplitudeMap_foi_test = np.repeat(bootstrapped_tempStatsBOLDAmplitudeMap_foi_test[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'test: resampled  {condString} BOLD amplitude Map initialized: {bootstrapped_tempStatsBOLDAmplitudeMap_foi_test.shape}')
        
        bootstrapped_tempStatsBOLDPhaseMap_foi_test = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsBOLDPhaseMap_foi_test = np.repeat(bootstrapped_tempStatsBOLDPhaseMap_foi_test[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'test: resampled {condString} BOLD phase Map initialized: {bootstrapped_tempStatsBOLDPhaseMap_foi_test.shape}')
        
        bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_test = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_test = np.repeat(bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_test[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'test: resampled {condString} BOLD phase delay Map initialized: {bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_test.shape}')
        
        bootstrapped_tempStatsZMap_foi_test = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsZMap_foi_test = np.repeat(bootstrapped_tempStatsZMap_foi_test[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'test: resampled {condString} Z-score Map initialized: {bootstrapped_tempStatsZMap_foi_test.shape}')
        
        bootstrapped_tempStatsFourierZMap_foi_test = np.repeat(temp_statsMap[:,:,np.newaxis], n_cv, axis=2)
        bootstrapped_tempStatsFourierZMap_foi_test = np.repeat(bootstrapped_tempStatsFourierZMap_foi_test[:,:,:,np.newaxis], len(fois), axis = 3)
        print(f'test: resampled {condString} Fourier Z-score Map initialized: {bootstrapped_tempStatsZMap_foi_test.shape}')
        
        
        #################### Select condition-specific frequency of interest to examine ####################

        foix = fois.copy()
        
        
        #################### Loop over frequencies of interest and save out train/test data metric maps ####################

                    
        for i, (train_index, test_index) in enumerate(rs.split(X)):
            print(f"=================================Started: Fold {i+1} of {n_cv} for condition:{condString} =================================")
            print(f"  Train: index={train_index}")
            print(f"  Test: index={test_index}")
            t0 = time.time() # initialize timer to time each iteration
            # Get representative timecourse for each channel by averaging data across runs
            if nanChannels.size > 0:
                tempSeries_train = np.nanmean(np.delete(preprocSeries[:,:,train_index],nanChannels,axis=0),axis=2)
                tempSeries_test = np.nanmean(np.delete(preprocSeries[:,:,test_index],nanChannels,axis=0),axis=2)
            else:
                tempSeries_train = np.nanmean(preprocSeries[:,:,train_index],axis=2)
                tempSeries_test = np.nanmean(preprocSeries[:,:,test_index],axis=2)
    
            
            # Fit GLM to each channel's timeseries
            channelModelFit_Fstat, channelModelFit_pFDR, channelModelFit_Amplitude, channelModelFit_Phase = fitChannelsGLM(tempSeries_train,Fs,fois,foi_nuisance)
            channelModelFit = stats.zscore(channelModelFit_Fstat, axis = 0)
            
            bootstrapped_tempStatsFMap_foi_train[0,nonnanChannels,i,:] = channelModelFit_Fstat
            bootstrapped_tempStatspFDRMap_foi_train[0,nonnanChannels,i,:] = channelModelFit_pFDR
            bootstrapped_tempStatsBOLDAmplitudeMap_foi_train[0,nonnanChannels,i,:] = channelModelFit_Amplitude
            bootstrapped_tempStatsBOLDPhaseMap_foi_train[0,nonnanChannels,i,:] = channelModelFit_Phase
            bootstrapped_tempStatsZMap_foi_train[0,nonnanChannels,i,:] = channelModelFit
    
            tempStatsFractionalOverlapMap_foi_train = np.zeros([bootstrapped_tempStatspFDRMap_foi_train.shape[0],bootstrapped_tempStatspFDRMap_foi_train.shape[1], len(fois)])

            for foiIdx, foi in enumerate(fois):
                for vIdx in np.arange(bootstrapped_tempStatspFDRMap_foi_train.shape[1]):
                    tempStatsFractionalOverlapMap_foi_train[0,vIdx,foiIdx] = (bootstrapped_tempStatspFDRMap_foi_train[0,vIdx,:,foiIdx]<pFDRThresh).sum()/bootstrapped_tempStatspFDRMap_foi_train.shape[2]
    
                channelPhases = np.mod(channelModelFit_Phase[:,foiIdx] + (np.pi/2),2*np.pi)
                # get phase delay map in seconds from stimulus phase
                bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_train[0,nonnanChannels,i,foiIdx] = (channelPhases/(2*np.pi))/foi        
        

            if len(fois) > 1:
                for foiIdx, foi in enumerate(fois):
                    _, channelFourierFit = getSimFourierSNR(tempSeries_train,Fs,foi,fois[fois != foi],5)   
                    bootstrapped_tempStatsFourierZMap_foi_train[0,nonnanChannels,i,foiIdx] = channelFourierFit        
            else:
                _, channelFourierFit = getFourierSNR(tempSeries_train,Fs,fois[0],5)
                bootstrapped_tempStatsFourierZMap_foi_train[0,nonnanChannels,i,0] = channelFourierFit

            
            ############################################### Test Set #################################################
    
            # Get representative timecourse for each channel 
            tempSeries_test = np.nanmean(np.delete(preprocSeries[:,:,test_index],nanChannels,axis=0),axis=2)
        
            # Fit GLM to each channel's timeseries
            channelModelFit_Fstat, channelModelFit_pFDR, channelModelFit_Amplitude, channelModelFit_Phase = fitChannelsGLM(tempSeries_test,Fs,fois,foi_nuisance)
            channelModelFit = stats.zscore(channelModelFit_Fstat)

            bootstrapped_tempStatsFMap_foi_test[0,nonnanChannels,i,:] = channelModelFit_Fstat
            bootstrapped_tempStatspFDRMap_foi_test[0,nonnanChannels,i,:] = channelModelFit_pFDR
            bootstrapped_tempStatsBOLDAmplitudeMap_foi_test[0,nonnanChannels,i,:] = channelModelFit_Amplitude
            bootstrapped_tempStatsBOLDPhaseMap_foi_test[0,nonnanChannels,i,:] = channelModelFit_Phase
            bootstrapped_tempStatsZMap_foi_test[0,nonnanChannels,i,:] = channelModelFit
    
            tempStatsFractionalOverlapMap_foi_test = np.zeros([bootstrapped_tempStatspFDRMap_foi_test.shape[0],bootstrapped_tempStatspFDRMap_foi_test.shape[1], len(fois)])

            for foiIdx, foi in enumerate(fois):
                for vIdx in np.arange(bootstrapped_tempStatspFDRMap_foi_test.shape[1]):
                    tempStatsFractionalOverlapMap_foi_test[0,vIdx,foiIdx] = (bootstrapped_tempStatspFDRMap_foi_test[0,vIdx,:,foiIdx]<pFDRThresh).sum()/bootstrapped_tempStatspFDRMap_foi_test.shape[2]
    
                channelPhases = np.mod(channelModelFit_Phase[:,foiIdx]  + (np.pi/2),2*np.pi)
                # get phase delay map in seconds from stimulus phase
                bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_test[0,nonnanChannels,i,foiIdx] = (channelPhases/(2*np.pi))/foi        
        

            if len(fois) > 1:
                for foiIdx, foi in enumerate(fois):
                    _, channelFourierFit = getSimFourierSNR(tempSeries_test,Fs,foi,fois[fois != foi],10)   
                    bootstrapped_tempStatsFourierZMap_foi_test[0,nonnanChannels,i,foiIdx] = channelFourierFit        
            else:
                _, channelFourierFit = getFourierSNR(tempSeries_test,Fs,fois[0],10)
                bootstrapped_tempStatsFourierZMap_foi_test[0,nonnanChannels,i,0] = channelFourierFit     
    
    
            # time for one iteration of cv-scheme
            t1 = time.time()
            print(f"=========================Ended: Fold {i+1} of {n_cv} - time lapsed = {t1-t0} seconds=========================")

        for foiIdx, foi in enumerate(fois):
        
            ############################################### Training Set #################################################
            if n_cv > 1:
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsFMap_foi_train,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_Fstat_nTrain-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving F-stat map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatspFDRMap_foi_train,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_pFDR_nTrain-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving FDR-corrected p-value map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsBOLDAmplitudeMap_foi_train,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_AmplitudeBOLD_nTrain-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving BOLD amplitude map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsBOLDPhaseMap_foi_train,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_PhaseRadBOLD_nTrain-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving BOLD phase map (in radians): {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_train,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_PhaseDelayBOLD_nTrain-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving BOLD phase delay map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
        
            
            
            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsFMap_foi_train[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageFstat_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average F-stat map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatspFDRMap_foi_train[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averagepFDR_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average FDR-corrected p-value map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsBOLDAmplitudeMap_foi_train[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageAmplitudeBOLD_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average BOLD amplitude map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = stats.circmean(bootstrapped_tempStatsBOLDPhaseMap_foi_train[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averagePhaseRadBOLD_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average BOLD phase map (in radians): {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = stats.circmean(bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_train[:,:,:,foiIdx], axis=2, high = 1/foi)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averagePhaseDelayBOLD_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average BOLD phase delay  map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = tempStatsFractionalOverlapMap_foi_train[:,:,foiIdx]
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_FractionalOverlap_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving Fracitonal Overlap of p-FDR map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        

            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsZMap_foi_train[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageZscore_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average Z-score map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 


            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsFourierZMap_foi_train[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageFourierZscore_nTrain-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average Fourier Z-score map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename))


            
            ############################################### Test Set #################################################

            if n_cv > 1:
                
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsFMap_foi_test,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_Fstat_nTest-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving F-stat map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatspFDRMap_foi_test,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_pFDR_nTest-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving FDR-corrected p-value map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsBOLDAmplitudeMap_foi_test,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_AmplitudeBOLD_nTest-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving BOLD amplitude map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsBOLDPhaseMap_foi_test,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_PhaseRadBOLD_nTest-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving BOLD phase map (in radians): {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
            
                base_img = nib.load(temp_seriesMapPath)
                new_img = np.squeeze(np.swapaxes(bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_test,0,2))[:,:,foiIdx]
                new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_PhaseDelayBOLD_nTest-{n_cv}.dtseries.nii'
                
                merged_img = nib.Cifti2Image(new_img, header=base_img.header)
                merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
                print(f'saving BOLD phase delay map: {new_img_filename}')
                nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
        
            
            
            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsFMap_foi_test[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageFstat_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average F-stat map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatspFDRMap_foi_test[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averagepFDR_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average FDR-corrected p-value map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsBOLDAmplitudeMap_foi_test[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageAmplitudeBOLD_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average BOLD amplitude map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = stats.circmean(bootstrapped_tempStatsBOLDPhaseMap_foi_test[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averagePhaseRadBOLD_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average BOLD phase map (in radians): {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = stats.circmean(bootstrapped_tempStatsBOLDPhaseSecondsMap_foi_test[:,:,:,foiIdx], axis=2, high = 1/foi)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averagePhaseDelayBOLD_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average BOLD phase delay  map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
        
            base_img = nib.load(temp_statsMapPath)
            new_img = tempStatsFractionalOverlapMap_foi_test[:,:,foiIdx]
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_FractionalOverlap_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving Fracitonal Overlap of p-FDR map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 


            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsZMap_foi_test[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageZscore_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average Z-score map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 


            base_img = nib.load(temp_statsMapPath)
            new_img = np.nanmean(bootstrapped_tempStatsFourierZMap_foi_test[:,:,:,foiIdx], axis=2)
            new_img_filename = f'sub-{sub_id}_task-{condString}_frequency-{foi}_averageFourierZscore_nTest-{n_cv}.dscalar.nii'
            
            merged_img = nib.Cifti2Image(new_img, header=base_img.header)
            merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
            print(f'saving average Fourier Z-score map: {new_img_filename}')
            nib.save(merged_img, os.path.join(outputDir , new_img_filename))
        
            
            # plt.close('all')
        del preprocSeries

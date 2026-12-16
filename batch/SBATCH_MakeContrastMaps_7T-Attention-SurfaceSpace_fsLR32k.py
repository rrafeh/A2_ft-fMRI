#### This script uses single run metric maps to contrast different conditions (Project ft-fMRI: A1).
#### This uses a permutation test to determine significance of contrast
# Author: Reebal Rafeh (03-2024). Do not reuse or redistribute without express permission

#### Organize subject pre-processed 7T attention data from the oscprep workflow into 3D (channels x timepoints x task-run) arrays for further analysis
# Set the project root directory (where all scripts and analysis data are located)
projectDir = '/mnt/d/A1'


#### Get paths
from pathlib import Path
import sys
import os
import time
import math
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
# Get paths to folder containing design matrix, first level analysis modules
sys.path.insert(0, f'{projectDir}')
# Get paths to folder containing design matrix, first level analysis modules
sys.path.insert(0, f'{projectDir}/scripts')
import glob

derivativesDir = f'{projectDir}/outputs/run-level' # where to store outputs

sub_id = '017'
contrastStr = 'AmplitudeBOLD'

foi1 = 0.125
foi2 = 0.2
foix = 0.075

AttendBoth_FmapPaths_foi1 = glob.glob(f'{derivativesDir}/run-level/sub-{sub_id}_task-AttendInF1F2Q*frequency-{foi1}*{contrastStr}.dscalar.nii')

AttendF1_FmapPaths_foi1 = glob.glob(f'{derivativesDir}/run-level/sub-{sub_id}_task-AttendInF1Q*frequency-{foi1}*{contrastStr}.dscalar.nii')

AttendF2_FmapPaths_foi1 = glob.glob(f'{derivativesDir}/run-level/sub-{sub_id}_task-AttendInF2Q*frequency-{foi1}*{contrastStr}.dscalar.nii')

# Print some condition paths to ensure that the correct files are sorted 
    
print('==================== Attend-Both condition paths ====================')
for i,_p in enumerate(AttendBoth_FmapPaths_foi1):
    '\n\n'
    print(i+1, _p)

print('==================== Attend-F1 condition paths ====================')
for i,_p in enumerate(AttendF1_FmapPaths_foi1):
    '\n\n'
    print(i+1, _p)

print('==================== Attend-F2 condition paths ====================')
for i,_p in enumerate(AttendF2_FmapPaths_foi1):
    '\n\n'
    print(i+1, _p)

AttendBoth_FmapPaths_foi2 = glob.glob(f'{derivativesDir}/sub-{sub_id}_task-AttendInF1F2Q*frequency-{foi2}*{contrastStr}.dscalar.nii')

AttendF1_FmapPaths_foi2 = glob.glob(f'{derivativesDir}/sub-{sub_id}_task-AttendInF1Q*frequency-{foi2}*{contrastStr}.dscalar.nii')

AttendF2_FmapPaths_foi2 = glob.glob(f'{derivativesDir}/sub-{sub_id}_task-AttendInF2Q*frequency-{foi2}*{contrastStr}.dscalar.nii')


print('==================== Attend-Both condition paths ====================')
for i,_p in enumerate(AttendBoth_FmapPaths_foi2):
    '\n\n'
    print(i+1, _p)

print('==================== Attend-F1 condition paths ====================')
for i,_p in enumerate(AttendF1_FmapPaths_foi2):
    '\n\n'
    print(i+1, _p)

print('==================== Attend-F2 condition paths ====================')
for i,_p in enumerate(AttendF2_FmapPaths_foi2):
    '\n\n'
    print(i+1, _p)


AttendBoth_FmapPaths_foix = glob.glob(f'{derivativesDir}/sub-{sub_id}_task-AttendInF1F2Q*frequency-{foix}*{contrastStr}.dscalar.nii')

AttendF1_FmapPaths_foix = glob.glob(f'{derivativesDir}/sub-{sub_id}_task-AttendInF1Q*frequency-{foix}*{contrastStr}.dscalar.nii')

AttendF2_FmapPaths_foix = glob.glob(f'{derivativesDir}/sub-{sub_id}_task-AttendInF2Q*frequency-{foix}*{contrastStr}.dscalar.nii')

# Print some condition paths to ensure that the correct files are sorted 
print('==================== Attend-Both condition paths ====================')
for i,_p in enumerate(AttendBoth_FmapPaths_foix):
    '\n\n'
    print(i+1, _p)

print('==================== Attend-F1 condition paths ====================')
for i,_p in enumerate(AttendF1_FmapPaths_foix):
    '\n\n'
    print(i+1, _p)

print('==================== Attend-F2 condition paths ====================')
for i,_p in enumerate(AttendF2_FmapPaths_foix):
    '\n\n'
    print(i+1, _p)



# Create function to generate 3D (channel x timepoints x run) array for thresholded GM ribbon channels
def cat_dscalar_data(dscalar_paths, first = True):
    for runIdx, dscalar_path in enumerate(dscalar_paths):
        print(f"Processing EPI run: {runIdx+1}")
        # On first loop iteration, generate 2D array with added dimension
        _dscalar_data_2d_cat = nib.load(dscalar_path).get_fdata()[:,:,np.newaxis]

        # Truncate data 
        print(f"Processing: {dscalar_path}")

        if first:   
            dscalar_data_2d_cat = _dscalar_data_2d_cat
            first = False

        # On every future iteration, append 2D array to added dimension    
        else:
            dscalar_data_2d_cat = np.concatenate(
                (
                    dscalar_data_2d_cat,
                    _dscalar_data_2d_cat
                ),
                axis=2
            )

        print(dscalar_data_2d_cat.shape)
    return dscalar_data_2d_cat


AttendBothFmaps_foi1 = cat_dscalar_data(AttendBoth_FmapPaths_foi1)
AttendF1Fmaps_foi1 = cat_dscalar_data(AttendF1_FmapPaths_foi1)
AttendF2Fmaps_foi1 = cat_dscalar_data(AttendF2_FmapPaths_foi1)

AttendBothFmaps_foi2 = cat_dscalar_data(AttendBoth_FmapPaths_foi2)
AttendF1Fmaps_foi2 = cat_dscalar_data(AttendF1_FmapPaths_foi2)
AttendF2Fmaps_foi2 = cat_dscalar_data(AttendF2_FmapPaths_foi2)

AttendBothFmaps_foix = cat_dscalar_data(AttendBoth_FmapPaths_foix)
AttendF1Fmaps_foix = cat_dscalar_data(AttendF1_FmapPaths_foix)
AttendF2Fmaps_foix = cat_dscalar_data(AttendF2_FmapPaths_foix)


print(f"Total number of Attend-Both condition runs at {foi1} Hz: {AttendBothFmaps_foi1.shape[2]}")
print(f"Total number of Attend-F1 condition runs at {foi1} Hz: {AttendF1Fmaps_foi1.shape[2]}")
print(f"Total number of Attend-F2 condition runs at {foi1} Hz: {AttendF2Fmaps_foi1.shape[2]}")

print(f"Total number of Attend-Both condition runs at {foi2} Hz: {AttendBothFmaps_foi2.shape[2]}")
print(f"Total number of Attend-F1 condition runs at {foi2} Hz: {AttendF1Fmaps_foi2.shape[2]}")
print(f"Total number of Attend-F2 condition runs at {foi2} Hz: {AttendF2Fmaps_foi2.shape[2]}")

print(f"Total number of Attend-Both condition runs at {foix} Hz: {AttendBothFmaps_foix.shape[2]}")
print(f"Total number of Attend-F1 condition runs at {foix} Hz: {AttendF1Fmaps_foix.shape[2]}")
print(f"Total number of Attend-F2 condition runs at {foix} Hz: {AttendF2Fmaps_foix.shape[2]}")


### Initialize data pre-processing and analysis procedures
# polySplineDetrend : de-trending
# highPassFilter: high-pass filtering
# resampleTrend : resampling
# percentSignalChangeTimeSeries : signal normalization
# plot_mean_and_sem: data visualization (mean and standard error)
# fitChannelsGLM: channel selection by fitting a GLM constructed using sinuosoidal basis functions
# getFFTPower : power spectral density estimation using FFT
# collapseChannelTimeseries : examine periodic components at a given frequency
# signalPhaseCoherence : quantify signal periodicity using phase coherence measure
# phaseShiftSignal : shift the phase of a signal by a given period (in radians)
# phaseAlignSignal : align signal to a given phase angle (in radians)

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

# Control variables
TR = 0.25 # acquisition repitition time (in seconds)
Fs = 1/TR # sampling rate (in Hz)
foi1 = .125 # first frequency of interest (in Hz)
foi2 = .2 # second frequency of interest (in Hz)
foix = .075 # interaction/intermodulation frequency (in Hz)

# Restriction of analysis period
stimulationPeriod = 180 # duration of stimulus protocol (in seconds)
trimTime = 0 # time at the beginning of each run that is truncated or excluded from analyses (in seconds)

# Restriction of channels for analysis
zLocalizerThreshold = 3 # z-score threshold for channel selection for further analyses

# Initialize imputer to imputate missing values (interpolate NaNs in timeseries)
imputer = SimpleImputer()

# Signal resampling rate (if opted) to facilitate the examination of periodic components
resampleRate = 4 # resample rate of signal to facilitate stimulus-locked averaging (in Hz)
reFs = resampleRate




#### Generate Contrast maps of t-values at each frequency (compare F-statistic across runs contrasted between conditions)
# 1. Initialize F-stat maps across runs for each condition
# 2. Initialize (and save out) preliminary contrast (t-value) between compared conditions
# 3. Aggreagte data across conditions, shuffle, and randomly select condition data 
# 4. Calculate contrast between shuffled condition data
# 5. Repeat steps 3 and 4 'n' times, where n is the number of permutations in the test
# 6. Find order of t-value calculated in initial contrast in permutation distribution (order/n is the p-value)
# 7. Save out p-value map for contrast following from permutation testing

#### Initialize a stats-map (loaded from fast fMRI toolbox ouptuts) to write F-stat maps onto


# Get temporary stats map
temp_statsMapPath = f"{projectDir}/opt/app_test/template/temp_statsMap.dscalar.nii"
temp_statsMap = nib.load(temp_statsMapPath).get_fdata()
print(f' Stats map includes {temp_statsMap.shape} vertices')

# Initialize directory to write maps to
outputDir = f'{projectDir}/opt/app_test/outputs/ContrastMaps/ofMRI_A7T/sub-{sub_id}/{contrastStr}'
outputDir = Path(outputDir)
if not outputDir.exists():
    outputDir.mkdir(parents=True)

print(outputDir)

#### Generate randomized splits for permutation testing


# Generate train and test splits for each iteration
from sklearn.model_selection import ShuffleSplit
import time
# aggregated number of runs
# X = np.ones([32]) #np.ones([AttendAwayFmaps_foi1.shape[2] + AttendBothFmaps_foi1.shape[2]])
n_cv = 1000 # number of splits for the data

fois = [.125,.2]

def generateConditionContrastsFOI_Ttest(condA, condB, condALabel, condBLabel,
                                        foi, temp_statsMap, outputDir):
    """
    perform univariate contrast between 2 conditions at a frequency of interest across vertices and write out contrast map
    
    Args:
        condA : first condition included in univariate test (np array with format 1 x number of vertices x number of observations: ideal for writing out maps)
        condA : second condition included in univariate test (np array with format 1 x number of vertices x number of observations)
        condALabel : a string describing the task in the first condition (used for writing out contrast in filename)
        condBLabel : a string describing the task in the second condition (used for writing out contrast in filename)
        foi : frequency of interest at which contrast is performed
        temp_statsMap: an initialized statistic map for writing data onto (can load any dscalar image using the nibabel library).
                        A numpy array in the format 1 x number of vertices
        outputDir : a string containing the directory structure to which contrast map is written out to 
    Return :
        t_orig : a np array with format 1 x number of vertices x 1 containing T-statistic for each vertex
    """        
    t_orig, _ = stats.ttest_rel(a=condA, b=condB, axis=2, nan_policy='omit', alternative='two-sided', keepdims=True)
    t_map = np.squeeze(t_orig,axis=2)

    base_img = nib.load(temp_statsMapPath)
    new_img = t_map
    new_img_filename = f'sub-{sub_id}_contrast-{condALabel}X{condBLabel}_frequency-{foi}_t-value.dscalar.nii'
    
    merged_img = nib.Cifti2Image(new_img, header=base_img.header)
    merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
    print(f'saving t-stat map: {new_img_filename}')
    nib.save(merged_img, os.path.join(outputDir , new_img_filename))  

    return t_orig


def generateConditionContrastsFOI_permuted_pvalue(condA, condB, condALabel, condBLabel, t_orig, 
                                                  foi, temp_statsMap, outputDir, n_cv):

    """
    perform permutation tests using shuffled aggregated data from 2 conditions to find significance of univariate contrast
    statistic (T-statistic) in original contrast
    
    Args:
        condA : first condition included in univariate test (np array with format 1 x number of vertices x number of observations: ideal for writing out maps)
        condA : second condition included in univariate test (np array with format 1 x number of vertices x number of observations)
        condALabel : a string describing the task in the first condition (used for writing out contrast in filename)
        condBLabel : a string describing the task in the second condition (used for writing out contrast in filename)
        t_orig : a np array with format 1 x number of vertices x 1 containing T-statistic from original contrast for each vertex
        foi : frequency of interest at which contrast is performed
        temp_statsMap: an initialized statistic map for writing data onto (can load any dscalar image using the nibabel library).
                        A numpy array in the format 1 x number of vertices
        outputDir : a string containing the directory structure to which contrast map is written out to 
        n_cv : number of folds during permutation test
    """        
    print(f"Started: {n_cv} permutations")
    t0 = time.time() # initialize timer to determine duration of permuation test
    # aggregate condition data to shuffle and randomly select runs for each condition for permutation testing
    aggregatedData_Conditions = np.concatenate((condA,condB), axis=2)
    
    X = np.ones([aggregatedData_Conditions.shape[2]])
    rs = ShuffleSplit(n_splits=n_cv, test_size=.5, random_state=0)
    rs.get_n_splits(X)

    first = True
    # Begin permutations by carrying out t-tests between the shuffled data for each vertex
    for i, (train_index, test_index) in enumerate(rs.split(X)):
        print(f"=================================Started: Fold {i+1} of {n_cv}=================================")
        t_perm0 = time.time()
        print(f"  {condALabel} shuffled: index={train_index}")
        print(f"  {condBLabel} shuffled: index={test_index}")
    
        t_shuffled, _ = stats.ttest_rel(a=aggregatedData_Conditions[:,:,train_index], 
                               b=aggregatedData_Conditions[:,:,test_index], axis=2, 
                               nan_policy='omit', alternative='two-sided', keepdims=True)
        
        if first:   
            t_permute = t_shuffled
            first = False
    
        # On every future iteration, append 2D array to added dimension    
        else:
            t_permute = np.concatenate((t_permute, t_shuffled), axis=2)
    
        print(t_permute.shape)
        t_perm1 = time.time()
        print(f"=================================Ended: Fold {i+1} of {n_cv} - time lapsed = {(t_perm1-t_perm0)} seconds =================================")
        
    # Sort t-values from permutation tests and locate position of original (unshuffled) contrast t-value in permutation distribution   
    sorted_t_permute = np.sort(t_permute, axis=2)
    for vertexIdx in np.arange(sorted_t_permute.shape[1]):
        vertex_DistLoc = np.searchsorted(sorted_t_permute[0,vertexIdx,:], t_orig[0,vertexIdx,0])
        # p-value calculated as position of t-stat in permutation distribution divided by the number of permutations
        vertex_pVal = (n_cv+1-vertex_DistLoc)/n_cv
        # Save out p-value in a temporary stats map for writing out
        temp_statsMap[0,vertexIdx] = vertex_pVal


        
    # Write out stats map
    base_img = nib.load(temp_statsMapPath)
    new_img = temp_statsMap
    new_img_filename = f'sub-{sub_id}_contrast-{condALabel}X{condBLabel}_frequency-{foi}_p-value_{n_cv}-permutations.dscalar.nii'
    
    merged_img = nib.Cifti2Image(new_img, header=base_img.header)
    merged_img.header.matrix[0].number_of_series_points = new_img.shape[0]
    print(f'saving p-stat map: {new_img_filename}')
    nib.save(merged_img, os.path.join(outputDir , new_img_filename)) 
    
    t1 = time.time()
    print(f"Ended: {n_cv} permutations - time lapsed = {(t1-t0)/60} minutes")


#### Create contrast (t-value) maps for the Attend-F1 vs. Attend-F2 condition
###### Aggregate and shuffle data to generate permutations of t-statistic and calculate p-value


# foi 1
t_orig = generateConditionContrastsFOI_Ttest(AttendF1Fmaps_foi1, AttendF2Fmaps_foi1, "AttendInF1Q1", "AttendInF2Q1",foi1, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF1Fmaps_foi1, AttendF2Fmaps_foi1, "AttendInF1Q1", "AttendInF2Q1", t_orig, 
                                                  foi1, temp_statsMap, outputDir, n_cv)

# foi 2
t_orig = generateConditionContrastsFOI_Ttest(AttendF1Fmaps_foi2, AttendF2Fmaps_foi2, "AttendInF1Q1", "AttendInF2Q1",foi2, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF1Fmaps_foi2, AttendF2Fmaps_foi2, "AttendInF1Q1", "AttendInF2Q1", t_orig, 
                                                  foi2, temp_statsMap, outputDir, n_cv)

# foi x
t_orig = generateConditionContrastsFOI_Ttest(AttendF1Fmaps_foix, AttendF2Fmaps_foix, "AttendInF1Q1", "AttendInF2Q1",foix, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF1Fmaps_foix, AttendF2Fmaps_foix, "AttendInF1Q1", "AttendInF2Q1", t_orig, 
                                                  foix, temp_statsMap, outputDir, n_cv)

#### Create contrast (t-value) maps for the Attend-F1 vs. Attend-Both condition
###### Aggregate and shuffle data to generate permutations of t-statistic and calculate p-value


# foi 1
t_orig = generateConditionContrastsFOI_Ttest(AttendF1Fmaps_foi1, AttendBothFmaps_foi1, "AttendInF1Q1", "AttendInF1F2Q1",foi1, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF1Fmaps_foi1, AttendBothFmaps_foi1, "AttendInF1Q1", "AttendInF1F2Q1", t_orig, 
                                                  foi1, temp_statsMap, outputDir, n_cv)

# foi 2
t_orig = generateConditionContrastsFOI_Ttest(AttendF1Fmaps_foi2, AttendBothFmaps_foi2, "AttendInF1Q1", "AttendInF1F2Q1",foi2, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF1Fmaps_foi2, AttendBothFmaps_foi2, "AttendInF1Q1", "AttendInF1F2Q1", t_orig, 
                                                  foi2, temp_statsMap, outputDir, n_cv)

# foi x
t_orig = generateConditionContrastsFOI_Ttest(AttendF1Fmaps_foix, AttendBothFmaps_foix, "AttendInF1Q1", "AttendInF1F2Q1",foix, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF1Fmaps_foix, AttendBothFmaps_foix, "AttendInF1Q1", "AttendInF1F2Q1", t_orig, 
                                                  foix, temp_statsMap, outputDir, n_cv)



#### Create contrast (t-value) maps for the Attend-F2 vs. Attend-F1 condition
###### Aggregate and shuffle data to generate permutations of t-statistic and calculate p-value



# foi 1
t_orig = generateConditionContrastsFOI_Ttest(AttendF2Fmaps_foi1, AttendF1Fmaps_foi1, "AttendInF2Q1", "AttendInF1Q1",foi1, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF2Fmaps_foi1, AttendF1Fmaps_foi1, "AttendInF2Q1", "AttendInF1Q1", t_orig, 
                                                  foi1, temp_statsMap, outputDir, n_cv)

# foi 2
t_orig = generateConditionContrastsFOI_Ttest(AttendF2Fmaps_foi2, AttendF1Fmaps_foi2, "AttendInF2Q1", "AttendInF1Q1",foi2, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF2Fmaps_foi2, AttendF1Fmaps_foi2, "AttendInF2Q1", "AttendInF1Q1", t_orig, 
                                                  foi2, temp_statsMap, outputDir, n_cv)

# foi x
t_orig = generateConditionContrastsFOI_Ttest(AttendF2Fmaps_foix, AttendF1Fmaps_foix, "AttendInF2Q1", "AttendInF1Q1",foix, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF2Fmaps_foix, AttendF1Fmaps_foix, "AttendInF2Q1", "AttendInF1Q1", t_orig, 
                                                  foix, temp_statsMap, outputDir, n_cv)


#### Create contrast (t-value) maps for the Attend-F2 vs. Attend-Both condition
###### Aggregate and shuffle data to generate permutations of t-statistic and calculate p-value


# foi 1
t_orig = generateConditionContrastsFOI_Ttest(AttendF2Fmaps_foi1, AttendBothFmaps_foi1, "AttendInF2Q1", "AttendInF1F2Q1",foi1, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF2Fmaps_foi1, AttendBothFmaps_foi1, "AttendInF2Q1", "AttendInF1F2Q1", t_orig, 
                                                  foi1, temp_statsMap, outputDir, n_cv)

# foi 2
t_orig = generateConditionContrastsFOI_Ttest(AttendF2Fmaps_foi2, AttendBothFmaps_foi2, "AttendInF2Q1", "AttendInF1F2Q1",foi2, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF2Fmaps_foi2, AttendBothFmaps_foi2, "AttendInF2Q1", "AttendInF1F2Q1", t_orig, 
                                                  foi2, temp_statsMap, outputDir, n_cv)

# foi x
t_orig = generateConditionContrastsFOI_Ttest(AttendF2Fmaps_foix, AttendBothFmaps_foix, "AttendInF2Q1", "AttendInF1F2Q1",foix, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendF2Fmaps_foix, AttendBothFmaps_foix, "AttendInF2Q1", "AttendInF1F2Q1", t_orig, 
                                                  foi2, temp_statsMap, outputDir, n_cv)


#### Create contrast (t-value) maps for the Attend-Both vs. Attend-F1 condition
###### Aggregate and shuffle data to generate permutations of t-statistic and calculate p-value



# foi 1
t_orig = generateConditionContrastsFOI_Ttest(AttendBothFmaps_foi1, AttendF1Fmaps_foi1, "AttendInF1F2Q1", "AttendInF1Q1",foi1, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendBothFmaps_foi1, AttendF1Fmaps_foi1, "AttendInF1F2Q1", "AttendInF1Q1", t_orig, 
                                                  foi1, temp_statsMap, outputDir, n_cv)




# foi 2
t_orig = generateConditionContrastsFOI_Ttest(AttendBothFmaps_foi2, AttendF1Fmaps_foi2, "AttendInF1F2Q1", "AttendInF1Q1",foi2, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendBothFmaps_foi2, AttendF1Fmaps_foi2, "AttendInF1F2Q1", "AttendInF1Q1", t_orig, 
                                                  foi2, temp_statsMap, outputDir, n_cv)

# foi x
t_orig = generateConditionContrastsFOI_Ttest(AttendBothFmaps_foix, AttendF1Fmaps_foix, "AttendInF1F2Q1", "AttendInF1Q1",foix, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendBothFmaps_foix, AttendF1Fmaps_foix, "AttendInF1F2Q1", "AttendInF1Q1", t_orig, 
                                                  foix, temp_statsMap, outputDir, n_cv)

#### Create contrast (t-value) maps for the Attend-Both vs. Attend-F2 condition
###### Aggregate and shuffle data to generate permutations of t-statistic and calculate p-value


# foi 1
t_orig = generateConditionContrastsFOI_Ttest(AttendBothFmaps_foi1, AttendF2Fmaps_foi1, "AttendInF1F2Q1", "AttendInF2Q1",foi1, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendBothFmaps_foi1, AttendF2Fmaps_foi1, "AttendInF1F2Q1", "AttendInF2Q1", t_orig, 
                                                  foi1, temp_statsMap, outputDir, n_cv)

# foi 2
t_orig = generateConditionContrastsFOI_Ttest(AttendBothFmaps_foi2, AttendF2Fmaps_foi2, "AttendInF1F2Q1", "AttendInF2Q1",foi2, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendBothFmaps_foi2, AttendF2Fmaps_foi2, "AttendInF1F2Q1", "AttendInF2Q1", t_orig, 
                                                  foi2, temp_statsMap, outputDir, n_cv)

# foi x
t_orig = generateConditionContrastsFOI_Ttest(AttendBothFmaps_foix, AttendF2Fmaps_foix, "AttendInF1F2Q1", "AttendInF2Q1",foix, temp_statsMap, outputDir)

generateConditionContrastsFOI_permuted_pvalue(AttendBothFmaps_foix, AttendF2Fmaps_foix, "AttendInF1F2Q1", "AttendInF2Q1", t_orig, 
                                                  foix, temp_statsMap, outputDir, n_cv)




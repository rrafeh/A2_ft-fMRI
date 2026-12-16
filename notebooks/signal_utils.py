### Initialize data pre-processing and analysis procedures
# polySplineDetrend : de-trending
# highPassFilter: high-pass filtering
# resampleTrend : resampling
# percentSignalChangeTimeSeries : signal normalization
# getFFTPower : power spectral density estimation using FFT
# collapseChannelTimeseries : examine periodic components at a given frequency
# signalPhaseCoherence : quantify signal periodicity using phase coherence measure
# phaseShiftSignal : shift the phase of a signal by a given period (in radians)
# phaseAlignSignal : align signal to a given phase angle (in radians)
# Set the project root directory (where all scripts and analysis data are located)
import math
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
import numpy as np


def polySplineDetrend(signalTimeseries, Fs, interval, trend = 2, plotSummary = False):
    """
    perform polynomial de-trending of timeseries by fitting splines at regular intervals
    
    Args:
        signalTimeseries : numpy array of signal
        Fs : sampling rate of signal (in Hz)
        interval : intervals at which to detect and remove trends from data (in seconds)
        trend : order of trend (1 = linear, 2 = quadratic, 3 = cubic). Default is quadratic
        plotSummary : plot summary of original, fitted, and detrended signals. 
    Return :
        detrendedData : numpy array of signal after detrending
        trendFit : trend that is removed from the data
    """    
    # initialize arrays to store processed data   
    detrendedData = np.zeros(len(signalTimeseries))
    trendFit = np.zeros(len(signalTimeseries))
   
    # initialize time vector
    t = np.arange(0,len(signalTimeseries)/Fs,1/Fs)
    # initialize break-point vector (intervals at which to remove trends)
    bp = np.arange(0,len(signalTimeseries),int(np.round(Fs*interval)))    
    
    for i in np.arange(len(bp)):
        if i == len(bp) - 1:  # if arrived at last break-point, find trend until the end of the timeseries
            t_temp = t[bp[i]:]
            X = np.reshape(t_temp, (len(t_temp), 1))
            Y = signalTimeseries[bp[i]:]

        else:
            t_temp = t[bp[i]:bp[i+1]]
            X = np.reshape(t_temp, (len(t_temp), 1))
            Y = signalTimeseries[bp[i]:bp[i+1]]

        pf = PolynomialFeatures(degree = trend)
        polyFit = pf.fit_transform(X)

        detrendMdl = LinearRegression()
        detrendMdl.fit(polyFit, Y)
        trendp = detrendMdl.predict(polyFit)


        if i == len(bp) - 1:
            trendFit[bp[i]:] = trendp
            detrendedData[bp[i]:] = signalTimeseries[bp[i]:] - trendp
        else:
            trendFit[bp[i]:bp[i+1]] = trendp
            detrendedData[bp[i]:bp[i+1]] = signalTimeseries[bp[i]:bp[i+1]] - trendp
            
    if plotSummary:
        fig = plt.figure(figsize=(8,6))
        plt.subplot(211)
        plt.plot(t, signalTimeseries, linewidth=1)
        plt.plot(t, trendFit, linewidth=2)
        plt.legend(['data', 'fitted polynomial trend'])
        plt.xlabel('time [s]')
        plt.ylabel('amplitude [a.u.]')
        plt.title('Original Fitted Signal')
        plt.subplot(212)
        plt.plot(t, detrendedData, linewidth=1)
        plt.xlabel('time [s]')
        plt.ylabel('amplitude [a.u.]')
        plt.title('Detrended Signal')
        fig.tight_layout()
        plt.show()
            
            
    return detrendedData


def highPassFilter(signalTimeseries, Fs, cutoffFrequency, plotSummary = False):
    """
    create a 4th order Butterworth filter to highpass filter the data
    
    Args:
        signalTimeseries : numpy array of signal
        Fs : sampling rate of signal (in Hz)
        cutoffFrequency : frequency at which to filter below
        plotSummary : plot summary of original and high-pass filtered signals. 
    Return :
        highPassedData : numpy array of high-pass filtered signal
    """   
    
    # initialize time vector
    t = np.arange(0,len(signalTimeseries)/Fs,1/Fs)
    
    # create filter
    sos = signal.butter(4, Wn = cutoffFrequency, btype = 'highpass', fs = Fs, output='sos')
    highPassedData = signal.sosfiltfilt(sos, signalTimeseries)
    
    if plotSummary:
        fig = plt.figure(figsize=(8,6))
        plt.subplot(211)
        plt.plot(t, signalTimeseries, linewidth = 1)
        plt.xlabel('time [s]')
        plt.ylabel('amplitude [a.u.]')
        plt.title('Original Signal')
        plt.subplot(212)
        plt.plot(t, highPassedData, linewidth=1)
        plt.ylabel('amplitude [a.u.]')
        plt.title('Original Signal')
        plt.title(f'High-pass Filtered Signal at: {cutoffFrequency} Hz')
        fig.tight_layout()
        plt.show()
    
    return highPassedData


def resampleTrend(signalTimeseries, Fs, resampleRate, plotSummary = False):
    """
    resample data (up-sample or down-sample) at specific rate
    
    Args:
        signalTimeseries : numpy array of signal
        Fs : sampling rate of signal (in Hz)
        resampleRate : frequency at which to resample data
        plotSummary : plot summary of original and resampled signals. 
    Return :
        resampledData : numpy array of resampled signal
        resampleRate : new sampling frequency (in Hz)
    """  
     
    # initialize time vector
    t = np.arange(0,len(signalTimeseries)/Fs,1/Fs)
    # create resample signal
    resampledData = signal.resample(signalTimeseries, int(np.round((len(signalTimeseries)/Fs)*resampleRate)))
    
    if plotSummary:
        fig = plt.figure(figsize=(8,6))
        plt.subplot(211)
        plt.plot(signalTimeseries, linewidth = 1)
        plt.xlabel('time [samples]')
        plt.ylabel('amplitude [a.u.]')
        plt.title(f'Original Signal at: {Fs} Hz')
        plt.subplot(212)
        plt.plot(resampledData, linewidth=1)
        plt.xlabel('time [samples]')
        plt.ylabel('amplitude [a.u.]')
        plt.title(f'Resampled Signal at: {resampleRate} Hz')
        fig.tight_layout()
        plt.show()
    
    return resampledData, resampleRate 


def percentSignalChangeTimeSeries(signalTimeseries, Fs, signalPeriod):
    """
    convert timeseries data to percent signal change from a baseline
    
    Args:
        signalTimeseries: numpy array of signal 
        Fs : sampling rate of signal (in Hz)
        signalPeriod : duration of signal of interest 
        (baseline estimated as mean activity during the second half of this signalPeriod)
    Return :
        percentSignalTimeseries : numpy array of signal converted to % 
    """    
        
    tempSignalTimeseries =  signalTimeseries
    baselineSignalTimeseries = np.nanmean(tempSignalTimeseries)
    percentSignalTimeseries = ((tempSignalTimeseries - baselineSignalTimeseries)/baselineSignalTimeseries) * 100
    
    return percentSignalTimeseries


    
def getFFTPower(RunTimeseries,Fs,foi,plotSummary = False):
    """
    get the Fast Fourier Transform power spectrum, resolved frequencies, 
    and power spectral density at a frequency of interest for a signal
    
    Args:
        RunTimeseries: numpy array of signal
        Fs : sampling rate of signal (in Hz)
        foi : frequency of interest (in Hz)
    Return :
        Pspectrum : the Fast Fourier Transform power spectrum for the input signal
        foiPSD : the power spectral density (in dB/Hz) at a frequency of interest
        fFFT : vector of resolved frequencies
    """       
    t = np.arange(0,len(RunTimeseries)/Fs,1/Fs)
    SDPpositive = fft(RunTimeseries)
    Pspectrum = 10*np.log10((2.0/(len(t)*Fs)) * np.abs(SDPpositive[0:len(t)//2])**2)
    Pspectrum = (2.0/len(t)) * np.abs(SDPpositive[0:len(t)//2])
    fFFT = fftfreq(len(t), 1/Fs)[:len(t)//2]
    if plotSummary:
        fig = plt.figure(figsize=(3,1))
        plt.plot(fFFT, Pspectrum)
        plt.xlabel('frequency [Hz]')
        plt.ylabel('power spectral density [dB/Hz]')
        plt.axvline(foi,color="black", linestyle="--", linewidth=1)
        plt.xlim(0,0.4)
        plt.title('PSD of timeseries data')
        plt.show()
    
    foiIdx = round(2*foi*len(fFFT)/Fs) # get frequency index from spectrum 
    foiPSD = Pspectrum[foiIdx]
    # print('Signal PSD at',fFFT[foiIdx],'Hz is', Pspectrum[foiIdx] ,'dB/Hz')
    return Pspectrum, foiPSD, fFFT

def getFourierSNR(RunTimeseries,Fs,foi,freq_adjacent = 5):
    """
    get the Fast Fourier Transform power spectrum, resolved frequencies, 
    and power spectral density at a frequency of interest for a signal
    
    Args:
        RunTimeseries: numpy array of signal (in format measurements x timepoints)
        Fs : sampling rate of signal (in Hz)
        foi : frequency of interest (in Hz)
        freq_adjacent : number of resolved adjacent frequencies, on each side of the foi, used to calculate the SNR and Z-score
    Return :
        fourierSNR : SNR at foi
        fourierZscore : Z-score calculated as the difference between PSD at foi and adjacent frequencies,
                        divided by the standard deviation across adjacent freqeuncies (see Laurent et al., 2023)
    """       
    t = np.arange(0,RunTimeseries.shape[1]/Fs,1/Fs)
    SDPpositive = fft(RunTimeseries)
    Pspectrum = (2.0/len(t)) * np.abs(SDPpositive[:,0:len(t)//2])
    fFFT = fftfreq(len(t), 1/Fs)[:len(t)//2]
    
    foiIdx = round(2*foi*len(fFFT)/Fs) # get frequency index from spectrum 
    foiPSD = Pspectrum[:,foiIdx]
    foiAdjPSD = []
    for f_adjacent in range(freq_adjacent):
        foiAdjPSD.append(Pspectrum[:, foiIdx+f_adjacent+1])
        foiAdjPSD.append(Pspectrum[:,foiIdx-f_adjacent-1])
    fourierSNR = foiPSD / np.nanmean(np.array(foiAdjPSD), axis = 0)
    fourierZscore = (foiPSD - np.nanmean(np.array(foiAdjPSD), axis = 0))/np.nanstd(np.array(foiAdjPSD), axis = 0)

    return fourierSNR, fourierZscore



def collapseChannelTimeseries(RunTimeSeries,Fs,collapsePeriod,plotSummary = False):
    """
    divide the signal into periodic components and examine 
    the mean activity within a predetermined period
    
    Args:
        RunTimeseries: numpy array of signal
        Fs : sampling rate of signal (in Hz)
        collapsePeriod : the period into which to divide the signal (in seconds)
    Return :
        channelPeriods : numpy array of signal periods (in the format of periods x signal)
    """         
    
    channelPeriods = np.zeros((int(np.floor(len(RunTimeSeries)/(Fs*collapsePeriod))),int(np.round(Fs*collapsePeriod))))
    channelPeriods[0][:] = RunTimeSeries[0:int(np.round(Fs*collapsePeriod))]
    periodIdx = 1
    while len(RunTimeSeries[int(periodIdx*np.round(Fs*collapsePeriod)):]) >= np.round(Fs*collapsePeriod):
        channelPeriods[periodIdx][:] = RunTimeSeries[int(periodIdx*np.round(Fs*collapsePeriod)):int(((periodIdx+1)*np.round(Fs*collapsePeriod)))]
        periodIdx += 1
    if plotSummary:
        t = np.arange(0,channelPeriods.shape[1]/Fs,1/Fs)
        fig = plt.figure(figsize=(3,1))
        plt.plot(t,np.nanmean(channelPeriods,0))
        plt.xlabel('time [s]')
        plt.ylabel('amplitude [a.u.]')
        plt.title('Collapsed timeseries period')
        plt.show() 

    return channelPeriods


def signalPhaseCoherence(signalTimeseries, Fs, foi):
    """
    calculate signal phase coherence at a frequency of interest
    
    Args:
        signalTimeseries : numpy array of signal (in format measurements x timepoints)
        Fs : sampling rate of signal
        foi : frequency of interest at which to examine coherence
    Return :
        phaseCoherence : phase coherence value across measurements (value between 0 and 1)
        anglesFoi : estimated phase angles across measurements at frequency of interest
    """    
    # get parameters of input data
    nMeasures = np.shape(signalTimeseries)[0]
    nSamples = np.shape(signalTimeseries)[1]
    nSecs = nSamples / Fs

    # calculate FFT for each measurement (spect is freq x measurements)
    spect = np.fft.fft(signalTimeseries, axis=1)
    
    # normalise by amplitude
    spect = spect / abs(spect)
    
    # find spectrum values for frequency bin of interest
    freqRes = 1 / nSecs;
    foibin = round(foi / freqRes + 1) - 1
    spectFoi = spect[:,foibin]
    
    # find individual phase angles per measurement at frequency of interest
    anglesFoi = np.arctan2(spectFoi.imag, spectFoi.real)
    
    # phase coherence is root mean square of the sums of the cosines and sines of the angles
    phaseCoherence = np.sqrt((np.sum(np.cos(anglesFoi)))**2 + (np.sum(np.sin(anglesFoi)))**2) / np.shape(anglesFoi)[0]
     
    return phaseCoherence, anglesFoi


def phaseShiftSignal(signalTimeseries,Fs,phaseShift,refPhase):
    """
    de-construct, phase shift a signal by a pre-determined phase (in radians), and reconstruct the phase-shifted signal
    
    Args:
        signalTimeseries : numpy array of signal
        Fs : sampling rate of signal
        phaseShift : the phase (in radians) by which the signal is shifted
        refPhase: reference phase to align the phase-shifted signal to
    Return :
        newSignal : the phase-shifted signal
    """   
    
    t = np.arange(0,len(signalTimeseries)/Fs,1/Fs)
    ## Fourier transform of real valued signal
    signalFFT = np.fft.rfft(signalTimeseries)
    
    # resolved frequencies
    fFFT = fftfreq(len(t), 1/Fs)[:len(t)//2]
    fFFT = np.append(0,fFFT)
    ## get phases of resolved frequencies
    signalPhase = np.angle(signalFFT)

    newSignalFFT = np.zeros(fFFT.shape)

    ## phase shift the signal + phaseShift degrees (in radians)
    newSignalFFT = signalFFT * cmath.rect( 1.,  phaseShift + refPhase )
    
    ## reverse Fourier transform
    newSignal = np.fft.irfft(newSignalFFT)
    
    return newSignal


def phaseAlignSignal(signalTimeseries,Fs,foi,phaseAlign):
    """
    de-construct, phase align a frequency component to a pre-determined phase (in radians), and reconstruct the phase-aligned signal
    
    Args:
        signalTimeseries : numpy array of signal
        Fs : sampling rate of signal
        foi: frequency whose phase is of interest
        phaseAlign : the phase (in radians) to which the signal is aligned to
    Return :
        newSignal : the phase-aligned signal
    """       
       
    t = np.arange(0,len(signalTimeseries)/Fs,1/Fs)
    fFFT = fftfreq(len(t), 1/Fs)[:len(t)//2]
    foiIdx = round(2*foi*len(fFFT)/Fs) # get frequency index from spectrum     

    ## Fourier transform of real valued signal
    signalFFT = np.fft.rfft(signalTimeseries)

    ## get phase
    signalPhase = np.angle(signalFFT[foiIdx])

    # Assign phase delay to align signal to phase alignment value (in radians)
    phaseDelay = (phaseAlign-signalPhase);
    
    ## phase shift the signal +90 degrees
    newSignalFFT = signalFFT * cmath.rect( 1.,phaseDelay )

    ## reverse Fourier transform
    newSignal = np.fft.irfft(newSignalFFT)
    
    return newSignal


def getHarmonics(fundamentalFrequency, numHarmonics = 1):
    """
    Calculates the harmonics and sub-harmonics of a given fundamental frequency.

    Args:
        fundamentalFrequency (float): The base frequency in Hz.
        numHarmonics (int): The number of harmonics to generate (including the fundamental).

    Return:
        list: A list containing the fundamental frequency's (sub)-harmonics.
    """
    harmonics = []

    for i in range(2, numHarmonics + 2):
        harmonics.append(fundamentalFrequency * i)
        harmonics.append(fundamentalFrequency / i)
        
    return harmonics


def getSimFourierSNR(RunTimeseries,Fs,foi,foi_nuisance,freq_adjacent = 5):
    """
    get the Fast Fourier Transform power spectrum, resolved frequencies, 
    and power spectral density at a frequency of interest for a signal
    
    Args:
        RunTimeseries: numpy array of signal in the format channels x timepoints
        Fs : sampling rate of signal (in Hz)
        foi : frequency of interest (in Hz)
        foi_nuisance: foi to exclude for SNR calculation (e.g. simultaneously presented frequency)
        freq_adjacent : number of resolved adjacent frequencies, on each side of the foi, used to calculate the SNR and Z-score
    Return :
        fourierSNR : SNR at foi
        fourierZscore : Z-score calculated as the difference between PSD at foi and adjacent frequencies,
                        divided by the standard deviation across adjacent freqeuncies (see Laurent et al., 2023)
    """       
    t = np.arange(0,RunTimeseries.shape[1]/Fs,1/Fs)
    SDPpositive = fft(RunTimeseries)
    Pspectrum = (2.0/len(t)) * np.abs(SDPpositive[:,0:len(t)//2])
    fFFT = fftfreq(len(t), 1/Fs)[:len(t)//2]
    
    foiIdx = round(2*foi*len(fFFT)/Fs) # get frequency index from spectrum 
    foiPSD = Pspectrum[:,foiIdx]

    # for simultaneous nuisance frequency (and harmonics) to exclude from computation of SNR
    fois_base_nuisance = getHarmonics(foi)

    if isinstance(foi_nuisance, list):
        fois_nuisance = []
        for foi_n in foi_nuisance:
            fois_nuisance_n = getHarmonics(foi_n)
            fois_nuisance_n.append(foi_n)
            fois_nuisance = fois_nuisance + fois_nuisance_n
    else:
        fois_nuisance = getHarmonics(foi_nuisance)
        fois_nuisance.append(foi_nuisance)
    fois_nuisance = fois_base_nuisance + fois_nuisance
    
    foi_nuisanceIdx = []
    for foi in fois_nuisance:
        foi_nuisanceIdx.append(round(2*foi*len(fFFT)/Fs))
    
    foiAdjPSD = []
    
    for f_adjacent in range(freq_adjacent):
        fIdx_adjacent_plus = foiIdx+f_adjacent+1
        fIdx_adjacent_minus = foiIdx-f_adjacent-1
        if fIdx_adjacent_plus not in foi_nuisanceIdx:
            foiAdjPSD.append(Pspectrum[:,foiIdx+f_adjacent+1])
        if fIdx_adjacent_minus not in foi_nuisanceIdx:
            foiAdjPSD.append(Pspectrum[:,foiIdx-f_adjacent-1])
            
    fourierSNR = foiPSD / np.nanmean(np.array(foiAdjPSD), axis = 0)
    fourierZscore = (foiPSD - np.nanmean(np.array(foiAdjPSD), axis = 0))/np.nanstd(np.array(foiAdjPSD), axis = 0)

    return fourierSNR, fourierZscore


def getROIFFTPower(RunTimeseries,Fs,foi):
    """
    get the Fast Fourier Transform power spectrum, resolved frequencies, 
    and power spectral density at a frequency of interest for a signal
    
    Args:
        RunTimeseries: numpy array of signal
        Fs : sampling rate of signal (in Hz)
        foi : frequency of interest (in Hz)
    Return :
        Pspectrum : the Fast Fourier Transform power spectrum for the input signal
        foiPSD : the power spectral density (in dB/Hz) at a frequency of interest
        fFFT : vector of resolved frequencies
    """       
    t = np.arange(0,RunTimeseries.shape[1]/Fs,1/Fs)
    SDPpositive = fft(RunTimeseries)
    Pspectrum = (2.0/len(t)) * np.abs(SDPpositive[:,0:len(t)//2])
    fFFT = fftfreq(len(t), 1/Fs)[:len(t)//2]
    
    foiIdx = round(2*foi*len(fFFT)/Fs) # get frequency index from spectrum 
    foiPSD = Pspectrum[:,foiIdx]

    # print('Signal PSD at',fFFT[foiIdx],'Hz is', Pspectrum[foiIdx] ,'dB/Hz')
    return Pspectrum, foiPSD, fFFT


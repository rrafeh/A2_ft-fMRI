# Set the project root directory (where all scripts and analysis data are located)
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np


def plot_mean_and_sem(x_array,y_array, color, axis=0):
    """
    plot the mean with standard error as shaded region
    
    Args:
        x_array : numpy array of the x-axis to plot
        y_array : numpy array of the y-axis to plot (the standard error is estimated for the y values)
        color : color of the plot and shaded error region
        axis : the axis along which to calculate the standard error
    """   
    mean = y_array.mean(axis=axis)
    sem_plus = mean + np.nanstd(y_array, axis=axis)
    sem_minus = mean - np.nanstd(y_array, axis=axis)
    
    plt.fill_between(x_array, sem_plus, sem_minus, color = color, alpha=0.2)
    plt.plot(x_array,mean, color = color)
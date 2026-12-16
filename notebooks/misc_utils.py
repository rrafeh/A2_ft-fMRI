import numpy as np


def gaus2d(x = 0, y = 0, mx = 0, my = 0, s = 1, amplitude = 1):
    return amplitude * np.exp(-((x - mx)**2. / (2. * s**2.) + (y - my)**2. / (2. * s**2.)))


def diceCoeff(arr1, arr2, cluster = 1):
    dice = np.sum(arr2[arr1==cluster]==cluster)*2.0 / (np.sum(arr1[arr1==cluster]==cluster) + np.sum(arr2[arr2==cluster]==cluster))
    #print('Dice similarity score is {}'.format(dice))
    return dice



def reject_outliers(y):   # y is the data in a 1D numpy array
    n = 4  # std deviations
    mean = np.nanmean(y)
    sd = np.nanstd(y)
    final_list = y.copy()
    
    final_list[np.abs(y - mean) > n * sd] = np.nan
    return final_list

def removeOutliers(a, outlierConstant = 2):
    upper_quartile = np.percentile(a, 75)
    lower_quartile = np.percentile(a, 25)
    IQR = (upper_quartile - lower_quartile) * outlierConstant
    quartileSet = (lower_quartile - IQR, upper_quartile + IQR)
    resultList = []
    for y in a.tolist():
        if y >= quartileSet[0] and y <= quartileSet[1]:
            resultList.append(y)
        else:
            resultList.append(np.nan)
    return np.array(resultList)

def cohen_d(x,y):
    nx = x.shape[0]
    ny = y.shape[0]
    dof = nx + ny - 2
    return (np.nanmean(x) - np.nanmean(y)) / np.sqrt(((nx-1)*np.nanstd(x, ddof=1) ** 2 + (ny-1)*np.nanstd(y, ddof=1) ** 2) / dof)


def cohen_d_1d(x, y = 0):
    nx = x.shape[0]
    return (np.nanmean(x) - y) / np.nanstd(x, ddof=1)
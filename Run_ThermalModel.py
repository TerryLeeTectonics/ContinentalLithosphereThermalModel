# Terry Lee, 2026
# Dependent functions to run continental lithopshere thermal model
# Import packages
import numpy as np
from netCDF4 import Dataset
from tqdm import tqdm
from scipy.stats import chi2

# Function to make empty arrays to store results
# -- Input argument: array's shape
# -- Return: empty numpy arrays of Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, and With_or_withoutD95_mask
def ini_thermalmodel(shape):
    # Make empty arrays to store results
    Crustal_T = np.empty(shape, dtype = object)               # Make an empty 3D array for appending temperature
    Uncer_T = np.empty(shape, dtype = object)                 # Make an empty 3D array for appending temperature uncertainty
    Crustal_T_median = np.empty(shape, dtype = object)        # Make an empty 3D array for appending temperature weighted median
    Crustal_T_p5 = np.empty(shape, dtype = object)            # Make an empty 3D array for appending temperature weighted 5th percentile
    Crustal_T_p95 = np.empty(shape, dtype = object)           # Make an empty 3D array for appending temperature weighted 95th percentile
    NSS_model = np.full(shape, np.nan)                        # Make an empty array for appending effective sample size (NSS)
    goodfit_n_model = np.full(shape, np.nan)                  # Make an empty array for appending the number of inversion below the chi2 threshold
    dTdz = np.zeros(shape)                                    # Make an empty array for appending geothermal gradient
    dTdz_250_max = np.zeros(shape)                            # Make an empty array for appending peak geotherms below 250C
    T_20km = np.zeros(shape)                                  # Make an empty array for appending temperature at 25km depth
    Qs_model = np.zeros(shape)                                # Make an empty array for appending modeled surface heat flow
    Qc_model = np.zeros(shape)                                # Make an empty array for appending heat flow contributed from heat production
    Qm_model = np.zeros(shape)                                # Make an empty array for appending modeled mantle heat flow
    Qc_Qs = np.zeros(shape)                                   # Make an empty array to store Qc/Qs ratio
    H0_model = np.zeros(shape)                                # Make an empty array to store the modeled surface radiogenic heat production
    hr_model = np.zeros(shape)                                # Make an empty array to store the modeled radiogenic decay length scale
    k_model = np.zeros(shape)                                 # Make an empty array to store the modeled thermal conductivity
    With_or_withoutD95_mask = np.full(shape, np.nan)          # Make an empty array to store an array of how many temperature proxies was used

    # Return
    return Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask

# Function to make empty arrays to store parameters
# -- Input argument: Number of iteration (int), depth
# -- Return: empty numpy arrays of T_sim, L_array, hr_array, k_array, H0_array, qm_array, qs_array, and Hr_total_array
def make_empty_arr(Iteration, z):
    T_sim = np.full((Iteration, len(z)),np.nan)     # For temperature as a function of depth simulation results
    L_array = np.full(Iteration, np.nan)           # For likelihood results
    chi2_array = np.full(Iteration, np.nan)        # For Chi square results
    hr_array = np.zeros((Iteration))          # For e-folding distance results
    k_array = np.zeros((Iteration))           # For thermal conductivity results
    H0_array = np.zeros((Iteration))          # For radiogenic heat production rate at surface
    qm_array = np.zeros((Iteration))          # For mantle heat flux; W/m^2
    qs_array = np.zeros((Iteration))          # For surface heat flux; W/m^2
    Hr_total_array = np.zeros((Iteration))    # For heat flow from heat production; W/m^2

    # Return
    return T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array

# Function to make arrays to store temperature and depth and their uncertainty observation
# -- Input: Ts, Ts_uncer
# -- Return: Lists of T_obs, z_obs, T_obs_uncer, z_obs_uncer
def make_obs_arr(Ts, Ts_uncer):
    # Set two arrays for temperature and depth observations based on active datasets
    T_obs = [Ts]  # Surface temperature
    z_obs = [0]   # Surface depth
    T_obs_uncer = [Ts_uncer]
    z_obs_uncer = [0]

    # Return
    return T_obs, z_obs, T_obs_uncer, z_obs_uncer

# Function to append new temperature and depth observational values to 'obs' lists
# -- Input: Lists of T_obs, z_obs, T_obs_uncer, z_obs_uncer, and values of T, z, T_uncer, z_uncer
# -- Return: Lists of T_obs, z_obs, T_obs_uncer, z_obs_uncer
def append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, T, z, T_uncer, z_uncer):
    T_obs.append(T)
    z_obs.append(z)
    T_obs_uncer.append(T_uncer)
    z_obs_uncer.append(z_uncer)

    # Return
    return T_obs, z_obs, T_obs_uncer, z_obs_uncer

# Function to make the 'obs' lists to numpy arrays
# -- Input: Lists of T_obs, z_obs, T_obs_uncer, z_obs_uncer
# -- Return: Numpy arrays of T_obs, z_obs, T_obs_uncer, z_obs_uncer
def obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer):
    T_obs = np.array(T_obs)
    z_obs = np.array(z_obs)
    T_obs_uncer = np.array(T_obs_uncer)
    z_obs_uncer = np.array(z_obs_uncer)

    # Return
    return T_obs, z_obs, T_obs_uncer, z_obs_uncer

# Function to save final data as nan
# -- Input: Numpy arrays of i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model
# -- Return: Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model
def save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model):
    
    # Save result as NaN at each bin
    Crustal_T[i_y][i_x] = np.array([np.nan])
    Uncer_T[i_y][i_x] = np.array([np.nan])
    Crustal_T_median[i_y][i_x] = np.array([np.nan])       
    Crustal_T_p5[i_y][i_x] = np.array([np.nan])       
    Crustal_T_p95[i_y][i_x] = np.array([np.nan])       
    NSS_model[i_y][i_x] = np.nan                            
    goodfit_n_model[i_y][i_x] = np.nan                     

    # Return
    return Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model

# Function to save final data as nan
# -- Input: Numpy arrays of i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model
# -- Return: dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model
def save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model):
    
    # Save result as NaN at each bin                   
    dTdz[i_y][i_x] = np.nan 
    dTdz_250_max[i_y][i_x] = np.nan 
    T_20km[i_y][i_x] = np.nan
    Qs_model[i_y][i_x] = np.nan
    Qc_model[i_y][i_x] = np.nan

    # Return
    return dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model

# Function to save final data as nan
# -- Input: Numpy arrays of Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask
# -- Return: Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask
def save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask):
    
    # Save result as NaN at each bin                   
    Qm_model[i_y][i_x] = np.nan
    Qc_Qs[i_y][i_x] = np.nan
    H0_model[i_y][i_x] = np.nan
    hr_model[i_y][i_x] = np.nan
    k_model[i_y][i_x] = np.nan
    With_or_withoutD95_mask[i_y][i_x] = np.nan

    # Return
    return Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask

# Function to convert results that are 0 to nan
# -- Input: dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model
# -- Return: dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model
def zero2nan(dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model):

    dTdz = np.where(dTdz == 0, np.nan, dTdz)
    dTdz_250_max = np.where(dTdz_250_max == 0, np.nan, dTdz_250_max)
    T_20km = np.where(T_20km == 0, np.nan, T_20km)
    Qs_model = np.where(Qs_model == 0, np.nan, Qs_model)
    Qc_model = np.where(Qc_model == 0, np.nan, Qc_model)
    Qm_model = np.where(Qm_model == 0, np.nan, Qm_model)
    Qc_Qs = np.where(Qc_Qs == 0, np.nan, Qc_Qs)
    H0_model = np.where(H0_model == 0, np.nan, H0_model)
    hr_model = np.where(hr_model == 0, np.nan, hr_model)
    k_model = np.where(k_model == 0, np.nan, k_model)

    # Return
    return dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model

# Function to reorganize a 3D array
# -- Input: a 3D array
# -- Return: new 3D array, longitude dimension, latitude dimension, maximum depth
def store_3darr(arr3d):
    
    arr3d_shape = np.shape(arr3d)                                                          # Get shape of thermal model result
    lon_dim = arr3d_shape[1]                                                               # Get shape in x direction
    lat_dim = arr3d_shape[0]                                                               # Get shape in y direction
    max_z = max(len(profile) for row in arr3d for profile in row if profile is not None)   # Maximum length of depth direction

    # Create a new 3D array to store the model result
    padded_arr3d = np.full((lat_dim, lon_dim, max_z), np.nan, dtype = 'f4')         # Create an empty array of the model size and filled with NaN
    for i_y, row in enumerate(arr3d):                                               # Loop through thermal model result
        for i_x, profile in enumerate(row):
            if profile is not None:
                padded_arr3d[i_y, i_x, :len(profile)] = profile                     # Fill data for each profile

    # Return
    return padded_arr3d, lon_dim, lat_dim, max_z

# Function to conduct 2D heat diffusion in x and y dimension
# -- Input: new 3D array, minimum pixel size (°), diffusion time (myr), and maximum depth (km)
# -- Return: Diffused 3D temperature array
def diffusion_2d(padded_arr3d, minimum_pixel_size_deg, Diffusion_time, max_z):
    
    print('Start 2D lateral heat diffusion on the output results.')
    print('')
    padded_Crustal_T_diffuse = padded_arr3d.copy()
    dx = minimum_pixel_size_deg * 111 * 1000                          # degree to meter; dx = dy
    kappa = 10 ** -6                                                  # Thermal diffusivity; m^2 s^-1
    t_total = (Diffusion_time * (10 ** 6)) * 365.25 * 24 * 60 * 60    # Total diffusion time; Myr to second

    dt = (dx ** 2) / (4 * kappa)                                      # Time step; change of time
    nt = int(t_total / dt)                                            # Total number of time step

    # Loop through the depth
    for depth in tqdm(range(max_z)):
        valid_mask = ~np.isnan(padded_Crustal_T_diffuse[:, :, depth])         # Get a mask where pixel is not NaN
        for t_step in range(nt):                                              # Loop through the amount of diffusion finite time step
            for x in range(1, padded_Crustal_T_diffuse.shape[0] - 1):         # Loop through x dimension
                for y in range(1, padded_Crustal_T_diffuse.shape[1] - 1):     # Loop through y dimension
                    # Only compute for valid points
                    if valid_mask[x, y]:
                        # Find the valid neighbors
                        neighbors = []                                                    # Make an empty list to find neighboring temperature
                        if valid_mask[x + 1, y] == True:                                  # Check if right temperature pixel is valid
                            neighbors.append(padded_Crustal_T_diffuse[x + 1, y, depth])   # Get the temperature
                        if valid_mask[x - 1, y] == True:                                  # Check if left temperature pixel is valid
                            neighbors.append(padded_Crustal_T_diffuse[x - 1, y, depth])   # Get the temperature
                        if valid_mask[x, y + 1] == True:                                  # Check if above temperature pixel is valid
                            neighbors.append(padded_Crustal_T_diffuse[x, y + 1, depth])   # Get the temperature
                        if valid_mask[x, y - 1] == True:                                  # Check if the below temperature pixel is valid
                            neighbors.append(padded_Crustal_T_diffuse[x, y - 1, depth])   # Get the temperature

                        # If there are valid neighbors
                        if len(neighbors) == 4:
                            # Update the existing depth slice and update it with the diffused temperature at the next time step 
                            # Numerically model the 2D heat equation using finite central difference approximation
                            # See supplementary document for details
                            padded_Crustal_T_diffuse[x, y, depth] = padded_Crustal_T_diffuse[x, y, depth] + kappa * dt * \
                                                                    ((sum(neighbors) - (4 * padded_Crustal_T_diffuse[x, y, depth])) / (dx ** 2))

    # Return
    return padded_Crustal_T_diffuse

# Function to find the chi2 cutoff value for 95% confidence
# -- Input argument: T_obs
# -- Return: chi2_cutoff
def determine_chi2_cutoff(T_obs):
    # Determine chi2_cutoff
    dof = len(T_obs)
    chi2_cutoff = chi2.ppf(0.99, dof)  # original is 95%
    
    # Return
    return chi2_cutoff

# Function to find amount of good fit (Chi2<chi2_cutoff)
# -- Input argument: chi2_array, chi2_cutoff
# -- Return: good_fit
def Find_goodfit(chi2_array, chi2_cutoff):
    # Find minimun chi2 value
    chi2_min = np.nanmin(chi2_array)
    
    # Find amount of good fit
    good_fit = np.sum((np.isfinite(chi2_array) & (chi2_array <= chi2_cutoff)))

    # Return
    return good_fit

# Function to calculate likelihood weights
# -- Input argument: L_array
# -- Return: normalized_L
def get_normalized_L(L_array, n_simulations):
    ## Calculate normalized likelihood (weights)
    valid = np.isfinite(L_array) & (L_array > 0)
    normalized_L = np.full(n_simulations, np.nan)
    normalized_L[valid] = (L_array[valid] / np.sum(L_array[valid]))
    
    # Return
    return normalized_L, valid


# Function to calculate weighted percentile
# -- Input argument: T_sim, normalized_L, percentile
# -- Return: T_p
def weighted_percentile(T_sim, normalized_L, percentile):

    values = np.asarray(T_sim)
    weights = np.asarray(normalized_L)
    
    # Sort values from low to high
    sort_idx = np.argsort(T_sim)
    
    values_sorted = T_sim[sort_idx]
    weights_sorted = normalized_L[sort_idx]
    
    # Calculate cumulative weights
    cumulative_weights = np.cumsum(weights_sorted)
    
    # Normalize cumulative weights
    cumulative_weights /= cumulative_weights[-1]

    # Interpolate to find requested percentile
    return np.interp(percentile / 100, cumulative_weights, values_sorted)

# Function to calculate temperature output
# -- Input: T_sim, normalized_L, z, valid, 
# -- Return: T_mean, T_std, T_p5, T_p50, T_p95, NSS
def get_T_result(T_sim, normalized_L, z, valid):
    
    # Find the weighted mean and weighted standard deivation temperature
    T_mean = np.average(T_sim[valid], axis = 0, weights = normalized_L[valid])
    T_std = np.sqrt(np.average((T_sim[valid] - T_mean) ** 2, axis = 0, weights = normalized_L[valid]))

    ## Weighted temperature percentiles
    T_p5 = np.zeros(len(z))
    T_p50 = np.zeros(len(z))
    T_p95 = np.zeros(len(z))
    for j in range(len(z)):
        T_p5[j] = weighted_percentile(T_sim[:, j][valid],normalized_L[valid], 5)
        T_p50[j] = weighted_percentile(T_sim[:, j][valid],normalized_L[valid], 50)
        T_p95[j] = weighted_percentile(T_sim[:, j][valid],normalized_L[valid], 95)

    # Effective sample size
    NSS = 1 / np.sum(normalized_L[valid] ** 2)

    # Return
    return T_mean, T_std, T_p5, T_p50, T_p95, NSS

# Function to calculate weighted mean modeled thermal parameters
# -- Input: i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array
# -- Return: Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model
def get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model):
    
    # Calculate weighted mean thermal parameters
    Qs_model[i_y][i_x] = np.average(qs_array[valid], axis = 0, weights = normalized_L[valid]) * 1000        # mW m^2
    Qc_model[i_y][i_x] = np.average(Hr_total_array[valid], axis = 0, weights = normalized_L[valid]) * 1000  # mW m^2
    Qm_model[i_y][i_x] = np.average(qm_array[valid], axis = 0, weights = normalized_L[valid]) * 1000        # mW m^2
    Qc_Qs[i_y][i_x] = (np.average(Hr_total_array[valid], axis = 0, weights = normalized_L[valid]) * 1000) / (np.average(qs_array[valid], axis = 0, weights = normalized_L[valid]) * 1000)      # Dimensionless
    H0_model[i_y][i_x] = np.average(H0_array[valid], axis = 0, weights = normalized_L[valid]) * 1e6         # uW m^3
    hr_model[i_y][i_x] = np.average(hr_array[valid], axis = 0, weights = normalized_L[valid]) / 1000        # km
    k_model[i_y][i_x] = np.average(k_array[valid], axis = 0, weights = normalized_L[valid])                 # W/m/°C    

    # Return
    return Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model

# Function to save temperature result
# -- Input: i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km
# -- Return: dTdz, dTdz_250_max, T_20km
def save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km):
    
    # Calculate linear geothermal gradient
    T_pred = []
    for depth in z_obs:
        T_pred.append(T_mean[int(depth / 1000)])
    np.array(T_pred)
    Base_z_sim = z[-1] / 1000                          # Get Moho depth
    geotherm = (T_pred[-1] - T_pred[0]) / Base_z_sim   # Calculate linear geothermal gradient
    dTdz[i_y][i_x] = geotherm                          # Append geothermal gradient to corresponding location

    # Calculate peak geothermal gradient from 0 to 250C
    index = np.argmin(np.abs(T_mean - 250))                              # Find the index position closest to 250 °C
    T_250C = T_mean[0:index]                                             # Get the temperature from surface to 250 °C
    z_250C = np.arange(0, index, 1)                                      # Get the depth at 250 °C
    if len(T_250C) > 1:                                                  # If there's result
        dTdz_250_max[i_y][i_x] = np.max(np.gradient(T_250C, z_250C))     # Calculate the maximum dTdz

    # Get temperature at 20km depth
    if len(T_mean) >= 21:
        T_20km[i_y][i_x] = T_mean[20]
    else:
        T_20km[i_y][i_x] = np.nan
        
    # Return
    return dTdz, dTdz_250_max, T_20km

    
# Function to save temperature result
# -- Input: i_y, i_x, Crustal_T, Uncer_T, T_std, Crustal_T_median, T_p50
# -- Return: Crustal_T, Uncer_T, Crustal_T_median
def save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50):


    # Save weighted mean thermal profiles at each bin in a 3d array
    Crustal_T[i_y][i_x] = T_mean

    # Save uncertainty as weighted standard deviation at each bin in a 3d array
    Uncer_T[i_y][i_x] = T_std

    # Save temperature weighted median at each bin in an array
    Crustal_T_median[i_y][i_x] = T_p50

    # Return
    return Crustal_T, Uncer_T, Crustal_T_median

# Function to save temperature result
# -- Input: i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array
# -- Return: Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model
def save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, constraint_mask):

    # Save temperature weighted 5th and 95th percentile at each bin in an array
    Crustal_T_p5[i_y][i_x] = T_p5
    Crustal_T_p95[i_y][i_x] = T_p95

    # Save constraint mask (1 is with all constraints, 2 is with all constraints except one,
    #                       3 is with all constraints except two
    #                       4 is with only one constrain
    With_or_withoutD95_mask[i_y][i_x] = constraint_mask

    # Return
    return Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask

# Function to save temperature result
# -- Input: i_y, i_x, NSS_model, NSS, goodfit_n_model, goodfit
# -- Return: NSS_model, goodfit_n_model
def save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, goodfit):

    # Save NSS and the amount of goodfit
    NSS_model[i_y][i_x] = NSS
    goodfit_n_model[i_y][i_x] = goodfit

    # Return
    return NSS_model, goodfit_n_model

# Function to run the Monte Carlo forward-model fitting for one pixel; fully vectorized over 'Iteration'
# -- Input argument: Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range, z, z_obs, T_obs,
#                     T_obs_uncer, Qs, Qs_cutoff, Iteration, LAB_depth (only used if Run_LAB)
# -- Return: T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array
def run_mc_fit_vectorized(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                           z, z_obs, T_obs, T_obs_uncer, Qs, Qs_cutoff, Iteration, LAB_depth = 0):

    # Draw all random thermal parameters at once (vectorized version of rand_thermalparameter)
    T0 = np.random.uniform(T0_range[0], T0_range[1], Iteration)      # Surface temperature; °C
    k  = np.random.uniform(k_range[0],  k_range[1],  Iteration)      # Thermal conductivity; W/m/°C
    hr = np.random.uniform(hr_range[0], hr_range[1], Iteration)      # e-folding distance; m
    H0 = np.random.uniform(H0_range[0], H0_range[1], Iteration)      # Radiogenic heat production rate at surface; W/m^3

    if Run_LAB:
        LAB_T = np.random.uniform(LAB_T_range[0], LAB_T_range[1], Iteration)  # LAB temperature; °C
        # Analytical solution of mantle heat flow; W/m^2
        qm = (LAB_T - T0 - ((H0 * (hr ** 2)) / k) * ((1 - np.exp(- LAB_depth / hr)) ** 2)) / (LAB_depth / k)
    else:
        qm = np.random.uniform(qm_range[0], qm_range[1], Iteration)  # Mantle heat flow; W/m^2

    # Calculate crustal heat production and modeled surface heat flow for ALL draws at once (vectorized calculate_Qs)
    Hc = H0 * hr * (1 - np.exp(-z[-1] / hr))               # Crustal heat production; W/m^2
    qs_model = qm + Hc                                     # Modeled surface heat flow; W/m^2
    qs_delta = np.abs((qs_model * 1000) - (Qs * 1000))     # Heat flow misfit; mW/m^2

    # Pre-allocate the full result arrays with the exact same defaults as make_empty_arr
    T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = make_empty_arr(Iteration, z)

    # qs_array is always populated, regardless of acceptance (matches calculate_Qs being called every iteration)
    qs_array[:] = qs_model

    # Only draws that satisfy the surface heat flow cutoff proceed to the full profile / likelihood evaluation
    valid_qs = qs_delta <= Qs_cutoff

    if np.any(valid_qs):
        T0_v, k_v, hr_v, H0_v = T0[valid_qs], k[valid_qs], hr[valid_qs], H0[valid_qs]
        qm_v, qs_model_v, Hc_v = qm[valid_qs], qs_model[valid_qs], Hc[valid_qs]

        # Conductive steady-state temperature profile for every accepted draw at once; shape (n_valid, len(z))
        T_full = (T0_v[:, None] + (qm_v[:, None] * z[None, :]) / k_v[:, None] + (((qs_model_v[:, None] - qm_v[:, None]) * hr_v[:, None]) / k_v[:, None]) * (1 - np.exp(-z[None, :] / hr_v[:, None])))

        # Index of each observed depth within the depth grid z (same for every draw, so computed once)
        z_obs_idx = np.searchsorted(z, z_obs)
        T_obs_sim = T_full[:, z_obs_idx]                    # shape (n_valid, len(z_obs))

        # Residual, Chi square, likelihood calculation - vectorized over all accepted draws
        residual = (T_obs_sim - T_obs[None, :]) / T_obs_uncer[None, :]  # Weighted residual
        chi2_v = np.sum(residual ** 2, axis = 1)            # Chi square value
        L_v = np.exp(-0.5 * chi2_v)                          # Likelihood

        # Scatter results back into the full-length arrays at the accepted indices
        L_array[valid_qs] = L_v
        chi2_array[valid_qs] = chi2_v
        hr_array[valid_qs] = hr_v
        H0_array[valid_qs] = H0_v
        k_array[valid_qs] = k_v
        qm_array[valid_qs] = qm_v
        Hr_total_array[valid_qs] = Hc_v
        T_sim[valid_qs, :] = T_full

    # Return
    return T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array

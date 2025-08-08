# Terry Lee, 2025
# Dependent functions to run continental lithopshere thermal model
# Import packages
import numpy as np
from netCDF4 import Dataset
from tqdm import tqdm

# Function to make empty arrays to store results
# -- Input argument: array's shape
# -- Return: empty numpy arrays of Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, and With_or_withoutD95_mask
def ini_thermalmodel(shape):
    # Make empty arrays to store results
    Crustal_T = np.empty(shape, dtype = object)               # Make an empty 3D array for appending temperature
    Uncer_T = np.empty(shape, dtype = object)                 # Make an empty 3D array for appending temperature uncertainty
    R2 = np.zeros(shape)                                      # Make an empty array for appending R2
    dTdz = np.zeros(shape)                                    # Make an empty array for appending geothermal gradient
    dTdz_250_max = np.zeros(shape)                            # Make an empty array for appending peak geotherms below 250C
    T_20km = np.zeros(shape)                                  # Make an empty array for appending temperature at 25km depth
    Qs_model = np.zeros(shape)                                # Make an empty array for appending modeled surface heat flow
    Qc_model = np.zeros(shape)                                # Make an empty array for appending heat flow contributed from heat production
    Qm_model = np.zeros(shape)                                # Make an empty array for appending modeled mantle heat flow
    Qc_Qs = np.zeros(shape)                                   # Make an empty array to store Qc/Qs ratio
    With_or_withoutD95_mask = np.full(shape, np.nan) 

    # Return
    return Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask

# Function to make empty arrays to store parameters
# -- Input argument: Number of iteration (int), depth
# -- Return: empty numpy arrays of T_sim, fit_array, hr_array, k_array, H0_array, qm_array, qs_array, and Hr_total_array
def make_empty_arr(Iteration, z):
    T_sim = np.zeros((Iteration, len(z)))     # For temperature as a function of depth simulation results
    fit_array = np.zeros((Iteration))         # For NRMSE coefficient simulation results
    hr_array = np.zeros((Iteration))          # For e-folding distance results
    k_array = np.zeros((Iteration))           # For thermal conductivity results
    H0_array = np.zeros((Iteration))          # For radiogenic heat production rate at surface
    qm_array = np.zeros((Iteration))          # For mantle heat flux; W/m^2
    qs_array = np.zeros((Iteration))          # For surface heat flux; W/m^2
    Hr_total_array = np.zeros((Iteration))    # For heat flow from heat production; W/m^2

    # Return
    return T_sim, fit_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array

# Function to make arrays to store temperature and depth and their uncertainty observation
# -- Input: None
# -- Return: Lists of T_obs, z_obs, T_obs_uncer, z_obs_uncer
def make_obs_arr():
    # Set two arrays for temperature and depth observations based on active datasets
    T_obs = [10]  # Surface temperature = 10 °C
    z_obs = [0]   # Surface depth = 0 m
    T_obs_uncer = [0]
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

# Function to randomize thermal parameters
# -- Input: Run_LAB (True/False), range of values for T0, k, hr, H0, and qm, and LAB temperature
# -- Return: randomized values of T0, k, hr, H0, qm
def rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = 1300, qm_range = 0):
    # Make random thermal properties
    T0 = np.random.uniform(T0_range[0], T0_range[1], 1)      # Surface temperature; °C  
    k = np.random.uniform(k_range[0], k_range[1], 1)         # Thermal conductivity; W/m/°C
    hr = np.random.uniform(hr_range[0], hr_range[1], 1)      # e-folding distance (radiogenic heat decay length scale); m
    H0 = np.random.uniform(H0_range[0], H0_range[1], 1)      # Radiogenic heat production rate at surface; W/m^3

    # If the model isn't running LAB
    if Run_LAB == False:
        # Randomize qm
        qm = np.random.uniform(qm_range[0], qm_range[1], 1)  # Mantle heat flow; W/m^2

    # If the model is running LAB
    else:
        # Mantle heat flow; W/m^2
        qm = (LAB_temp - T0 - ((H0 * (hr ** 2)) / k) * ((1 - np.exp(-LAB_depth/hr)) ** 2)) / (LAB_depth / k)

    # Return
    return T0, k, hr, H0, qm

# Function to append results to the empty lists
# -- Input: i, fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, GOF2, hr, T, H0, k, qm, Hc, goodfit
# -- Return: Numpy arrays of fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len
def append_result(i, fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, GOF2, hr, T, H0, k, qm, Hc, goodfit):
    # Append the simulation results to empty arrays
    fit_array[i] = GOF2                                # Append the goodness of fit of each iteration
    hr_array[i] = hr                                   # Append the e-folding distance
    T_sim[i,:] = T                                     # Append the temperature simulation 
    H0_array[i] = H0                                   # Append radiogenic heat production rate
    k_array[i] = k                                     # Append thermal conductivity
    qm_array[i] = qm                                   # Append mantle heat flux
    Hr_total_array[i] = Hc                             # Append heat flow from heat production
    
    ind_good = np.where((fit_array < goodfit) & (fit_array != 0))  # Find the index of good fit
    ind_good_len = len(ind_good[0])                                # Find the amount of good fit

    # Return
    return fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len

# Function to calculate heat flow condition
# -- Input: i, H0, hr, k, z, qm, qs_array, Qs
# -- Return: qs_array, Hc, qs_delta, qs_model
def calculate_T(i, H0, hr, k, z, qm, qs_array, Qs):
    
    # Calculate Geothermal gradient; Turcotte and Schubert, 2014
    Hc = H0 * hr * (1 - np.exp(-z[-1] / hr))     # Calculate crustal heat production as a function of depth assuming exponential decay
    
    qs_model = qm + Hc                           # Calculate modeled surface heat flow (qs_model) 
    
    qs_array[i] = qs_model                       # Append modeled surface heat flow
    
    qs_delta = np.abs((qs_model * 1000) - (Qs * 1000)) # Calculate the heat flow difference between model and observation

    # Return
    return qs_array, Hc, qs_delta, qs_model

# Function to the good and moderate fit results
# -- Input: fit_array, goodfit, T_sim, hr_array, k_array, qm_array, H0_array, qs_array, Hr_total_array, moderatefit
# -- Return: good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T
def find_fit(fit_array, goodfit, T_sim, hr_array, k_array, qm_array, H0_array, qs_array, Hr_total_array, moderatefit):
    # Find the good fit simulation results
    ind_good = np.where((fit_array < goodfit) & (fit_array != 0))  
    good_T = T_sim[ind_good[0], :]                   # Find good fit thermal profiles
    good_T_mean = np.mean(good_T, axis = 0)          # Get the mean of all good fit thermal profiles
    good_hr = hr_array[ind_good[0]]                  # Find good-fit e-folding distance
    good_k = k_array[ind_good[0]]                    # Find good-fit thermal conductivity
    good_qm = qm_array[ind_good[0]]                  # Find good-fit mantle heat flux
    good_H0 = H0_array[ind_good[0]]                  # Find good-fit radiogenic heat production rate
    good_qs_model = qs_array[ind_good[0]]            # Find good-fit modeled surface heat flow
    good_Hr_total = Hr_total_array[ind_good[0]]      # Find good-fit heat flow from heat production
    
    # Find the moderate fit simulation results
    ind_mod = np.where((fit_array < moderatefit) & (fit_array != 0))     # Find the index of moderate fit
    moderate_T = T_sim[ind_mod[0], :]                                    # Find moderate fit thermal profiles

    # Return
    return good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T
    
# Function to calculate and save final model output
# -- Input: i_y, i_x, z_obs, T_obs, z, good_T, good_T_mean, R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, constraint_mask, Qs_model, Qc_model,
#           Qm_model, Qc_Qs, good_qs_model, good_Hr_total, good_qm, With_or_withoutD95_mask
# -- Return: Numpy arrays of R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask
def save_result(i_y, i_x, z_obs, T_obs, z, good_T, good_T_mean, R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, constraint_mask, Qs_model, Qc_model,
                Qm_model, Qc_Qs, good_qs_model, good_Hr_total, good_qm, With_or_withoutD95_mask):

    # Export mean good fit; calculate their R2 and linear geotherms
    # Calculate R2
    T_pred = []
    for depth in z_obs:
        T_pred.append(good_T_mean[int(depth / 1000)])
    np.array(T_pred)
    SSR = np.sum((T_pred - T_obs) ** 2)               # Calculate sum squared regression
    TSS = np.sum(((T_obs - np.mean(T_obs)) ** 2))  # Calculate total sum of squares
    R_square = 1 - (SSR / TSS)                           # Calculate R2
    R2[i_y][i_x] = R_square                              # Append R2 to corresponding location
    
    # Calculate linear geothermal gradient
    Base_z_sim = z[-1] / 1000                          # Get Moho depth
    geotherm = (T_pred[-1] - T_pred[0]) / Base_z_sim   # Calculate linear geothermal gradient
    dTdz[i_y][i_x] = geotherm                          # Append geothermal gradient to corresponding location
    
    # Calculate peak geothermal gradient from 0 to 250C
    index = np.argmin(np.abs(good_T_mean - 250))                         # Find the index position closest to 250 °C
    T_250C = good_T_mean[0:index]                                        # Get the temperature from surface to 250 °C
    z_250C = np.arange(0, index, 1)                                      # Get the depth at 250 °C
    if len(T_250C) > 1:                                                  # If there's result
        dTdz_250_max[i_y][i_x] = np.max(np.gradient(T_250C, z_250C))     # Calculate the maximum dTdz
    
    # Get temperature at 20km depth
    if len(good_T_mean) >= 21:
        T_20km[i_y][i_x] = good_T_mean[20]
    else:
        T_20km[i_y][i_x] = np.nan
    
    # Save mean good fit thermal profiles at each bin in a 3d array
    Crustal_T[i_y][i_x] = good_T_mean

    # Uncertainty as standard deviation
    std_T = np.std(good_T, axis=0)
    Uncer_T[i_y][i_x] = std_T
                
    # Save constraint mask (1 is with all constraints, 2 is with all constraints except one,
    #                       3 is with all constraints except two
    #                       4 is with only one constrain
    With_or_withoutD95_mask[i_y][i_x] = constraint_mask
    
    # Save modeled heat flow results
    Qs_model[i_y][i_x] = np.mean(good_qs_model) * 1000
    Qc_model[i_y][i_x] = np.mean(good_Hr_total) * 1000
    Qm_model[i_y][i_x] = np.mean(good_qm) * 1000
    Qc_Qs[i_y][i_x] = (np.mean(good_Hr_total) * 1000) / (np.mean(good_qs_model) * 1000) 

    # Return
    return R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask

# Function to save final data as nan
# -- Input: Numpy arrays of Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask
# -- Return: Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask
def save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask):
    # Save result as NaN at each bin
    Crustal_T[i_y][i_x] = np.array([np.nan])
    Uncer_T[i_y][i_x] = np.array([np.nan])
    R2[i_y][i_x] = np.nan
    dTdz[i_y][i_x] = np.nan 
    dTdz_250_max[i_y][i_x] = np.nan 
    T_20km[i_y][i_x] = np.nan
    Qs_model[i_y][i_x] = np.nan
    Qc_model[i_y][i_x] = np.nan
    Qm_model[i_y][i_x] = np.nan
    Qc_Qs[i_y][i_x] = np.nan
    With_or_withoutD95_mask[i_y][i_x] = np.nan

    # Return
    return Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask

# Function to convert results that are 0 to nan
# -- Input: R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs
# -- Return: R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs
def zero2nan(R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs):
    R2 = np.where(R2 == 0, np.nan, R2)
    dTdz = np.where(dTdz == 0, np.nan, dTdz)
    dTdz_250_max = np.where(dTdz_250_max == 0, np.nan, dTdz_250_max)
    T_20km = np.where(T_20km == 0, np.nan, T_20km)
    Qs_model = np.where(Qs_model == 0, np.nan, Qs_model)
    Qc_model = np.where(Qc_model == 0, np.nan, Qc_model)
    Qm_model = np.where(Qm_model == 0, np.nan, Qm_model)
    Qc_Qs = np.where(Qc_Qs == 0, np.nan, Qc_Qs)

    # Return
    return R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs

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
    
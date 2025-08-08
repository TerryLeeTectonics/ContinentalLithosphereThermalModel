def cltm(fname_config_file):

    ## Import the modules that the model will use
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from osgeo import gdal, osr
    from scipy import integrate
    import configparser
    import os
    from permetrics.regression import RegressionMetric
    from tqdm import tqdm
    from datetime import datetime
    from netCDF4 import Dataset

    ## Import dependent functions
    from Get_time import get_time
    from Read_config import read_config_D95, read_config
    from Parse_config import parse_geobound, parse_constraintselection, parse_d95, parse_inputdata, parse_modelparameters
    from Model_extent import extent
    from resample_tif import resample_tif
    from D95 import read_EQ, bootstrap_uncer, d95_quad, d95_fix, d95_fix_tif
    from Run_ThermalModel import ini_thermalmodel, make_empty_arr, make_obs_arr, append_obs_arr, obs_list2arr, \
                                 rand_thermalparameter, append_result, calculate_T, find_fit, save_result, \
                                 save_nan_result, zero2nan, store_3darr, diffusion_2d
    from make_output_config import output_config
    
    # Get current time as model start time
    start_time = get_time('start')

    # Parse config to see if it runs D95 or not
    Run_D95, config = read_config_D95(fname_config_file)

    # get config
    if Run_D95:
        GeographicBoundary, ConstraintSelection, D95, InputData, ModelParameters = read_config(config, Run_D95)

    else:
        GeographicBoundary, ConstraintSelection, InputData, ModelParameters = read_config(config, Run_D95)
    
    ## Accessing parameters from each section:
    # Model boundary parameters
    lat_max, lat_min, lon_max, lon_min, maximum_pixel_size = parse_geobound(GeographicBoundary)

    # Select to use which temperature-depth constraints
    Run_D95, Run_Curie, Run_Moho, Run_LAB = parse_constraintselection(ConstraintSelection)

    # D95 modeling parameters
    if Run_D95 == True:
        fname_EQ_catalog, min_EQ_cutoff, quadtree, fixed_pixel_size = parse_d95(D95)

    # Input constraints for thermal model
    fname_heatflow, fname_Curie, fname_MohoT, fname_MohoT_uncer, fname_Mohoz, fname_LAB = parse_inputdata(InputData)

    # Thermal model parameter
    Curie_depth_T, Iteration, T0_range, k_range, H0_range, qm_range, goodfit, moderatefit, D95_T_config, \
    Max_goodfit_profile, LAB_T_config, Uncertainty_box_fitting, Diffusion_2D, Diffusion_time = parse_modelparameters(ModelParameters)

    ## Here, set the model geographic extents
    maximum_pixel_size_deg, minimum_pixel_size, minimum_pixel_size_deg = extent(maximum_pixel_size)
    
    # Print the longitude and latitude model boundary
    print('Longitude bound:', lon_min, '°', lon_max, '°')
    print('Latitude bound:', lat_min, '°', lat_max, '°')
    print('Model resolution:', minimum_pixel_size_deg, '°')
    print('')
    
    ## Resample heat flow
    hf = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_heatflow)

    # Define grid shape
    shape = np.shape(hf)

    ## Resample Curie depth dat
    if Run_Curie:
        Curie_depth_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Curie)

    ## Resample Moho data
    if Run_Moho:
        Moho_T_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_MohoT)
        zm_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Mohoz)
        Moho_T_uncer_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_MohoT_uncer)

    ## Resample LAB data
    if Run_LAB: 
        LAB_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_LAB)
        
    ## Run D95    
    if Run_D95:

        # Read earthquake catalogs
        EQ_lat, EQ_lon, EQ_depth = read_EQ(fname_EQ_catalog)
        
        # Run D95 with quadtree structure if input configuration allows
        # Binning earthquake data and calculate D-depth: Quadtree structure
        if quadtree == True:
            D_depth, D95_uncer, N = d95_quad(EQ_lat, EQ_lon, EQ_depth, shape, lat_max, lat_min, lon_min, lon_max, maximum_pixel_size_deg, min_EQ_cutoff)
    
        # If user select fixed bin width D95 modeling
        elif quadtree == False:
            D_depth, D95_uncer, N, fixed_pixel_size_deg = d95_fix(EQ_lat, EQ_lon, EQ_depth, fixed_pixel_size, lat_max, lat_min, lon_min, lon_max, min_EQ_cutoff)

            # Resample Fixed D95 data
            D_depth = d95_fix_tif(D_depth, lon_min, lat_max, fixed_pixel_size_deg, minimum_pixel_size_deg)
            D95_uncer = d95_fix_tif(D95_uncer, lon_min, lat_max, fixed_pixel_size_deg, minimum_pixel_size_deg)

    ## Here prepare for thermal modeling
    # Make empty arrays to store results
    Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = ini_thermalmodel(shape)

        # initialize default length of good-fit results
    ind_good_len = 0
    
    ## Here run thermal model
    # Now loop through all data one by one (nested loop)
    print('Start thermal modeling:')
    print('')
    for i_y in tqdm(range(shape[0])):                # Loop through rows (in y direction)
        for i_x in range(shape[1]):                  # Loop through columns (in x direction)

            # List to check NaN
            conditions = []
            condition_indices = []
            
            # Define data from each bin
            Qs = hf[i_y][i_x] / 1000                  # Surface heat flow; mW m-2 to W m-2
            conditions.append(~np.isnan(Qs))          # If Qs is not NaN --> True
            condition_indices.append('Qs')            # Add the index name for Qs
            
            if Run_D95:
                D95_depth = np.round(D_depth[i_y][i_x] * 1000, -3)         # D95; km to m and round to 1000th
                D95_depth_uncer = np.round(D95_uncer[i_y][i_x] * 1000, -3) # D95 uncertainty; km to m and round to 1000th
                D95_temp = D95_T_config                                    # D95 temperature; °C
                D95_temp_uncer = 100                                       # D95 temperature uncertainty; °C
                conditions.append(~np.isnan(D95_depth_uncer))              # If D95 is not NaN --> True
                condition_indices.append('D95')                            # Add the index name for mid-crustal depth
                
            if Run_Curie:
                Curie_depth = np.round(Curie_depth_arr[i_y][i_x] * 1000, -3) # Curie depth; km to m and round to 1000th
                Curie_depth_uncer = 5000                                     # Curie depth uncertainty; m
                Curie_temp = Curie_depth_T                                   # Curie depth temperature; °C
                Curie_temp_uncer = 100                                       # Curie depth temperature uncertainty; °C
                conditions.append(~np.isnan(Curie_depth))                    # If Curie depth is not NaN --> True
                condition_indices.append('Curie_depth')                      # Add the index name for mid-crustal depth
                 
            if Run_Moho:
                Moho_z = np.round(zm_arr[i_y][i_x] * 1000, -3)         # Crustal thickness; km to m and round to 1000th
                Moho_z_uncer = 7000                                    # Crustal thickness uncertainty; m
                Moho_T = Moho_T_arr[i_y][i_x]                          # Moho temperature; °C
                Moho_T_uncer = Moho_T_uncer_arr[i_y][i_x]              # Moho temperature uncertainty; °C
                conditions.append(~np.isnan(Moho_z))                   # If Moho depth is not NaN --> True
                condition_indices.append('Moho_z')                     # Add the index name for Moho depth
                conditions.append(~np.isnan(Moho_T))                   # If Moho temperature is not NaN --> True
                condition_indices.append('Moho_T')                     # Add the index name for Moho temperature
                
            if Run_LAB:
                LAB_depth = np.round(LAB_arr[i_y][i_x] * 1000, -3)  # LAB depth; km to m and round to 1000th
                LAB_depth_uncer = 7000                              # LAB depth uncertainty; m
                LAB_temp = LAB_T_config                             # LAB temperature; °C
                LAB_temp_uncer = 150                                # LAB temperature uncertainty; °C
                conditions.append(~np.isnan(LAB_depth))             # If LAB depth is not NaN --> True
                condition_indices.append('LAB_depth')               # Add the index name for LAB depth

            # If D95 is deeper and hotter than the Moho --> set the data to NaN
            if (Run_Moho) and (Run_D95) and (~np.isnan(D95_depth)) and (~np.isnan(Moho_z)) and (~np.isnan(Moho_T)):
                if (D95_depth >= Moho_z) or (D95_temp >= Moho_T):
                    D95_depth = np.nan
                    # Update condition list
                    if 'D95' in condition_indices:
                        conditions[condition_indices.index('D95')] = False

            # If Curie is deeper and hotter than the Moho --> set the data to NaN
            if Run_Moho and Run_Curie and (~np.isnan(Curie_depth)) and (~np.isnan(Moho_z)) and (~np.isnan(Moho_T)):
                if (Curie_depth >= Moho_z) or (Curie_temp >= Moho_T):
                    Curie_depth = np.nan
                    # Update condition list
                    if 'Curie_depth' in condition_indices:
                        conditions[condition_indices.index('Curie_depth')] = False

            # If the Moho is deeper and hotter than LAB --> set the data to NaN
            if Run_Moho and Run_LAB and (~np.isnan(Moho_z)) and (~np.isnan(Moho_T)) and (~np.isnan(LAB_depth)):
                if (Moho_z >= LAB_depth) or (Moho_T >= LAB_temp):
                    Moho_z = np.nan
                    # Update condition list
                    if 'Moho_z' in condition_indices:
                        conditions[condition_indices.index('Moho_z')] = False

            # If D95 is deeper than Curie depth --> set Curie depth to NaN
            if Run_D95 and Run_Curie and (~np.isnan(D95_depth)) and (~np.isnan(Curie_depth)):
                if (D95_depth >= Curie_depth):
                    Curie_depth = np.nan
                    # Update condition list
                    if 'Curie_depth' in condition_indices:
                        conditions[condition_indices.index('Curie_depth')] = False

            # If D95 is deeper than LAB --> set D95 to NaN
            if Run_D95 and Run_LAB and (~np.isnan(D95_depth)) and (~np.isnan(LAB_depth)):
                if (D95_depth >= LAB_depth):
                    D95_depth = np.nan
                    # Update condition list
                    if 'D95' in condition_indices:
                        conditions[condition_indices.index('D95')] = False

            # If Curie depth is deeper than LAB --> set Curie depth to NaN
            if Run_Curie and Run_LAB and (~np.isnan(Curie_depth)) and (~np.isnan(LAB_depth)):
                if (Curie_depth >= LAB_depth):
                    Curie_depth = np.nan
                    # Update condition list
                    if 'Curie_depth' in condition_indices:
                        conditions[condition_indices.index('Curie_depth')] = False

            # If Curie depth is negative value --> set Curie depth to NaN
            if Run_Curie and (~np.isnan(Curie_depth)):
                if (Curie_depth <= 0):
                    Curie_depth = np.nan
                    # Update condition list
                    if 'Curie_depth' in condition_indices:
                        conditions[condition_indices.index('Curie_depth')] = False

            # First pads Crustal_T array (the array to store thermal profiles) with NaN
            Crustal_T[i_y][i_x] = np.array([np.nan])

            conditions_v2 = []
            condition_indices_v2 = []
            for iii in range(len(conditions)):
                if conditions[iii] == True:
                    conditions_v2.append(conditions[iii])
                    condition_indices_v2.append(condition_indices[iii])
            
            # If data is NaN --> don't run them
            if all(conditions):

                # Set two arrays for temperature and depth observations based on active datasets
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr()

                # Append D95 depth and temperature, and their uncertainties to the observed list
                if Run_D95:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, D95_temp, D95_depth,
                                                                            D95_temp_uncer, D95_depth_uncer)

                # Append Curie depth and temperature, and their uncertainties to the observed list
                if Run_Curie:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Curie_temp, Curie_depth,
                                                                            Curie_temp_uncer, Curie_depth_uncer)
                
                # Append Moho constraint to the observed list
                if Run_Moho:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Moho_T, Moho_z,
                                                                            Moho_z_uncer, Moho_z_uncer)
                    
                # Append LAB constraint to the observed list
                if Run_LAB:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, LAB_temp, LAB_depth,
                                                                            LAB_temp_uncer, LAB_depth_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)     

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                if Run_Moho and (Run_LAB == False):
                    hr_range = np.array([0, Moho_z])                  # e-folding distance (radiogenic heat decay length scale); m
                elif Run_Moho and Run_LAB:
                    hr_range = np.array([0, Moho_z])                  # e-folding distance (radiogenic heat decay length scale); m
                elif (Run_Moho == False) and Run_LAB:
                    hr_range = np.array([0, 30000])                   # e-folding distance (radiogenic heat decay length scale); m
                
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m

                # Make empty arrays to store results later
                T_sim, fit_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = make_empty_arr(Iteration, z)
            
                # Run the fitting model now
                # Loop n times depending on the 'Iteration'
                for i in range(Iteration):       

                    # Make random thermal properties
                    if Run_LAB:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)

                    else:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)

                    qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                    
                    # If the heat flow difference is less or equal to 10 mW m-2, then go forward to do the calculation
                    if qs_delta <= 10:
                        
                        # Calculate conductive steady-state temperature as a function of depth
                        T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 

                        if Uncertainty_box_fitting:
                            # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                            if len(z_obs) == 2:
                                T_obs_sim_base = T[np.where((z >= (z_obs[-1] - z_obs_uncer[-1])))]
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))

                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if len(T_obs_sim_base_check[0]) > 0:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
            
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                           k_array, qm_array, Hr_total_array, GOF2, hr, T, H0, k, 
                                                                                           qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break
                            
                            elif len(z_obs) == 3:
                                # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                T_obs_sim_mid = T[np.where((z >= (z_obs[1] - z_obs_uncer[1])) & (z <= (z_obs[1] + z_obs_uncer[1])))]
                                T_obs_sim_base = T[np.where(z >= (z_obs[-1] - z_obs_uncer[-1]))]
                                T_obs_sim_mid_check = np.where((T_obs_sim_mid >= (T_obs[1] - T_obs_uncer[1])) & 
                                                              (T_obs_sim_mid <= (T_obs[1] + T_obs_uncer[1])))
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))

                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if (len(T_obs_sim_mid_check[0]) > 0) and (len(T_obs_sim_base_check[0]) > 0):
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
            
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, k_array, 
                                                                                           qm_array, Hr_total_array, GOF2, hr, T, H0, k, qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                            elif len(z_obs) == 4:
                                # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                T_obs_sim_mid_1 = T[np.where((z >= (z_obs[1] - z_obs_uncer[1])) & (z <= (z_obs[1] + z_obs_uncer[1])))]
                                T_obs_sim_mid_2 = T[np.where((z >= (z_obs[2] - z_obs_uncer[2])) & (z <= (z_obs[2] + z_obs_uncer[2])))]
                                T_obs_sim_base = T[np.where(z >= (z_obs[-1] - z_obs_uncer[-1]))]
                                T_obs_sim_mid_1_check = np.where((T_obs_sim_mid_1 >= (T_obs[1] - T_obs_uncer[1])) & 
                                                                 (T_obs_sim_mid_1 <= (T_obs[1] + T_obs_uncer[1])))
                                T_obs_sim_mid_2_check = np.where((T_obs_sim_mid_2 >= (T_obs[2] - T_obs_uncer[2])) & 
                                                                 (T_obs_sim_mid_2 <= (T_obs[2] + T_obs_uncer[2])))
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))
                    
                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if (len(T_obs_sim_mid_1_check[0]) > 0) and \
                                   (len(T_obs_sim_mid_2_check[0]) > 0) and \
                                   (len(T_obs_sim_base_check[0]) > 0):
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
            
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, k_array, 
                                                                                           qm_array, Hr_total_array, GOF2, hr, T, H0, k, qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break
                                        
                            elif len(z_obs) == 5:
                                # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                T_obs_sim_mid_1 = T[np.where((z >= (z_obs[1] - z_obs_uncer[1])) & (z <= (z_obs[1] + z_obs_uncer[1])))]
                                T_obs_sim_mid_2 = T[np.where((z >= (z_obs[2] - z_obs_uncer[2])) & (z <= (z_obs[2] + z_obs_uncer[2])))]
                                T_obs_sim_mid_3 = T[np.where((z >= (z_obs[3] - z_obs_uncer[3])) & (z <= (z_obs[3] + z_obs_uncer[3])))]
                                T_obs_sim_base = T[np.where(z >= (z_obs[-1] - z_obs_uncer[-1]))]
                                T_obs_sim_mid_1_check = np.where((T_obs_sim_mid_1 >= (T_obs[1] - T_obs_uncer[1])) & \
                                                                 (T_obs_sim_mid_1 <= (T_obs[1] + T_obs_uncer[1])))
                                T_obs_sim_mid_2_check = np.where((T_obs_sim_mid_2 >= (T_obs[2] - T_obs_uncer[2])) & \
                                                                 (T_obs_sim_mid_2 <= (T_obs[2] + T_obs_uncer[2])))
                                T_obs_sim_mid_3_check = np.where((T_obs_sim_mid_3 >= (T_obs[3] - T_obs_uncer[3])) & \
                                                                 (T_obs_sim_mid_3 <= (T_obs[3] + T_obs_uncer[3])))
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))
                    
                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if (len(T_obs_sim_mid_1_check[0]) > 0) and \
                                   (len(T_obs_sim_mid_2_check[0]) > 0) and \
                                   (len(T_obs_sim_mid_3_check[0]) > 0) and \
                                   (len(T_obs_sim_base_check[0]) > 0):
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
            
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, k_array, 
                                                                                           qm_array, Hr_total_array, GOF2, hr, T, H0, k, qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        elif Uncertainty_box_fitting == False:
                            # Make an empty list to find the corresponding temperature at all depth constraints
                            T_obs_sim = np.zeros((len(z_obs)))
                        
                            # Loop through the length of the empty list
                            for ii in range(len(z_obs)):     
                                T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
    
                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                            evaluator = RegressionMetric(T_obs, T_obs_sim)
                            GOF2 = evaluator.normalized_root_mean_square_error()
    
                            # Append the simulation results to empty arrays
                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, k_array, 
                                                                                   qm_array, Hr_total_array, GOF2, hr, T, H0, k, qm, Hc, goodfit)
    
                            # ***If the amount of good fit is more user setting, break the loop***
                            if ind_good_len >= Max_goodfit_profile:
                                break

                # If there's simulation result -> then find the good fit results
                if ind_good_len > 0:
            
                    # Find the good fit simulation results
                    good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, qm_array, H0_array, qs_array, 
                                                                        Hr_total_array, moderatefit)
                    

                    # Depends on how many good fit thermal profiles --> export mean good fit; calculate their R2 and crustal linear geotherms
                    # If there's more than 1 good fit thermal profiles
                    # Find the mean good fit temperature at constraint depths
                    R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_mode, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, good_T_mean, R2, 
                                                                                              dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, 1, 
                                                                                              Qs_model, Qc_model, Qm_model, Qc_Qs, good_qs_model, 
                                                                                              good_Hr_total, good_qm, With_or_withoutD95_mask)

                # If output has no result -> run the model without mid-crustal constraint
                elif ind_good_len == 0:
                    if len(z_obs) == 2:
                        # Save result as NaN at each bin
                        Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_mode, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, 
                                                                                                      T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                      With_or_withoutD95_mask)
                    elif len(z_obs) == 3:
                        # Set new arrays for temperature and depth observations for modeling that reduces 1 constraint
                        index = [0, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the fitting model now
                        # Loop n times depending on the 'Iteration' parameter
                        for i in range(Iteration):       
                    
                            # Make random thermal properties
                            if Run_LAB:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
            
                            else:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
        
                            # Calculate crustal heat production as a function of depth assuming exponential decay
                            qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                            
                            if qs_delta <= 10:
                                # Calculate conductive steady-state temperature as a function of depth
                                T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 
                                
                                if Uncertainty_box_fitting:
                                    # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                    T_obs_sim_base = T[np.where(z >= (z_obs_v2[-1] - z_obs_uncer_v2[-1]))]
                                    T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v2[-1] - T_obs_uncer_v2[-1])) & 
                                                                    (T_obs_sim_base <= (T_obs_v2[-1] + T_obs_uncer_v2[-1])))

                                    # If the modeled geotherm is within the temperature-depth uncertainty box
                                    if len(T_obs_sim_base_check[0]) > 0:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v2)))
                                    
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v2)):     
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
                
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
                
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, hr, T,
                                                                                                         H0, k, qm, Hc, goodfit)
                
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break

                                elif Uncertainty_box_fitting == False:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs_v2)))
                            
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs_v2)):
                                        T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
        
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs_v2  , T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
        
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, hr, T,
                                                                                                     H0, k, qm, Hc, goodfit)
        
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        # If there's simulation result -> then find the good fit results
                        if ind_good_len > 0:
                
                            # Find the good fit simulation results
                            good_T, good_T_mean, good_hr, good_k,  good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                  qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                  moderatefit)
                            
                            # Export mean good fit; calculate their R2 and linear geotherms
                            # Calculate R2
                            R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                               good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                               T_20km, Crustal_T, Uncer_T, 
                                                                                                               4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                               good_qs_model, good_Hr_total, good_qm, 
                                                                                                               With_or_withoutD95_mask)
                        # If no result
                        elif ind_good_len == 0:
                            # Save result as NaN at each bin
                            Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                      Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)

                    elif len(z_obs) == 4:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, 2, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the fitting model now
                        # Loop n times depending on the 'Iteration' parameter
                        for i in range(Iteration):       
                    
                            # Make random thermal properties
                            if Run_LAB:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
            
                            else:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
        

                            # Calculate crustal heat production as a function of depth assuming exponential decay
                            qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                            
                            if qs_delta <= 10:

                                # Calculate conductive steady-state temperature as a function of depth
                                T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 
                                
                                if Uncertainty_box_fitting:
                                    # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                    T_obs_sim_mid = T[np.where(z >= (z_obs_v2[1] - z_obs_uncer_v2[1]))]
                                    T_obs_sim_base = T[np.where(z >= (z_obs_v2[-1] - z_obs_uncer_v2[-1]))]
                                    T_obs_sim_mid_check = np.where((T_obs_sim_mid >= (T_obs_v2[1] - T_obs_uncer_v2[1])) & 
                                                                    (T_obs_sim_mid <= (T_obs_v2[1] + T_obs_uncer_v2[1])))
                                    T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v2[-1] - T_obs_uncer_v2[-1])) & 
                                                                    (T_obs_sim_base <= (T_obs_v2[-1] + T_obs_uncer_v2[-1])))

                                    # If the modeled geotherm is within the temperature-depth uncertainty box
                                    if (len(T_obs_sim_mid_check[0]) > 0) and len(T_obs_sim_base_check[0]) > 0:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v2)))
                                    
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v2)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
                
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
                
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, hr, T,
                                                                                                         H0, k, qm, Hc, goodfit)
                
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break

                                elif Uncertainty_box_fitting == False:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs_v2)))
                            
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs_v2)):
                                        T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
        
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
        
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, hr, T,
                                                                                                     H0, k, qm, Hc, goodfit)
        
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        # If there's simulation result -> then find the good fit results
                        if ind_good_len > 0:
                
                            # Find the good fit simulation results
                            good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                  qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                  moderatefit)
                            
                            # Export mean good fit; calculate their R2 and linear geotherms
                            # Calculate R2
                            R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                               good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                               T_20km, Crustal_T, Uncer_T, 
                                                                                                               4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                               good_qs_model, good_Hr_total, good_qm, 
                                                                                                               With_or_withoutD95_mask)
                            
                        # If no result
                        elif ind_good_len == 0:
                            # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                            index = [0, -1]
                            T_obs_v3 = np.array(T_obs_v2)[index]
                            z_obs_v3 = np.array(z_obs_v2)[index]
                            T_obs_uncer_v3 = np.array(T_obs_uncer_v2)[index]
                            z_obs_uncer_v3 = np.array(z_obs_uncer_v2)[index]

                            # Run the fitting model now
                            # Loop n times depending on the 'Iteration' parameter
                            for i in range(Iteration):       
                        
                                # Make random thermal properties
                                if Run_LAB:
                                    T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
                
                                else:
                                    T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)

                                # Calculate crustal heat production as a function of depth assuming exponential decay
                                qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                            
                                if qs_delta <= 10:

                                    # Calculate conductive steady-state temperature as a function of depth
                                    T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 
                                    
                                    if Uncertainty_box_fitting:
                                        # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                        T_obs_sim_base = T[np.where(z >= (z_obs_v3[-1] - z_obs_uncer_v3[-1]))]
                                        T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v3[-1] - T_obs_uncer_v3[-1])) & 
                                                                        (T_obs_sim_base <= (T_obs_v3[-1] + T_obs_uncer_v3[-1])))
    
                                        # If the modeled geotherm is within the temperature-depth uncertainty box
                                        if len(T_obs_sim_base_check[0]) > 0:
                                            # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                            T_obs_sim = np.zeros((len(z_obs_v3)))
                                        
                                            # Loop through the length of the empty list
                                            for ii in range(len(z_obs_v3)):
                                                T_obs_sim[ii] = T[np.where(z == z_obs_v3[ii])]   # Find the temperature from the simulation at the observed depth
                    
                                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                            evaluator = RegressionMetric(T_obs_v3, T_obs_sim)
                                            GOF2 = evaluator.normalized_root_mean_square_error()
                    
                                            # Append the simulation results to empty arrays
                                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                             k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                             hr, T, H0, k, qm, Hc, goodfit)
                    
                                            # ***If the amount of good fit is more user setting, break the loop***
                                            if ind_good_len >= Max_goodfit_profile:
                                                break
    
                                    elif Uncertainty_box_fitting == False:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v3)))
                                
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v3)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v3[ii])]   # Find the temperature from the simulation at the observed depth
            
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v3, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
            
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
            
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break
    
                            # If there's simulation result -> then find the good fit results
                            if ind_good_len > 0:
                    
                                # Find the good fit simulation results
                                good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                      qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                      moderatefit)
        
                                # Export mean good fit; calculate their R2 and linear geotherms
                                # Calculate R2
                                R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                               good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                               T_20km, Crustal_T, Uncer_T, 
                                                                                                               4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                               good_qs_model, good_Hr_total, good_qm, 
                                                                                                               With_or_withoutD95_mask)

                            # If no result
                            elif ind_good_len == 0:
                                # Save result as NaN at each bin
                                Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                          Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)
                    
                    elif len(z_obs) == 5:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, 2, 3, 4]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the fitting model now
                        # Loop n times depending on the 'Iteration' parameter
                        for i in range(Iteration):    
                    
                            # Make random thermal properties
                            if Run_LAB:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
            
                            else:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
        
                            # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                            qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                            
                            if qs_delta <= 10:

                                # Calculate conductive steady-state temperature as a function of depth
                                T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 

                                if Uncertainty_box_fitting:
                                    # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                    T_obs_sim_mid_1 = T[np.where((z >= (z_obs_v2[1] - z_obs_uncer_v2[1])) &
                                                                (z >= (z_obs_v2[1] + z_obs_uncer_v2[1])))]
                                    T_obs_sim_mid_2 = T[np.where((z >= (z_obs_v2[2] - z_obs_uncer_v2[2])) &
                                                                (z >= (z_obs_v2[2] & z_obs_uncer_v2[2])))]
                                    T_obs_sim_base = T[np.where(z >= (z_obs_v2[-1] - z_obs_uncer_v2[-1]))]
                                    T_obs_sim_mid_1_check = np.where((T_obs_sim_mid >= (T_obs_v2[1] - T_obs_uncer_v2[1])) &
                                                                    (T_obs_sim_mid <= (T_obs_v2[1] + T_obs_uncer_v2[1])))
                                    T_obs_sim_mid_2_check = np.where((T_obs_sim_mid >= (T_obs_v2[2] - T_obs_uncer_v2[2])) &
                                                                    (T_obs_sim_mid <= (T_obs_v2[2] + T_obs_uncer_v2[2])))
                                    T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v2[-1] - T_obs_uncer_v2[-1])) &
                                                                    (T_obs_sim_base <= (T_obs_v2[-1] + T_obs_uncer_v2[-1])))

                                    # If the modeled geotherm is within the temperature-depth uncertainty box
                                    if (len(T_obs_sim_mid_1_check[0]) > 0) and \
                                       (len(T_obs_sim_mid_2_check[0]) > 0) and \
                                       (len(T_obs_sim_base_check[0]) > 0):
                                        
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v2)))
                                    
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v2)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
                
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
                
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
                
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break

                                elif Uncertainty_box_fitting == False:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs_v2)))
                            
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs_v2)):
                                        T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
        
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
        
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
                                    
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        # If there's simulation result -> then find the good fit results
                        if ind_good_len > 0:
                
                            # Find the good fit simulation results
                            good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                  qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                  moderatefit)
    
                            # Export mean good fit; calculate their R2 and linear geotherms
                            # Calculate R2
                            R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                               good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                               T_20km, Crustal_T, Uncer_T, 
                                                                                                               2, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                               good_qs_model, good_Hr_total, good_qm, 
                                                                                                               With_or_withoutD95_mask)

                        # If no result
                        elif ind_good_len == 0:
                            # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                            index = [0, 2, -1]
                            T_obs_v3 = np.array(T_obs_v2)[index]
                            z_obs_v3 = np.array(z_obs_v2)[index]
                            T_obs_uncer_v3 = np.array(T_obs_uncer_v2)[index]
                            z_obs_uncer_v3 = np.array(z_obs_uncer_v2)[index]

                            # Run the fitting model now
                            # Loop n times depending on the 'Iteration' parameter
                            for i in range(Iteration):       
                        
                                # Make random thermal properties
                                if Run_LAB:
                                    T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
                
                                else:
                                    T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
            
                                # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                                qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                            
                                if qs_delta <= 10:

                                    # Calculate conductive steady-state temperature as a function of depth
                                    T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr))))
                                    
                                    if Uncertainty_box_fitting:
                                        # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                        T_obs_sim_base = T[np.where(z >= (z_obs_v3[-1] - z_obs_uncer_v3[-1]))]
                                        T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v3[-1] - T_obs_uncer_v3[-1])) &
                                                                        (T_obs_sim_base <= (T_obs_v3[-1] + T_obs_uncer_v3[-1])))
    
                                        # If the modeled geotherm is within the temperature-depth uncertainty box
                                        if len(T_obs_sim_base_check[0]) > 0:
                                            # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                            T_obs_sim = np.zeros((len(z_obs_v3)))
                                        
                                            # Loop through the length of the empty list
                                            for ii in range(len(z_obs_v3)):
                                                T_obs_sim[ii] = T[np.where(z == z_obs_v3[ii])]   # Find the temperature from the simulation at the observed depth
                    
                                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                            evaluator = RegressionMetric(T_obs_v3, T_obs_sim)
                                            GOF2 = evaluator.normalized_root_mean_square_error()
                    
                                            # Append the simulation results to empty arrays
                                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                             k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                             hr, T, H0, k, qm, Hc, goodfit)
                    
                                            # ***If the amount of good fit is more user setting, break the loop***
                                            if ind_good_len >= Max_goodfit_profile:
                                                break
    
                                    elif Uncertainty_box_fitting == False:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v3)))
                                
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v3)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v3[ii])]   # Find the temperature from the simulation at the observed depth
            
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v3, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
            
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array,qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
            
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break
    
                            # If there's simulation result -> then find the good fit results
                            if ind_good_len > 0:
                    
                                # Find the good fit simulation results
                                good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                      qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                      moderatefit)
        
                                # Export mean good fit; calculate their R2 and linear geotherms
                                # Calculate R2
                                R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                                   good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                                   T_20km, Crustal_T, Uncer_T, 
                                                                                                                   3, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                                   good_qs_model, good_Hr_total, good_qm, 
                                                                                                                   With_or_withoutD95_mask)

                            # If no result
                            elif ind_good_len == 0:
                                # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                                index = [0, -1]
                                T_obs_v4 = np.array(T_obs_v3)[index]
                                z_obs_v4 = np.array(z_obs_v3)[index]
                                T_obs_uncer_v4 = np.array(T_obs_uncer_v3)[index]
                                z_obs_uncer_v4 = np.array(z_obs_uncer_v3)[index]
                                
                                # Run the fitting model now
                                # Loop n times depending on the 'Iteration' parameter
                                for i in range(Iteration):     
                            
                                    # Make random thermal properties
                                    if Run_LAB:
                                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
                    
                                    else:
                                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
                
                                    # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                                    qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                            
                                    if qs_delta <= 10:

                                        # Calculate conductive steady-state temperature as a function of depth
                                        T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr))))
                                        
                                        if Uncertainty_box_fitting:
                                            # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                            T_obs_sim_base = T[np.where(z >= (z_obs_v4[-1] - z_obs_uncer_v4[-1]))]
                                            T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v4[-1] - T_obs_uncer_v4[-1])) & 
                                                                            (T_obs_sim_base <= (T_obs_v4[-1] + T_obs_uncer_v4[-1])))
        
                                            # If the modeled geotherm is within the temperature-depth uncertainty box
                                            if len(T_obs_sim_base_check[0]) > 0:
                                                # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                                T_obs_sim = np.zeros((len(z_obs_v4)))
                                            
                                                # Loop through the length of the empty list
                                                for ii in range(len(z_obs_v4)):
                                                    T_obs_sim[ii] = T[np.where(z == z_obs_v4[ii])]   # Find the temperature from the simulation at the observed depth
                        
                                                # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                                evaluator = RegressionMetric(T_obs_v4, T_obs_sim)
                                                GOF2 = evaluator.normalized_root_mean_square_error()
                        
                                                # Append the simulation results to empty arrays
                                                fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                                 k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                                 hr, T, H0, k, qm, Hc, goodfit)
                        
                                                # ***If the amount of good fit is more user setting, break the loop***
                                                if ind_good_len >= Max_goodfit_profile:
                                                    break
        
                                        elif Uncertainty_box_fitting == False:
                                            # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                            T_obs_sim = np.zeros((len(z_obs_v4)))
                                    
                                            # Loop through the length of the empty list
                                            for ii in range(len(z_obs_v4)):
                                                T_obs_sim[ii] = T[np.where(z == z_obs_v4[ii])]   # Find the temperature from the simulation at the observed depth
                
                                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                            evaluator = RegressionMetric(T_obs_v4, T_obs_sim)
                                            GOF2 = evaluator.normalized_root_mean_square_error()
                
                                            # Append the simulation results to empty arrays
                                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                             k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                             hr, T, H0, k, qm, Hc, goodfit)
                
                                            # ***If the amount of good fit is more user setting, break the loop***
                                            if ind_good_len >= Max_goodfit_profile:
                                                break
        
                                # If there's simulation result -> then find the good fit results
                                if ind_good_len > 0:
                        
                                    # Find the good fit simulation results
                                    good_T, good_T_mean, good_hr, good_k, ood_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                          qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                          moderatefit)
            
                                    # Export mean good fit; calculate their R2 and linear geotherms
                                    # Calculate R2
                                    R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                                       good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                                       T_20km, Crustal_T, Uncer_T, 
                                                                                                                       4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                                       good_qs_model, good_Hr_total, good_qm, 
                                                                                                                       With_or_withoutD95_mask)

                                # If no result
                                elif ind_good_len == 0:
                                    # Save result as NaN at each bin
                                    Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                              Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)

            # When the basal boundary condition is at LAB and some data is NaN, it uses all constraints except the data = NaN
            elif Run_LAB and ('Qs' in condition_indices_v2) and ('LAB_depth' in condition_indices_v2) and \
                 (('D95' in condition_indices_v2) or ('Curie_depth' in condition_indices_v2) or \
                 (('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2))):
                
                # Set two arrays for temperature and depth observations based on active datasets
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr()

                # Append D95 depth and temperature, and their uncertainties to the observed list
                if 'D95' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, D95_temp, D95_depth, 
                                                                            D95_temp_uncer, D95_depth_uncer)

                # Append Curie depth and temperature, and their uncertainties to the observed list
                if 'Curie_depth' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Curie_temp, Curie_depth, 
                                                                            Curie_temp_uncer, Curie_depth_uncer)
                
                # Append Moho constraint to the observed list
                if ('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2):
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Moho_T, Moho_z, 
                                                                            Moho_T_uncer, Moho_z_uncer)

                # Append LAB constraint to the observed list
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, LAB_temp, LAB_depth, 
                                                                        LAB_temp_uncer, LAB_depth_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                if Run_Moho and Run_LAB:
                    hr_range = np.array([0, Moho_z])       # e-folding distance (radiogenic heat decay length scale); m
                elif (Run_Moho == False) and Run_LAB:
                    hr_range = np.array([0, 30000])        # e-folding distance (radiogenic heat decay length scale); m
                elif Run_Moho and (Run_LAB == False):
                    hr_range = np.array([0, Moho_z])       # e-folding distance (radiogenic heat decay length scale); m
                
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m

                # Make empty arrays to store results later
                T_sim, fit_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = make_empty_arr(Iteration, z)
            
                # Run the fitting model now
                # Loop n times depending on the 'Iteration'
                for i in range(Iteration):       
                
                    # Make random thermal properties
                    if Run_LAB:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
    
                    else:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)

                    # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                    qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
        
                    if qs_delta <= 10:

                        # Calculate conductive steady-state temperature as a function of depth
                        T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 

                        if Uncertainty_box_fitting:
                            # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                            if len(z_obs) == 2:
                                T_obs_sim_base = T[np.where((z >= (z_obs[-1] - z_obs_uncer[-1])))]
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))

                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if len(T_obs_sim_base_check[0]) > 0:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
            
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break
                            
                            elif len(z_obs) == 3:
                                # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                T_obs_sim_mid = T[np.where((z >= (z_obs[1] - z_obs_uncer[1])) & (z <= (z_obs[1] + z_obs_uncer[1])))]
                                T_obs_sim_base = T[np.where(z >= (z_obs[-1] - z_obs_uncer[-1]))]
                                T_obs_sim_mid_check = np.where((T_obs_sim_mid >= (T_obs[1] - T_obs_uncer[1])) & 
                                                              (T_obs_sim_mid <= (T_obs[1] + T_obs_uncer[1])))
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))

                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if (len(T_obs_sim_mid_check[0]) > 0) and (len(T_obs_sim_base_check[0]) > 0):
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth

                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                            elif len(z_obs) == 4:
                                    # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                    T_obs_sim_mid_1 = T[np.where((z >= (z_obs[1] - z_obs_uncer[1])) & (z <= (z_obs[1] + z_obs_uncer[1])))]
                                    T_obs_sim_mid_2 = T[np.where((z >= (z_obs[2] - z_obs_uncer[2])) & (z <= (z_obs[2] + z_obs_uncer[2])))]
                                    T_obs_sim_base = T[np.where(z >= (z_obs[-1] - z_obs_uncer[-1]))]
                                    T_obs_sim_mid_1_check = np.where((T_obs_sim_mid_1 >= (T_obs[1] - T_obs_uncer[1])) & 
                                                                     (T_obs_sim_mid_1 <= (T_obs[1] + T_obs_uncer[1])))
                                    T_obs_sim_mid_2_check = np.where((T_obs_sim_mid_2 >= (T_obs[2] - T_obs_uncer[2])) & 
                                                                     (T_obs_sim_mid_2 <= (T_obs[2] + T_obs_uncer[2])))
                                    T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                                   (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))
                        
                                    # If the modeled geotherm is within the temperature-depth uncertainty box
                                    if (len(T_obs_sim_mid_1_check[0]) > 0) and \
                                       (len(T_obs_sim_mid_2_check[0]) > 0) and (len(T_obs_sim_base_check[0]) > 0):
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs)))
                                    
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs)):     
                                            T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
                
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
                
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
                
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break

                        elif Uncertainty_box_fitting == False:
                            # Make an empty list to find the corresponding temperature at all depth constraints
                            T_obs_sim = np.zeros((len(z_obs)))

                            # Loop through the length of the empty list
                            for ii in range(len(z_obs)):     
                                T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
    
                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                            evaluator = RegressionMetric(T_obs, T_obs_sim)
                            GOF2 = evaluator.normalized_root_mean_square_error()
    
                            # Append the simulation results to empty arrays
                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                             k_array, qm_array, Hr_total_array, GOF2, 
                                                                                             hr, T, H0, k, qm, Hc, goodfit)
    
                            # ***If the amount of good fit is more user setting, break the loop***
                            if ind_good_len >= Max_goodfit_profile:
                                break

                # If there's simulation result -> then find the good fit results
                if ind_good_len > 0:
            
                    # Find the good fit simulation results
                    good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                          qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                          moderatefit)

                    # Depends on how many good fit thermal profiles --> export mean good fit; calculate their R2 and crustal linear geotherms
                    # If there's more than 1 good fit thermal profiles
                    # Find the mean good fit temperature at constraint depths
                    R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                       good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                       T_20km, Crustal_T, Uncer_T, 
                                                                                                       4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                       good_qs_model, good_Hr_total, good_qm, 
                                                                                                       With_or_withoutD95_mask)

                    # Save constraint mask (1 is with all constraints, 2 is with all constraints except one, 3 is with all constraints except two
                    #                       4 is with only one constrain
                    if len(z_obs) == 4:
                        With_or_withoutD95_mask[i_y][i_x] = 2
                    elif len(z_obs) == 3:
                        With_or_withoutD95_mask[i_y][i_x] = 3
                    elif len(z_obs) == 2:
                        With_or_withoutD95_mask[i_y][i_x] = 4

                # If output has no result -> run the model without mid-crustal constraint
                elif ind_good_len == 0:
                    if len(z_obs) == 2:
                        # Save result as NaN at each bin
                        Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                  Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)

                    elif len(z_obs) == 3:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the fitting model now
                        # Loop n times depending on the 'Iteration' parameter
                        for i in range(Iteration):       
                    
                            # Make random thermal properties
                            if Run_LAB:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
            
                            else:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
        
                            # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                            qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                    
                            if qs_delta <= 10:

                                # Calculate conductive steady-state temperature as a function of depth
                                T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 
                            
                                if Uncertainty_box_fitting:
                                    # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                    T_obs_sim_base = T[np.where(z >= (z_obs_v2[-1] - z_obs_uncer_v2[-1]))]
                                    T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v2[-1] - T_obs_uncer_v2[-1])) & 
                                                                    (T_obs_sim_base <= (T_obs_v2[-1] + T_obs_uncer_v2[-1])))

                                    # If the modeled geotherm is within the temperature-depth uncertainty box
                                    if len(T_obs_sim_base_check[0]) > 0:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v2)))
                                    
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v2)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
                
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
                
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
                
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break

                                elif Uncertainty_box_fitting == False:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs_v2)))
                            
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs_v2)):
                                        T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
        
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
        
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
        
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        # If there's simulation result -> then find the good fit results
                        if ind_good_len > 0:
                
                            # Find the good fit simulation results
                            good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                  qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                  moderatefit)
    
                            # Export mean good fit; calculate their R2 and linear geotherms
                            # Calculate R2
                            R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                               good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                               T_20km, Crustal_T, Uncer_T, 
                                                                                                               4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                               good_qs_model, good_Hr_total, good_qm, 
                                                                                                               With_or_withoutD95_mask)

                        # If no result
                        elif ind_good_len == 0:
                            # Save result as NaN at each bin
                            Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                      Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)

                    elif len(z_obs) == 4:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, 2, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the fitting model now
                        # Loop n times depending on the 'Iteration' parameter
                        for i in range(Iteration):       
                    
                            # Make random thermal properties
                            if Run_LAB:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
            
                            else:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
        
                            # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                            qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                            
                            if qs_delta <= 10:

                                # Calculate conductive steady-state temperature as a function of depth
                                T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 

                                if Uncertainty_box_fitting:
                                    # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                    T_obs_sim_mid = T[np.where(z >= (z_obs_v2[1] - z_obs_uncer_v2[1]))]
                                    T_obs_sim_base = T[np.where(z >= (z_obs_v2[-1] - z_obs_uncer_v2[-1]))]
                                    T_obs_sim_mid_check = np.where((T_obs_sim_mid >= (T_obs_v2[1] - T_obs_uncer_v2[1])) & 
                                                                    (T_obs_sim_mid <= (T_obs_v2[1] + T_obs_uncer_v2[1])))
                                    T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v2[-1] - T_obs_uncer_v2[-1])) & 
                                                                    (T_obs_sim_base <= (T_obs_v2[-1] + T_obs_uncer_v2[-1])))

                                    # If the modeled geotherm is within the temperature-depth uncertainty box
                                    if (len(T_obs_sim_mid_check[0]) > 0) and len(T_obs_sim_base_check[0]) > 0:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v2)))
                                    
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v2)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
                
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
                
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
                
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break

                                elif Uncertainty_box_fitting == False:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs_v2)))
                            
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs_v2)):
                                        T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
        
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
        
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
        
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        # If there's simulation result -> then find the good fit results
                        if ind_good_len > 0:
                
                            # Find the good fit simulation results
                            good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                  qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                  moderatefit)
    
                            # Export mean good fit; calculate their R2 and linear geotherms
                            # Calculate R2
                            R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                               good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                               T_20km, Crustal_T, Uncer_T, 
                                                                                                               3, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                               good_qs_model, good_Hr_total, good_qm, 
                                                                                                               With_or_withoutD95_mask)
                        
                        # If no result
                        elif ind_good_len == 0:
                            # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                            index = [0, -1]
                            T_obs_v3 = np.array(T_obs_v2)[index]
                            z_obs_v3 = np.array(z_obs_v2)[index]
                            T_obs_uncer_v3 = np.array(T_obs_uncer_v2)[index]
                            z_obs_uncer_v3 = np.array(z_obs_uncer_v2)[index]

                            # Run the fitting model now
                            # Loop n times depending on the 'Iteration' parameter
                            for i in range(Iteration):       
                        
                                # Make random thermal properties
                                if Run_LAB:
                                    T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
            
                                else:
                                    T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
            
                                # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                                qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                        
                                if qs_delta <= 10:

                                    # Calculate conductive steady-state temperature as a function of depth
                                    T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 
    
                                    if Uncertainty_box_fitting:
                                        # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                        T_obs_sim_base = T[np.where(z >= (z_obs_v3[-1] - z_obs_uncer_v3[-1]))]
                                        T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v3[-1] - T_obs_uncer_v3[-1])) & 
                                                                        (T_obs_sim_base <= (T_obs_v3[-1] + T_obs_uncer_v3[-1])))
    
                                        # If the modeled geotherm is within the temperature-depth uncertainty box
                                        if len(T_obs_sim_base_check[0]) > 0:
                                            # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                            T_obs_sim = np.zeros((len(z_obs_v3)))
                                        
                                            # Loop through the length of the empty list
                                            for ii in range(len(z_obs_v3)):
                                                T_obs_sim[ii] = T[np.where(z == z_obs_v3[ii])]   # Find the temperature from the simulation at the observed depth
                    
                                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                            evaluator = RegressionMetric(T_obs_v3, T_obs_sim)
                                            GOF2 = evaluator.normalized_root_mean_square_error()
                    
                                            # Append the simulation results to empty arrays
                                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                             k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                             hr, T, H0, k, qm, Hc, goodfit)
                    
                                            # ***If the amount of good fit is more user setting, break the loop***
                                            if ind_good_len >= Max_goodfit_profile:
                                                break
    
                                    elif Uncertainty_box_fitting == False:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v3)))
                                
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v3)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v3[ii])]   # Find the temperature from the simulation at the observed depth
            
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v3, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
            
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
            
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break
    
                            # If there's simulation result -> then find the good fit results
                            if ind_good_len > 0:
                    
                                # Find the good fit simulation results
                                good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                      qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                      moderatefit)
    
                                # Export mean good fit; calculate their R2 and linear geotherms
                                # Calculate R2
                                R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                                   good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                                   T_20km, Crustal_T, Uncer_T, 
                                                                                                                   4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                                   good_qs_model, good_Hr_total, good_qm, 
                                                                                                                   With_or_withoutD95_mask)
                            
                            # If no result
                            elif ind_good_len == 0:
                                # Save result as NaN at each bin
                                Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                          Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)
            
            # When basal boundary condition is at Moho
            elif (Run_LAB == False) and (Run_Moho) and ('Qs' in condition_indices_v2) and \
                 ('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2) and \
                 (('D95' in condition_indices_v2) or ('Curie_depth' in condition_indices_v2)):
                
                # Set two arrays for temperature and depth observations based on active datasets
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr()

                # Append D95 depth and temperature, and their uncertainties to the observed list
                if 'D95' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, D95_temp, D95_depth, 
                                                                            D95_temp_uncer, D95_depth_uncer)

                # Append Curie depth and temperature, and their uncertainties to the observed list
                if 'Curie_depth' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Curie_temp, Curie_depth, 
                                                        Curie_temp_uncer, Curie_depth_uncer)
                
                # Append Moho constraint to the observed list
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Moho_T, Moho_z, 
                                    Moho_T_uncer, Moho_z_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                hr_range = np.array([0, Moho_z])                  # e-folding distance (radiogenic heat decay length scale); m
                    
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m

                # Make empty arrays to store results later
                T_sim, fit_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = make_empty_arr(Iteration, z)

                # Run the fitting model now
                # Loop n times depending on the 'Iteration'
                for i in range(Iteration):       
                
                    # Make random thermal properties
                    if Run_LAB:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)

                    else:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)

                    # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                    qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs) 
                    
                    if qs_delta <= 10:

                        # Calculate conductive steady-state temperature as a function of depth
                        T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 
                        
                        if Uncertainty_box_fitting:
                            # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                            if len(z_obs) == 2:
                                T_obs_sim_base = T[np.where((z >= (z_obs[-1] - z_obs_uncer[-1])))]
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))

                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if len(T_obs_sim_base_check[0]) > 0:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
            
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break
                            
                            elif len(z_obs) == 3:
                                # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                T_obs_sim_mid = T[np.where((z >= (z_obs[1] - z_obs_uncer[1])) & (z <= (z_obs[1] + z_obs_uncer[1])))]
                                T_obs_sim_base = T[np.where(z >= (z_obs[-1] - z_obs_uncer[-1]))]
                                T_obs_sim_mid_check = np.where((T_obs_sim_mid >= (T_obs[1] - T_obs_uncer[1])) & 
                                                              (T_obs_sim_mid <= (T_obs[1] + T_obs_uncer[1])))
                                T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                               (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))

                                # If the modeled geotherm is within the temperature-depth uncertainty box
                                if (len(T_obs_sim_mid_check[0]) > 0) and (len(T_obs_sim_base_check[0]) > 0):
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs)))
                                
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs)):     
                                        T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
            
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
            
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
            
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        elif Uncertainty_box_fitting == False:
                            # Make an empty list to find the corresponding temperature at all depth constraints
                            T_obs_sim = np.zeros((len(z_obs)))
                        
                            # Loop through the length of the empty list
                            for ii in range(len(z_obs)):     
                                T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
    
                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                            evaluator = RegressionMetric(T_obs, T_obs_sim)
                            GOF2 = evaluator.normalized_root_mean_square_error()
    
                            # Append the simulation results to empty arrays
                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                             k_array, qm_array, Hr_total_array, GOF2, 
                                                                                             hr, T, H0, k, qm, Hc, goodfit)
    
                            # ***If the amount of good fit is more user setting, break the loop***
                            if ind_good_len >= Max_goodfit_profile:
                                break

                # If there's simulation result -> then find the good fit results
                if ind_good_len > 0:
            
                    # Find the good fit simulation resultss
                    good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                          qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                          moderatefit)

                    # Export mean good fit; calculate their R2 and linear geotherms
                    # Calculate R2
                    R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                       good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                       T_20km, Crustal_T, Uncer_T, 
                                                                                                       1, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                       good_qs_model, good_Hr_total, good_qm, 
                                                                                                       With_or_withoutD95_mask)

                # If output has no result -> run the model without mid-crustal constraint
                elif ind_good_len == 0:
                    if len(z_obs) == 2:
                        # Save result as NaN at each bin
                        Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                  Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)

                    elif len(z_obs) == 3:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the fitting model now
                        # Loop n times depending on the 'Iteration' parameter
                        for i in range(Iteration):       

                            # Make random thermal properties
                            if Run_LAB:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)
        
                            else:
                                T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)
        
                            # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                            qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                    
                            if qs_delta <= 10:

                                # Calculate conductive steady-state temperature as a function of depth
                                T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 

                                if Uncertainty_box_fitting:
                                    # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                                    T_obs_sim_base = T[np.where(z >= (z_obs_v2[-1] - z_obs_uncer_v2[-1]))]
                                    T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs_v2[-1] - T_obs_uncer_v2[-1])) & 
                                                                    (T_obs_sim_base <= (T_obs_v2[-1] + T_obs_uncer_v2[-1])))

                                    # If the modeled geotherm is within the temperature-depth uncertainty box
                                    if len(T_obs_sim_base_check[0]) > 0:
                                        # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                        T_obs_sim = np.zeros((len(z_obs_v2)))
                                    
                                        # Loop through the length of the empty list
                                        for ii in range(len(z_obs_v2)):
                                            T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
                
                                        # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                        evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                        GOF2 = evaluator.normalized_root_mean_square_error()
                
                                        # Append the simulation results to empty arrays
                                        fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                         k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                         hr, T, H0, k, qm, Hc, goodfit)
                
                                        # ***If the amount of good fit is more user setting, break the loop***
                                        if ind_good_len >= Max_goodfit_profile:
                                            break

                                elif Uncertainty_box_fitting == False:
                                    # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                    T_obs_sim = np.zeros((len(z_obs_v2)))
                            
                                    # Loop through the length of the empty list
                                    for ii in range(len(z_obs_v2)):
                                        T_obs_sim[ii] = T[np.where(z == z_obs_v2[ii])]   # Find the temperature from the simulation at the observed depth
        
                                    # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                    evaluator = RegressionMetric(T_obs_v2, T_obs_sim)
                                    GOF2 = evaluator.normalized_root_mean_square_error()
        
                                    # Append the simulation results to empty arrays
                                    fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                     k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                     hr, T, H0, k, qm, Hc, goodfit)
        
                                    # ***If the amount of good fit is more user setting, break the loop***
                                    if ind_good_len >= Max_goodfit_profile:
                                        break

                        # If there's simulation result -> then find the good fit results
                        if ind_good_len > 0:
                
                            # Find the good fit simulation results
                            good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                                  qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                                  moderatefit)
        
                            # Export mean good fit; calculate their R2 and linear geotherms
                            # Calculate R2
                            R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                               good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                               T_20km, Crustal_T, Uncer_T, 
                                                                                                               4, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                               good_qs_model, good_Hr_total, good_qm, 
                                                                                                               With_or_withoutD95_mask)

                        # If no result
                        elif ind_good_len == 0:
                            # Save result as NaN at each bin
                            Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                                      Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)

            # When basal boundary condition is at Moho
            elif (Run_LAB == False) and (Run_Moho) and ('Qs' in condition_indices_v2) and \
                 ('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2):
                
                # Set two arrays for temperature and depth observations based on active datasets
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr()
                
                # Append Moho constraint to the observed list
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, 
                                                                        Moho_T, Moho_z, Moho_T_uncer, Moho_z_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                hr_range = np.array([0, Moho_z])                  # e-folding distance (radiogenic heat decay length scale); m
                    
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m

                # Make empty arrays to store results later
                T_sim, fit_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = make_empty_arr(Iteration, z)

                # Run the fitting model now
                # Loop n times depending on the 'Iteration'
                for i in range(Iteration):       
                
                    # Make random thermal properties
                    if Run_LAB:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, LAB_temp = LAB_temp)

                    else:
                        T0, k, hr, H0, qm = rand_thermalparameter(Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range = qm_range)

                    # Calculate Geothermal gradient; Turcotte and Schubert, 2014
                    qs_array, Hc, qs_delta, qs_model = calculate_T(i, H0, hr, k, z, qm, qs_array, Qs)
                    
                    if qs_delta <= 10:
                        # Calculate conductive steady-state temperature as a function of depth
                        T = T0 + ((qm * z) / (k)) + ((((qs_model - qm) * hr) / (k)) * (1 - np.exp(- (z / hr)))) 
                    
                        if Uncertainty_box_fitting:
                            # Make sure the modeled geotherms if within the uncertainty temperature-depth box of constraint data
                            T_obs_sim_base = T[np.where((z >= (z_obs[-1] - z_obs_uncer[-1])))]
                            T_obs_sim_base_check = np.where((T_obs_sim_base >= (T_obs[-1] - T_obs_uncer[-1])) & \
                                                           (T_obs_sim_base <= (T_obs[-1] + T_obs_uncer[-1])))

                            # If the modeled geotherm is within the temperature-depth uncertainty box
                            if len(T_obs_sim_base_check[0]) > 0:
                                # Make an empty list to find the corresponding temperature at the surface, D95, and Moho depth
                                T_obs_sim = np.zeros((len(z_obs)))
                            
                                # Loop through the length of the empty list
                                for ii in range(len(z_obs)):     
                                    T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
        
                                # Get the goodness of fit; Compare between observed temperature and simulation temperature
                                evaluator = RegressionMetric(T_obs, T_obs_sim)
                                GOF2 = evaluator.normalized_root_mean_square_error()
        
                                # Append the simulation results to empty arrays
                                fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                                 k_array, qm_array, Hr_total_array, GOF2, 
                                                                                                 hr, T, H0, k, qm, Hc, goodfit)
        
                                # ***If the amount of good fit is more user setting, break the loop***
                                if ind_good_len >= Max_goodfit_profile:
                                    break

                        elif Uncertainty_box_fitting == False:
                            # Make an empty list to find the corresponding temperature at all depth constraints
                            T_obs_sim = np.zeros((len(z_obs)))

                            # Loop through the length of the empty list
                            for ii in range(len(z_obs)):     
                                T_obs_sim[ii] = T[np.where(z == z_obs[ii])]   # Find the temperature from the simulation at the observed depth
    
                            # Get the goodness of fit; Compare between observed temperature and simulation temperature
                            evaluator = RegressionMetric(T_obs, T_obs_sim)
                            GOF2 = evaluator.normalized_root_mean_square_error()
    
                            # Append the simulation results to empty arrays
                            fit_array, hr_array, T_sim, H0_array, k_array, qm_array, Hr_total_array, ind_good, ind_good_len = append_result(i, fit_array, hr_array, T_sim, H0_array, 
                                                                                             k_array, qm_array, Hr_total_array, GOF2, 
                                                                                             hr, T, H0, k, qm, Hc, goodfit)
    
                            # ***If the amount of good fit is more user setting, break the loop***
                            if ind_good_len >= Max_goodfit_profile:
                                break

                # If there's simulation result -> then find the good fit results
                if ind_good_len > 0:
            
                    # Find the good fit simulation results
                    good_T, good_T_mean, good_hr, good_k, good_qm, good_H0, good_qs_model, good_Hr_total, moderate_T = find_fit(fit_array, goodfit, T_sim, hr_array, k_array, 
                                                                                          qm_array, H0_array, qs_array, Hr_total_array, 
                                                                                          moderatefit)

                    # Export mean good fit; calculate their R2 and linear geotherms
                    # Calculate R2
                    R2, dTdz, dTdz_250_max, T_20km, Crustal_T, Uncer_T, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_result(i_y, i_x, z_obs, T_obs, z, good_T, 
                                                                                                       good_T_mean, R2, dTdz, dTdz_250_max, 
                                                                                                       T_20km, Crustal_T, Uncer_T, 
                                                                                                       1, Qs_model, Qc_model, Qm_model, Qc_Qs, 
                                                                                                       good_qs_model, good_Hr_total, good_qm, 
                                                                                                       With_or_withoutD95_mask)

                # If output has no result -> run the model without mid-crustal constraint
                elif ind_good_len == 0:
                    # Save result as NaN at each bin
                    Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask = save_nan_result(i_y, i_x, Crustal_T, Uncer_T, R2, dTdz, dTdz_250_max, T_20km, Qs_model, 
                                                              Qc_model, Qm_model, Qc_Qs, With_or_withoutD95_mask)

    # Replace 0 with NaN
    R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs = zero2nan(R2, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs)

    ## Save 3D thermal model results as NetCDF file
    # Create an empty folder to store modeling results
    if (Run_D95) and (quadtree):        # If quadtree setting is on
        # Define folder name
        crustal_T_folder = f'Best_T_mean_{minimum_pixel_size}_min{min_EQ_cutoff}_best{goodfit}_quad_{Iteration}_{start_time}'

    elif (Run_D95) and (quadtree == False):     # If quadtree setting is off
        # Define folder name
        crustal_T_folder = f'Best_T_mean_{minimum_pixel_size}_min{min_EQ_cutoff}_best{goodfit}_fixed_{Iteration}_{start_time}'
    elif Run_D95 == False:     # If D95 is off
        # Define folder name
        crustal_T_folder = f'Best_T_mean_{minimum_pixel_size}_best{goodfit}_{Iteration}_{start_time}'

    # Create empty folders 
    os.makedirs(crustal_T_folder, exist_ok = True)

    # Save 3D thermal model results as NetCDF file
    padded_Crustal_T, lon_dim, lat_dim, max_z = store_3darr(Crustal_T)
    padded_Uncer_T, lon_dim, lat_dim, max_z = store_3darr(Uncer_T)
    print(max_z)
    
    # If the heat diffusion option is on
    if Diffusion_2D:
        padded_Crustal_T_diffuse = diffusion_2d(padded_Crustal_T, minimum_pixel_size_deg, Diffusion_time, max_z)
        padded_Uncer_T_diffuse = diffusion_2d(padded_Uncer_T, minimum_pixel_size_deg, Diffusion_time, max_z)

        T_20km_diffuse = padded_Crustal_T_diffuse[:, :, 20]

    # Make an array to store the latitude and longitude of the center of each pixel
    lat_arr_center = np.linspace((lat_max - (minimum_pixel_size_deg / 2)), 
                                ((lat_max - (minimum_pixel_size_deg * lat_dim)) + (minimum_pixel_size_deg / 2)), lat_dim)
    lon_arr_center = np.linspace((lon_min + (minimum_pixel_size_deg / 2)),
                                ((lon_min + (minimum_pixel_size_deg * lon_dim)) - (minimum_pixel_size_deg / 2)), lon_dim)
    
    # If quadtree setting is on
    if (Run_D95) and (quadtree):
        # Create NetCDF file
        nc_file = Dataset(f'{crustal_T_folder}/best_T_mean_{minimum_pixel_size}_min{min_EQ_cutoff}_best35_quad_{Iteration}_{start_time}.nc',
                    'w', format = 'NETCDF4')
    # If quadtree setting is off
    elif (Run_D95) and (quadtree == False):
        # Create NetCDF file
        nc_file = Dataset(f'{crustal_T_folder}/best_T_mean_{minimum_pixel_size}_min{min_EQ_cutoff}_best35_fixed_{Iteration}_{start_time}.nc',
                    'w', format = 'NETCDF4')
    elif Run_D95 == False:
        # Create NetCDF file
        nc_file = Dataset(f'{crustal_T_folder}/best_T_mean_{minimum_pixel_size}_best35_{Iteration}_{start_time}.nc',
                    'w', format = 'NETCDF4')

    # Define file dimensions
    nc_file.createDimension('longitude', lon_dim)                 # Define longitude dimension (x direction)
    nc_file.createDimension('latitude', lat_dim)                  # Define latitude dimension (y direction)
    nc_file.createDimension('depth', max_z)                       # Define depth dimension (z direction)

    # Create variables
    Lon_var = nc_file.createVariable('longitude', 'f4', ('longitude'))
    Lat_var = nc_file.createVariable('latitude', 'f4', ('latitude'))
    Dep_var = nc_file.createVariable('depth', 'f4', ('depth'))
    Temperature_var = nc_file.createVariable('Temperature', 'f4', ('latitude', 'longitude', 'depth'))
    Temperature_uncer_var = nc_file.createVariable('Temperature_uncertainty', 'f4', ('latitude', 'longitude', 'depth'))
    if Diffusion_2D:
        Diffused_Temperature_var = nc_file.createVariable('Diffused_Temperature', 'f4', ('latitude', 'longitude', 'depth'))
        T_20km_diffuse_var = nc_file.createVariable('Temperature_at_20km_diffuse', 'f4', ('latitude', 'longitude'))
        Diffused_T_uncer_var = nc_file.createVariable('Diffused_temperature_uncertainty', 'f4', ('latitude', 'longitude', 'depth'))
    Qs_var = nc_file.createVariable('Surface_heat_flow', 'f4', ('latitude', 'longitude'))
    if Run_D95:
        D95_var = nc_file.createVariable('D95', 'f4', ('latitude', 'longitude'))
        D95_uncer_var = nc_file.createVariable('D95_uncertainty', 'f4', ('latitude', 'longitude'))
    if Run_Curie:
       Curie_var = nc_file.createVariable('Curie_depth', 'f4', ('latitude', 'longitude'))    
    if Run_Moho:
        Mohoz_var = nc_file.createVariable('Crustal_thickness', 'f4', ('latitude', 'longitude'))
        MohoT_var = nc_file.createVariable('Moho_temperature', 'f4', ('latitude', 'longitude'))
    if Run_LAB:
        LAB_var = nc_file.createVariable('LAB_depth', 'f4', ('latitude', 'longitude'))
    dTdz_var = nc_file.createVariable('Crustal_dTdz', 'f4', ('latitude', 'longitude'))
    dTdz_250_max_var = nc_file.createVariable('dTdz_250_max', 'f4', ('latitude', 'longitude'))
    T_20km_var = nc_file.createVariable('Temperature_at_20km', 'f4', ('latitude', 'longitude'))
    R2_var = nc_file.createVariable('R2', 'f4', ('latitude', 'longitude'))
    With_or_withoutD95_mask_var = nc_file.createVariable('D95_mask', 'f4', ('latitude', 'longitude'))
    Qs_model_var = nc_file.createVariable('Modeled_surface_heat_flow', 'f4', ('latitude', 'longitude'))
    Qc_model_var = nc_file.createVariable('Modeled_radiogenic_heat_flow', 'f4', ('latitude', 'longitude'))
    Qm_model_var = nc_file.createVariable('Modeled_mantle_heat_flow', 'f4', ('latitude', 'longitude'))
    Qc_Qs_var = nc_file.createVariable('Qc_Qs', 'f4', ('latitude', 'longitude'))

    # Create the CRS variable
    crs_var = nc_file.createVariable('crs', np.int8, ())
    crs_var.standard_name = 'crs'
    crs_var.grid_mapping_name = 'latitude_longitude'
    crs_var.crs_wkt = ("GEOGCS['GCS_WGS_1984',DATUM['D_WGS_1984',"
                      "SPHEROID['WGS_1984',6378137.0,298.257223563]],"
                      "PRIMEM['Greenwich',0.0],"
                      "UNIT['Degree',0.0174532925199433]]")

    # Assign data to NetCDF file varaibles
    Lat_var[:] = lat_arr_center                                       # Latitude (center of pixel)
    Lon_var[:] = lon_arr_center                                       # Longitude (center of pixel)
    depth_arr = np.arange(0, max_z, 1)                                # Km depth array
    Dep_var[:] = depth_arr                                            # Depth
    if Diffusion_2D:
        Diffused_Temperature_var[:, :, :] = padded_Crustal_T_diffuse  # 3D thermal model results with static heat diffusion
        Diffused_T_uncer_var[:, :, :] = padded_Uncer_T_diffuse        # 3D thermal model uncertainty with static heat diffusion
        T_20km_diffuse_var[:, :] = T_20km_diffuse                     # Temperature at 20km depth (diffused)
    Temperature_var[:, :, :] = padded_Crustal_T                       # 3D thermal model results
    Temperature_uncer_var[:, :, :] = padded_Uncer_T_diffuse           # 3D thermal model uncertainty results
    Qs_var[:, :] = hf                                                 # Surface heat flow
    if Run_D95:
        D95_var[:, :] = D_depth                                       # D95
        D95_uncer_var[:, :] = D95_uncer                               # D95 uncertainty
    if Run_Curie:
        Curie_var[:, :] = Curie_depth_arr                             # Curie depth
    if Run_Moho:
        Mohoz_var[:, :] = zm_arr                                      # Crustal thickness
        MohoT_var[:, :] = Moho_T_arr                                  # Moho temperature
    if Run_LAB:
        LAB_var[:, :] = LAB_arr                                       # LAB depth
    dTdz_var[:, :] = dTdz                                             # Crustal scale geothermal gradient
    dTdz_250_max_var[:, :] = dTdz_250_max                             # Maximum geothermal gradient from 0 to 250 °C
    T_20km_var[:, :] = T_20km                                         # Temperature at 20km depth
    R2_var[:, :] = R2                                                 # Coefficient of determination
    With_or_withoutD95_mask_var[:, :] = With_or_withoutD95_mask       # Mask to determine if thermal profile is constrained with D95 or not
    Qs_model_var[:, :] = Qs_model                                     # Modeled surface heat flow
    Qc_model_var[:, :] = Qc_model                                     # Modeled radiogenic heat flow
    Qm_model_var[:, :] = Qm_model                                     # Modeled mantle heat flow
    Qc_Qs_var[:, :] = Qc_Qs                                           # Qc / Qs
    
    # Add metadata to each variable layer
    Lat_var.units  = 'degrees_north'
    Lon_var.units  = 'degrees_east'
    Dep_var.units = 'km'

    Temperature_var.long_name = 'Temperature'
    Temperature_var.units  = '°C'
    Temperature_var.grid_mapping = 'crs'

    Temperature_uncer_var.long_name = 'Temperature uncertainty'
    Temperature_uncer_var.units  = '°C'
    Temperature_uncer_var.grid_mapping = 'crs'

    if Diffusion_2D: 
        Diffused_Temperature_var.long_name = 'Temperature with static heat diffusion'
        Diffused_Temperature_var.units  = '°C'
        Diffused_Temperature_var.grid_mapping = 'crs'

        T_20km_diffuse_var.long_name = 'Temperature at 20km depth (statically diffused)'
        T_20km_diffuse_var.units  = '°C'
        T_20km_diffuse_var.grid_mapping = 'crs'
        
        Diffused_T_uncer_var.long_name = 'Temperature uncertainty with static heat diffusion'
        Diffused_T_uncer_var.units  = '°C'
        Diffused_T_uncer_var.grid_mapping = 'crs'

    Qs_var.long_name = 'Surface heat flow'
    Qs_var.units  = 'mW m-2'
    Qs_var.grid_mapping = 'crs'

    if Run_D95:
        D95_var.long_name = 'Seismogenic thickness'
        D95_var.units  = 'km'
        D95_var.grid_mapping = 'crs'

        D95_uncer_var.long_name = 'Seismogenic thickness uncertainty'
        D95_uncer_var.units  = 'km'
        D95_uncer_var.grid_mapping = 'crs'

    if Run_Curie:
        Curie_var.long_name = 'Curie depth'
        Curie_var.units = 'km'
        Curie_var.grid_mapping = 'crs'

    if Run_Moho:
        Mohoz_var.long_name = 'Crustal thickness'
        Mohoz_var.units  = 'km'
        Mohoz_var.grid_mapping = 'crs'
    
        MohoT_var.long_name = 'Moho temperature'
        MohoT_var.units  = '°C'
        MohoT_var.grid_mapping = 'crs'

    if Run_LAB:
        LAB_var.long_name = 'Lithosphere-asthenosphere boundary depth'
        LAB_var.units  = 'km'
        LAB_var.grid_mapping = 'crs'
        
    dTdz_var.long_name = 'Crustal scale geothermal gradient'
    dTdz_var.units  = '°C km-1'
    dTdz_var.grid_mapping = 'crs'

    dTdz_250_max_var.long_name = 'Maximum geothermal gradient from surface to depth at 250°C'
    dTdz_250_max_var.units  = '°C km-1'
    dTdz_250_max_var.grid_mapping = 'crs'

    T_20km_var.long_name = 'Temperature at 20km depth'
    T_20km_var.units  = '°C'
    T_20km_var.grid_mapping = 'crs'

    R2_var.long_name = 'Coefficient of determination'
    R2_var.units  = 'unitless'
    R2_var.grid_mapping = 'crs'

    With_or_withoutD95_mask_var.long_name = 'Mask of number of constraints being used'
    With_or_withoutD95_mask_var.details = '(1 = all constraints; 2 = all constraints except one; 3 = all constraints except two;4 is with only one constrain'
    With_or_withoutD95_mask_var.units  = 'unitless'
    With_or_withoutD95_mask_var.grid_mapping = 'crs'

    Qs_model_var.long_name = 'Modeled surface heat flow'
    Qs_model_var.units = 'mW m-2'
    Qs_model_var.grid_mapping = 'crs'

    Qc_model_var.long_name = 'Modeled radiogenic heat flow'
    Qc_model_var.units = 'mW m-2'
    Qc_model_var.grid_mapping = 'crs'

    Qm_model_var.long_name = 'Modeled mantle heat flow'
    Qm_model_var.units = 'mW m-2'
    Qm_model_var.grid_mapping = 'crs'

    Qc_Qs_var.long_name = 'Ratio of radiogenic heat flow and surface heat flow'
    Qc_Qs_var.units = 'unitless'
    Qc_Qs_var.grid_mapping = 'crs'

    # Add model boundary metadata
    nc_file.geospatial_lat_min = lat_min
    nc_file.geospatial_lat_max = lat_max
    nc_file.geospatial_lon_min = lon_min
    nc_file.geospatial_lon_max = lon_max
    nc_file.geospatial_lat_resolution = minimum_pixel_size_deg
    nc_file.geospatial_lon_resolution = minimum_pixel_size_deg
    nc_file.geospatial_lon_units = 'degree'
    nc_file.geospatial_lat_units = 'degree'
    
    # Make a model boundary polygon in WKT format
    nc_file.geospatial_bounds = f'POLYGON(({lon_min} {lat_min}, {lon_max} {lat_min}, {lon_max} {lat_max}, {lon_min} {lat_max}, {lon_min} {lat_min}))' 

    # Add model metadata
    nc_file.Authors = """Lee, T.; Affiliation: Nevada Bureau of Mines and Geology, UNR; Department of Geological Sciences and Engineering, UNR
    Zuza, A. V.; Affiliation: Nevada Bureau of Mines and Geology, UNR
    Trugman, T. D.; Affiliation: Nevada Seismological Laboratory, UNR
    Vlaha, D. R.; Affiliation: Nevada Bureau of Mines and Geology, UNR; Department of Geological Sciences and Engineering, UNR
    Xu, X; Affiliation: China Aero Geophysical Survey and Remote Sensing Center for Natural Resources, China Geological Survey
    Cao, W.; Affiliation: Department of Geological Sciences and Engineering, UNR"""

    nc_file.Corr_Author = 'Terry Lee'
    nc_file.Corr_author_contact = 'terrywaihol@unr.edu'                               
    nc_file.Date_created = start_time                                                    
    nc_file.Project = 'Continental Lithopshere Thermal Model (CLTM)'                 
    nc_file.description = 'This dataset contains 3D volume of continental geotherms, D95 result, and relevant temperature constraints.'
    nc_file.references = 'Lee et al., 2025. Building a thermal model of the continental lithosphere: Implications for solid Earth processes and beyond.'
    nc_file.Time_of_Creation = f'{start_time}'

    nc_file.close()

    ## Creating an output config file
    if Run_D95 and quadtree:
        output_config(start_time, lat_max, lat_min, lon_max, lon_min, Run_D95, Run_Curie, Run_Moho, Run_LAB, maximum_pixel_size, quadtree, 
                      Iteration, T0_range, k_range, H0_range, qm_range, goodfit, moderatefit, D95_T_config, Max_goodfit_profile, LAB_T_config, 
                      Uncertainty_box_fitting, Diffusion_2D, Diffusion_time, crustal_T_folder, min_EQ_cutoff = min_EQ_cutoff, 
                      fixed_pixel_size = fixed_pixel_size)

    else:
        output_config(start_time, lat_max, lat_min, lon_max, lon_min, Run_D95, Run_Curie, Run_Moho, Run_LAB, maximum_pixel_size, quadtree, 
              Iteration, T0_range, k_range, H0_range, qm_range, goodfit, moderatefit, D95_T_config, Max_goodfit_profile, LAB_T_config, 
              Uncertainty_box_fitting, Diffusion_2D, Diffusion_time, crustal_T_folder)
        
    # Get current time
    end_time = get_time('end')

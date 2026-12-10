def cltm(fname_config_file):

    ## Import the modules that the model will use
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from osgeo import gdal, osr
    from scipy import integrate
    import configparser
    import os
    from tqdm import tqdm
    from datetime import datetime
    from netCDF4 import Dataset
    from scipy.stats import chi2
    import matplotlib as mpl

    ## Import dependent functions
    from Get_time import get_time
    from Read_config import read_config_D95, read_config
    from Parse_config import parse_geobound, parse_constraintselection, parse_d95, parse_inputuncertainty, \
                             parse_inputdata, parse_modelparameters
    from Model_extent import extent
    from resample_tif import resample_tif
    from D95 import read_EQ, bootstrap_uncer, d95_quad, d95_fix, d95_fix_tif
    from Run_ThermalModel import ini_thermalmodel, make_empty_arr, make_obs_arr, append_obs_arr, obs_list2arr, \
                                 zero2nan, store_3darr, diffusion_2d, determine_chi2_cutoff, Find_goodfit, \
                                 get_normalized_L, get_T_result, get_parameters_result, save_result_1, save_result_2, save_result_3, \
                                 save_result_4, save_nan_result_1, save_nan_result_2, save_nan_result_3, run_mc_fit_vectorized
    from make_output_config import output_config
    
    # Get current time as model start time
    start_time = get_time('start')

    # Parse config to see if it runs D95 or not
    Run_D95, config = read_config_D95(fname_config_file)

    # get config
    if Run_D95:
        GeographicBoundary, ConstraintSelection, D95, InputUncertainty, InputData, ModelParameters = read_config(config, Run_D95)

    else:
        GeographicBoundary, ConstraintSelection, InputUncertainty, InputData, ModelParameters = read_config(config, Run_D95)

##*********************************************************************************************************************************##
    ## Accessing parameters from each section:
    # Model boundary parameters
    lat_max, lat_min, lon_max, lon_min, fixed_pixel_size = parse_geobound(GeographicBoundary)

    # Select to use which temperature-depth constraints
    Run_Ts, Run_D95, Run_Curie, Run_Moho, Run_LAB = parse_constraintselection(ConstraintSelection)

    # D95 modeling parameters
    if Run_D95:
        fname_EQ_catalog, min_EQ_cutoff, quadtree, maximum_pixel_size = parse_d95(D95)

    # Input uncertainty for thermal model
    Ts_uncer_variable, Ts_uncer, D95_T_uncer_variable, D95_T_uncer, Curie_z_uncer_variable, Curie_z_uncer_fix, \
    Curie_T_uncer, Mohoz_uncer_variable, Mohoz_uncer, MohoT_uncer_variable, MohoT_uncer = parse_inputuncertainty(InputUncertainty)

    # Input constraints for thermal model
    fname_Ts, fname_Ts_uncer, fname_heatflow, fname_D95_T_uncer, fname_Curie_z, \
    fname_Curie_z_uncer, fname_MohoT, fname_MohoT_uncer, fname_Mohoz, fname_Mohoz_uncer, fname_LAB = parse_inputdata(InputData)

    # Thermal model parameter
    D95_T_config, Curie_depth_T, Qs_cutoff, Iteration, T0_range, k_range, H0_range, qm_range, LAB_T_range, \
    Diffusion_2D, Diffusion_time = parse_modelparameters(ModelParameters)
##*********************************************************************************************************************************##
    
##*********************************************************************************************************************************##
    ## Here, set the model geographic extents
    if Run_D95:
        if quadtree:
            # Define quadtree resolution
            maximum_pixel_size_deg, minimum_pixel_size, minimum_pixel_size_deg = extent(maximum_pixel_size, Run_D95, quadtree = quadtree)
        else:
            # Define fixed resolution
            maximum_pixel_size_deg, minimum_pixel_size, minimum_pixel_size_deg = extent(fixed_pixel_size, Run_D95)
    else:
        # Define fixed resolution
        maximum_pixel_size_deg, minimum_pixel_size, minimum_pixel_size_deg = extent(fixed_pixel_size, Run_D95)
##*********************************************************************************************************************************##

##*********************************************************************************************************************************##
    ## Resample input dataset
    ## Resample heat flow
    hf = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_heatflow)

    # Define grid shape
    shape = np.shape(hf)

    ## Resample surface temperature
    if Run_Ts:
        Ts_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Ts)
        if Ts_uncer_variable:
            # Surface temperature uncertainty
            Ts_uncer_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Ts_uncer)

    ## Resample D95 temperature uncertainty
    if Run_D95 and D95_T_uncer_variable:
        # D95 temperature uncertainty
        D95_T_uncer_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_D95_T_uncer)

    ## Resample Curie depth data
    if Run_Curie:
        # Curie depth
        Curie_depth_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Curie_z)
        if Curie_z_uncer_variable:
            # Curie depth uncertainty
            Curie_depth_uncer_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Curie_z_uncer)

    ## Resample Moho data
    if Run_Moho:
        # Moho temperature
        Moho_T_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_MohoT)
        if MohoT_uncer_variable:
            # Moho temperature uncertainty
            Moho_T_uncer_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_MohoT_uncer)
        zm_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Mohoz)
        if Mohoz_uncer_variable:
            # Moho depth uncertainty
            Moho_z_uncer_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_Mohoz_uncer)

    ## Resample LAB data
    if Run_LAB: 
        LAB_arr = resample_tif(lon_min, lat_max, lon_max, lat_min, minimum_pixel_size_deg, fname_LAB)

    # Print the longitude and latitude model boundary
    print('Longitude bound:', lon_min, '°', lon_max, '°')
    print('Latitude bound:', lat_min, '°', lat_max, '°')
    print('Model resolution:', minimum_pixel_size_deg, '°')
    print('x dimension:', np.shape(hf)[1])
    print('y dimension:', np.shape(hf)[0])
    print('')
##*********************************************************************************************************************************##

##*********************************************************************************************************************************##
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
##*********************************************************************************************************************************##

##*********************************************************************************************************************************##
    ## Here prepare for thermal modeling
    # Make empty arrays to store results
    Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = ini_thermalmodel(shape)
    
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

            if Run_Ts:
                # Get Ts
                Ts = Ts_arr[i_y][i_x]              # Ts; °C

                # Get Ts uncertainty
                if Ts_uncer_variable:
                    Ts_uncer = Ts_uncer_arr[i_y][i_x] # Ts uncertainty; °C
                else:
                    Ts_uncer = D95_T_uncer             # Fixed Ts uncertainty; °C
                    
                conditions.append(~np.isnan(Ts_uncer)) # If Ts is not NaN --> True
                condition_indices.append('Ts')         # Add the index name for surface
            else:
                Ts = 10                                # Ts uncertainty; °C
                Ts_uncer = 5                           # Fixed Ts uncertainty; °C
                
            if Run_D95:
                # Get D95
                D95_depth = np.round(D_depth[i_y][i_x] * 1000, -3)         # D95; km to m and round to 1000th

                # Get D95 uncertainty
                D95_depth_uncer = np.round(D95_uncer[i_y][i_x] * 1000, -3) # D95 uncertainty; km to m and round to 1000th

                # Get D95 temperature
                D95_temp = D95_T_config                                    # D95 temperature; °C

                # Get D95 temperature uncertainty
                if D95_T_uncer_variable:
                    D95_temp_uncer = D95_T_uncer_arr[i_y][i_x]             # Spatially variable D95 temperature uncertainty; °C
                else:
                    D95_temp_uncer = D95_T_uncer                           # Fixed D95 temperature uncertainty; °C
                    
                conditions.append(~np.isnan(D95_depth_uncer))              # If D95 is not NaN --> True
                condition_indices.append('D95')                            # Add the index name for mid-crustal depth
                
            if Run_Curie:
                # Get Curie depth
                Curie_depth = np.round(Curie_depth_arr[i_y][i_x] * 1000, -3) # Curie depth; km to m and round to 1000th

                # Get Curie depth uncertainty
                if Curie_z_uncer_variable:
                    Curie_depth_uncer = Curie_depth_uncer_arr[i_y][i_x]      # Spatially variable Curie depth uncertainty; m
                else:
                    Curie_depth_uncer = Curie_z_uncer_fix                    # Fixedurie depth uncertainty; m

                # Get Curie depth temperature
                Curie_temp = Curie_depth_T                                   # Curie depth temperature; °C

                # Get Curie depth temperature uncertainty
                Curie_temp_uncer = Curie_T_uncer                             # Curie depth temperature uncertainty; °C
                
                conditions.append(~np.isnan(Curie_depth))                    # If Curie depth is not NaN --> True
                condition_indices.append('Curie_depth')                      # Add the index name for mid-crustal depth
                 
            if Run_Moho:
                # Get Moho depth
                Moho_z = np.round(zm_arr[i_y][i_x] * 1000, -3)          # Crustal thickness; km to m and round to 1000th
                
                # Get Moho depth uncertainty
                if Mohoz_uncer_variable:
                    Moho_z_uncer = Moho_z_uncer_arr                     # Spatially variable crustal thickness uncertainty; m
                else:
                    Moho_z_uncer = Mohoz_uncer                          # Fixed crustal thickness uncertainty; m

                # Get Moho depth
                Moho_T = Moho_T_arr[i_y][i_x]                          # Moho temperature; °C
                
                # Get Moho temperature uncertainty
                if MohoT_uncer_variable:
                    Moho_T_uncer = Moho_T_uncer_arr[i_y][i_x]          # Spatially variable Moho temperature uncertainty; °C
                else:
                    Moho_T_uncer = MohoT_uncer                         # Fixed Moho temperature uncertainty; °C
                
                conditions.append(~np.isnan(Moho_z))                   # If Moho depth is not NaN --> True
                condition_indices.append('Moho_z')                     # Add the index name for Moho depth
                conditions.append(~np.isnan(Moho_T))                   # If Moho temperature is not NaN --> True
                condition_indices.append('Moho_T')                     # Add the index name for Moho temperature
                
            if Run_LAB:
                LAB_depth = np.round(LAB_arr[i_y][i_x] * 1000, -3)  # LAB depth; km to m and round to 1000th
                LAB_depth_uncer = 0                                 # LAB depth uncertainty; m
                LAB_T_obs = 1300                                    # LAB temperature; °C
                LAB_T_uncer = 100                                   # LAB temperature uncertainty; °C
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
                if (Moho_z >= LAB_depth) or (Moho_T >= LAB_T_obs):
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
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr(Ts, Ts_uncer)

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
                                                                            Moho_T_uncer, Moho_z_uncer)
                    
                # Append LAB constraint to the observed list
                if Run_LAB:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, LAB_T_obs, LAB_depth,
                                                                            LAB_T_uncer, LAB_depth_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                if Run_Moho:
                    hr_range = np.array([0, Moho_z])       # e-folding distance (radiogenic heat decay length scale); m
                else:
                    hr_range = np.array([0, 30000])        # e-folding distance (radiogenic heat decay length scale); m
                
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m

            
                # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                    Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                    z, z_obs, T_obs, T_obs_uncer, Qs, Qs_cutoff, Iteration,
                    LAB_depth = LAB_depth if Run_LAB else 0)

                ## Calculate normalized likelihood (weights)
                normalized_L, valid = get_normalized_L(L_array, Iteration)

                # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                chi2_cutoff = determine_chi2_cutoff(T_obs)

                # Find amount of good fit
                good_fit = Find_goodfit(chi2_array, chi2_cutoff)
                
                # If there's good fit
                if good_fit > 0:
                    # Get the temperature result
                    T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)

                    # Get the parameters result
                    Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)
                    
                    # Save results in arrays
                    dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                    Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                    Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs) - 1)
                    NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                    plot = False

                    if plot:
                        fig, ax = plt.subplots(figsize=(8.5, 11))
                        cmap = plt.cm.plasma_r
    
                        # Keep original chi2_array unchanged
                        valid = np.isfinite(chi2_array)
                        
                        chi2_valid = chi2_array[valid]
                        
                        norm = mpl.colors.Normalize(vmin=np.min(chi2_valid),vmax=np.max(chi2_valid))
    
                        for x in np.where(valid)[0]:
    
                            ax.plot(
                                T_sim[x, :],
                                z / 1000,
                                color=cmap(norm(chi2_array[x])),
                                linewidth=0.1,
                                alpha=0.5)
    
                        ax.plot(T_mean, z / 1000,linewidth=3,label='Likelihood-weighted mean')
    
                        ax.errorbar(
                            T_obs,
                            z_obs / 1000,
                            yerr=z_obs_uncer / 1000,
                            xerr=T_obs_uncer,
                            fmt='o',
                            elinewidth=1,
                            capsize=2,
                            label='Constraints')
    
                        sm = mpl.cm.ScalarMappable(norm=norm,cmap=cmap)
                        
                        sm.set_array([])
                        
                        cbar = fig.colorbar(sm,ax=ax)
                        
                        cbar.set_label(r'$\chi^2$')
    
    
                        ax.set_ylabel('Depth (km)')
                        ax.set_xlabel('Temperature (°C)')
                        
                        ax.set_ylim((0, 190))
                        ax.set_xlim((0, 1450))
                        
                        ax.invert_yaxis()
                        
                        ax.legend()
                        
                        plt.tight_layout()
                        
                        plt.show()

                # If output has no good-fit -> run the model without intermediate-depth constraint
                elif good_fit == 0:
                    if len(z_obs) == 2:
                        # Save result as NaN at each bin
                        Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, 
                                                                                                                                          Crustal_T_median, Crustal_T_p5, 
                                                                                                                                          Crustal_T_p95, NSS_model, goodfit_n_model)

                        dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)

                        Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)
                        
                    elif len(z_obs) == 3:
                        # Set new arrays for temperature and depth observations for modeling that reduces 1 constraint
                        index = [0, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                        T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                            Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                            z, z_obs_v2, T_obs_v2, T_obs_uncer_v2, Qs, Qs_cutoff, Iteration,
                            LAB_depth = LAB_depth if Run_LAB else 0)

                        ## Calculate normalized likelihood (weights)
                        normalized_L, valid = get_normalized_L(L_array, Iteration)
        
                        # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                        chi2_cutoff = determine_chi2_cutoff(T_obs_v2)
        
                        # Find amount of good fit
                        good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                        # If there's simulation result -> then find the good fit results
                        if good_fit > 0:
                            # Get the temperature result
                            T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
        
                            # Get the parameters result
                            Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
        
                            # Save results in arrays
                            dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                            Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                            Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v2) - 1)
                            NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)
                            
                        # If no result
                        elif good_fit == 0:
                            # Save result as NaN at each bin
                            Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, 
                                                                                                                                              Crustal_T_median, Crustal_T_p5, 
                                                                                                                                              Crustal_T_p95, NSS_model, goodfit_n_model)
    
                            dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)
    
                            Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

                    elif len(z_obs) == 4:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, 2, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                        T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                            Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                            z, z_obs_v2, T_obs_v2, T_obs_uncer_v2, Qs, Qs_cutoff, Iteration,
                            LAB_depth = LAB_depth if Run_LAB else 0)

                        ## Calculate normalized likelihood (weights)
                        normalized_L, valid = get_normalized_L(L_array, Iteration)
        
                        # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                        chi2_cutoff = determine_chi2_cutoff(T_obs_v2)
        
                        # Find amount of good fit
                        good_fit = Find_goodfit(chi2_array, chi2_cutoff)
                        
                        # If there's simulation result -> then find the good fit results
                        if good_fit > 0:
                            # Get the temperature result
                            T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
        
                            # Get the parameters result
                            Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
        
                            # Save results in arrays
                            dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                            Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                            Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v2) - 1)
                            NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)
                            
                        # If no result
                        elif good_fit == 0:
                            # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                            index = [0, -1]
                            T_obs_v3 = np.array(T_obs_v2)[index]
                            z_obs_v3 = np.array(z_obs_v2)[index]
                            T_obs_uncer_v3 = np.array(T_obs_uncer_v2)[index]
                            z_obs_uncer_v3 = np.array(z_obs_uncer_v2)[index]

                            # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                            T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                                Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                                z, z_obs_v3, T_obs_v3, T_obs_uncer_v3, Qs, Qs_cutoff, Iteration,
                                LAB_depth = LAB_depth if Run_LAB else 0)
    
                            ## Calculate normalized likelihood (weights)
                            normalized_L, valid = get_normalized_L(L_array, Iteration)
            
                            # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                            chi2_cutoff = determine_chi2_cutoff(T_obs_v3)
            
                            # Find amount of good fit
                            good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                            # If there's simulation result -> then find the good fit results
                            if good_fit > 0:
                                # Get the temperature result
                                T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
            
                                # Get the parameters result
                                Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
            
                                # Save results in arrays
                                dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                                Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                                Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v3) - 1)
                                NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                            # If no result
                            elif good_fit == 0:
                                # Save result as NaN at each bin
                                Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model)
        
                                dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)
        
                                Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)
                    
                    elif len(z_obs) == 5:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, 2, 3, 4]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                        T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                            Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                            z, z_obs_v2, T_obs_v2, T_obs_uncer_v2, Qs, Qs_cutoff, Iteration,
                            LAB_depth = LAB_depth if Run_LAB else 0)

                        ## Calculate normalized likelihood (weights)
                        normalized_L, valid = get_normalized_L(L_array, Iteration)
        
                        # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                        chi2_cutoff = determine_chi2_cutoff(T_obs_v2)
        
                        # Find amount of good fit
                        good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                        # If there's simulation result -> then find the good fit results
                        if good_fit > 0:
                           # Get the temperature result
                            T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
        
                            # Get the parameters result
                            Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
        
                            # Save results in arrays
                            dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                            Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                            Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v2) - 1)
                            NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                        # If no result
                        elif good_fit == 0:
                            # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                            index = [0, 2, -1]
                            T_obs_v3 = np.array(T_obs_v2)[index]
                            z_obs_v3 = np.array(z_obs_v2)[index]
                            T_obs_uncer_v3 = np.array(T_obs_uncer_v2)[index]
                            z_obs_uncer_v3 = np.array(z_obs_uncer_v2)[index]

                            # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                            T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                                Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                                z, z_obs_v3, T_obs_v3, T_obs_uncer_v3, Qs, Qs_cutoff, Iteration,
                                LAB_depth = LAB_depth if Run_LAB else 0)
    
                            ## Calculate normalized likelihood (weights)
                            normalized_L, valid = get_normalized_L(L_array, Iteration)
            
                            # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                            chi2_cutoff = determine_chi2_cutoff(T_obs_v3)
            
                            # Find amount of good fit
                            good_fit = Find_goodfit(chi2_array, chi2_cutoff)
                                    
                            # If there's simulation result -> then find the good fit results
                            if good_fit > 0:
                                # Get the temperature result
                                T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
            
                                # Get the parameters result
                                Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
            
                                # Save results in arrays
                                dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                                Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                                Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v3) - 1)
                                NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                            # If no result
                            elif good_fit == 0:
                                # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                                index = [0, -1]
                                T_obs_v4 = np.array(T_obs_v3)[index]
                                z_obs_v4 = np.array(z_obs_v3)[index]
                                T_obs_uncer_v4 = np.array(T_obs_uncer_v3)[index]
                                z_obs_uncer_v4 = np.array(z_obs_uncer_v3)[index]
                                
                                # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                                T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                                    Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                                    z, z_obs_v4, T_obs_v4, T_obs_uncer_v4, Qs, Qs_cutoff, Iteration,
                                    LAB_depth = LAB_depth if Run_LAB else 0)
        
                                ## Calculate normalized likelihood (weights)
                                normalized_L, valid = get_normalized_L(L_array, Iteration)
                
                                # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                                chi2_cutoff = determine_chi2_cutoff(T_obs_v4)
                
                                # Find amount of good fit
                                good_fit = Find_goodfit(chi2_array, chi2_cutoff)
                                
                                # If there's simulation result -> then find the good fit results
                                if good_fit > 0:
                                    # Get the temperature result
                                    T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
                
                                    # Get the parameters result
                                    Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
                
                                    # Save results in arrays
                                    dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                                    Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                                    Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v4) - 1)
                                    NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                                # If no result
                                elif good_fit == 0:
                                    # Save result as NaN at each bin
                                    Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model)
            
                                    dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)
            
                                    Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

            # When the basal boundary condition is at LAB and some data is NaN, it uses all constraints except the data = NaN
            elif Run_LAB and ('Qs' in condition_indices_v2) and ('LAB_depth' in condition_indices_v2) and \
                 (('D95' in condition_indices_v2) or ('Curie_depth' in condition_indices_v2) or \
                 (('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2))):
                
                # Set two arrays for temperature and depth observations based on active datasets
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr(Ts, Ts_uncer)

                # Append D95 depth and temperature, and their uncertainties to the observed list
                if 'D95' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, D95_temp, D95_depth, D95_temp_uncer, D95_depth_uncer)

                # Append Curie depth and temperature, and their uncertainties to the observed list
                if 'Curie_depth' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Curie_temp, Curie_depth, Curie_temp_uncer, Curie_depth_uncer)
                
                # Append Moho constraint to the observed list
                if ('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2):
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Moho_T, Moho_z, Moho_T_uncer, Moho_z_uncer)

                # Append LAB constraint to the observed list
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, LAB_T_obs, LAB_depth, LAB_T_uncer, LAB_depth_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                if Run_Moho and Run_LAB:
                    hr_range = np.array([0, Moho_z])       # e-folding distance (radiogenic heat decay length scale); m
                elif (Run_Moho == False) and Run_LAB:
                    hr_range = np.array([0, 30000])        # e-folding distance (radiogenic heat decay length scale); m
                elif Run_Moho and (Run_LAB == False):
                    hr_range = np.array([0, Moho_z])       # e-folding distance (radiogenic heat decay length scale); m
                
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m

            
                # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                    Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                    z, z_obs, T_obs, T_obs_uncer, Qs, Qs_cutoff, Iteration,
                    LAB_depth = LAB_depth if Run_LAB else 0)

                ## Calculate normalized likelihood (weights)
                normalized_L, valid = get_normalized_L(L_array, Iteration)

                # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                chi2_cutoff = determine_chi2_cutoff(T_obs)

                # Find amount of good fit
                good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                # If there's simulation result -> then find the good fit results
                if good_fit > 0:
                
                    # Get the temperature result
                    T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)

                    # Get the parameters result
                    Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    

                    # Save results in arrays
                    dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                    Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                    Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs) - 1)
                    NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                    # Save constraint mask (1 is with all constraints, 2 is with all constraints except one, 3 is with all constraints except two
                    #                       4 is with only one constrain
                    if len(z_obs) == 4:
                        With_or_withoutD95_mask[i_y][i_x] = 2
                    elif len(z_obs) == 3:
                        With_or_withoutD95_mask[i_y][i_x] = 3
                    elif len(z_obs) == 2:
                        With_or_withoutD95_mask[i_y][i_x] = 4

                # If output has no result -> run the model without mid-crustal constraint
                elif good_fit == 0:
                    if len(z_obs) == 2:
                        # Save result as NaN at each bin
                        Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, 
                                                                                                                                          Crustal_T_median, Crustal_T_p5, 
                                                                                                                                          Crustal_T_p95, NSS_model, goodfit_n_model)

                        dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)

                        Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

                    elif len(z_obs) == 3:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                        T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                            Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                            z, z_obs_v2, T_obs_v2, T_obs_uncer_v2, Qs, Qs_cutoff, Iteration,
                            LAB_depth = LAB_depth if Run_LAB else 0)
        
                        ## Calculate normalized likelihood (weights)
                        normalized_L, valid = get_normalized_L(L_array, Iteration)
        
                        # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                        chi2_cutoff = determine_chi2_cutoff(T_obs_v2)
        
                        # Find amount of good fit
                        good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                        # If there's simulation result -> then find the good fit results
                        if good_fit > 0:
                            # Get the temperature result
                            T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
        
                            # Get the parameters result
                            Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
        
                            # Save results in arrays
                            dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                            Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                            Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v2) - 1)
                            NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)
                            

                        # If no result
                        elif good_fit == 0:
                            # Save result as NaN at each bin
                            Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model)
    
                            dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)
    
                            Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

                    elif len(z_obs) == 4:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, 2, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                        T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                            Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                            z, z_obs_v2, T_obs_v2, T_obs_uncer_v2, Qs, Qs_cutoff, Iteration,
                            LAB_depth = LAB_depth if Run_LAB else 0)
        
                        ## Calculate normalized likelihood (weights)
                        normalized_L, valid = get_normalized_L(L_array, Iteration)
        
                        # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                        chi2_cutoff = determine_chi2_cutoff(T_obs_v2)
        
                        # Find amount of good fit
                        good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                        # If there's simulation result -> then find the good fit results
                        if good_fit > 0:
                            # Get the temperature result
                            T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
        
                            # Get the parameters result
                            Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
        
                            # Save results in arrays
                            dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                            Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                            Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v2) - 1)
                            NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                        # If no result
                        elif good_fit == 0:
                            # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                            index = [0, -1]
                            T_obs_v3 = np.array(T_obs_v2)[index]
                            z_obs_v3 = np.array(z_obs_v2)[index]
                            T_obs_uncer_v3 = np.array(T_obs_uncer_v2)[index]
                            z_obs_uncer_v3 = np.array(z_obs_uncer_v2)[index]

                            # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                            T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                                Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                                z, z_obs_v3, T_obs_v3, T_obs_uncer_v3, Qs, Qs_cutoff, Iteration,
                                LAB_depth = LAB_depth if Run_LAB else 0)
            
                            ## Calculate normalized likelihood (weights)
                            normalized_L, valid = get_normalized_L(L_array, Iteration)
            
                            # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                            chi2_cutoff = determine_chi2_cutoff(T_obs_v3)
            
                            # Find amount of good fit
                            good_fit = Find_goodfit(chi2_array, chi2_cutoff)
    
                            # If there's simulation result -> then find the good fit results
                            if good_fit > 0:
                                # Get the temperature result
                                T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
            
                                # Get the parameters result
                                Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
            
                                # Save results in arrays
                                dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                                Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                                Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v3) - 1)
                                NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)
                                
                            # If no result
                            elif good_fit == 0:
                                # Save result as NaN at each bin
                                Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model)
        
                                dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)
        
                                Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

            # When basal boundary condition is at Moho
            elif (Run_LAB == False) and (Run_Moho) and ('Qs' in condition_indices_v2) and \
                 ('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2) and \
                 (('D95' in condition_indices_v2) or ('Curie_depth' in condition_indices_v2)):
                
                # Set two arrays for temperature and depth observations based on active datasets
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr(Ts, Ts_uncer)

                # Append D95 depth and temperature, and their uncertainties to the observed list
                if 'D95' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, D95_temp, D95_depth, D95_temp_uncer, D95_depth_uncer)

                # Append Curie depth and temperature, and their uncertainties to the observed list
                if 'Curie_depth' in condition_indices_v2:
                    T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Curie_temp, Curie_depth, Curie_temp_uncer, Curie_depth_uncer)
                
                # Append Moho constraint to the observed list
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Moho_T, Moho_z, Moho_T_uncer, Moho_z_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                hr_range = np.array([0, Moho_z])                  # e-folding distance (radiogenic heat decay length scale); m
                    
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m


                # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                    Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                    z, z_obs, T_obs, T_obs_uncer, Qs, Qs_cutoff, Iteration,
                    LAB_depth = LAB_depth if Run_LAB else 0)

                ## Calculate normalized likelihood (weights)
                normalized_L, valid = get_normalized_L(L_array, Iteration)

                # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                chi2_cutoff = determine_chi2_cutoff(T_obs)

                # Find amount of good fit
                good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                # If there's simulation result -> then find the good fit results
                if good_fit > 0:
                    # Get the temperature result
                    T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)

                    # Get the parameters result
                    Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    

                    # Save results in arrays
                    dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                    Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                    Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs) - 1)
                    NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                # If output has no result -> run the model without mid-crustal constraint
                elif good_fit == 0:
                    if len(z_obs) == 2:
                        # Save result as NaN at each bin
                        Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model)
        
                        dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)

                        Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

                    elif len(z_obs) == 3:
                        # Set new arrays for temperature and depth observations for modeling that deduces 1 constraint
                        index = [0, -1]
                        T_obs_v2 = np.array(T_obs)[index]
                        z_obs_v2 = np.array(z_obs)[index]
                        T_obs_uncer_v2 = np.array(T_obs_uncer)[index]
                        z_obs_uncer_v2 = np.array(z_obs_uncer)[index]

                        # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                        T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                            Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                            z, z_obs_v2, T_obs_v2, T_obs_uncer_v2, Qs, Qs_cutoff, Iteration,
                            LAB_depth = LAB_depth if Run_LAB else 0)
        
                        ## Calculate normalized likelihood (weights)
                        normalized_L, valid = get_normalized_L(L_array, Iteration)
        
                        # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                        chi2_cutoff = determine_chi2_cutoff(T_obs_v2)
        
                        # Find amount of good fit
                        good_fit = Find_goodfit(chi2_array, chi2_cutoff)
                        
                        # If there's simulation result -> then find the good fit results
                        if good_fit > 0:
                            # Get the temperature result
                            T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)
        
                            # Get the parameters result
                            Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    
        
                            # Save results in arrays
                            dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                            Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                            Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs_v2) - 1)
                            NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                        # If no result
                        elif good_fit == 0:
                            # Save result as NaN at each bin
                            Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model)
    
                            dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)
    
                            Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

            # When basal boundary condition is at Moho
            elif (Run_LAB == False) and (Run_Moho) and ('Qs' in condition_indices_v2) and \
                 ('Moho_z' in condition_indices_v2) and ('Moho_T' in condition_indices_v2):
                
                # Set two arrays for temperature and depth observations based on active datasets
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = make_obs_arr(Ts, Ts_uncer)
                
                # Append Moho constraint to the observed list
                T_obs, z_obs, T_obs_uncer, z_obs_uncer = append_obs_arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer, Moho_T, Moho_z, Moho_T_uncer, Moho_z_uncer)

                T_obs, z_obs, T_obs_uncer, z_obs_uncer = obs_list2arr(T_obs, z_obs, T_obs_uncer, z_obs_uncer)

                # Define ranges of values for unknown variables (Based on Moho depth defined here)
                hr_range = np.array([0, Moho_z])                  # e-folding distance (radiogenic heat decay length scale); m
                    
                z = np.arange(0, z_obs[-1] + 1000, 1000)   # Depth array based on Moho depth; m


                # Run the vectorized Monte Carlo forward-model fit (replaces the per-iteration loop)
                T_sim, L_array, chi2_array, hr_array, k_array, H0_array, qm_array, qs_array, Hr_total_array = run_mc_fit_vectorized(
                    Run_LAB, T0_range, k_range, hr_range, H0_range, qm_range, LAB_T_range,
                    z, z_obs, T_obs, T_obs_uncer, Qs, Qs_cutoff, Iteration,
                    LAB_depth = LAB_depth if Run_LAB else 0)

                ## Calculate normalized likelihood (weights)
                normalized_L, valid = get_normalized_L(L_array, Iteration)

                # Determine chi2 cutoff value for 95% confidence interval based on the degree of freedom (df)
                chi2_cutoff = determine_chi2_cutoff(T_obs)

                # Find amount of good fit
                good_fit = Find_goodfit(chi2_array, chi2_cutoff)

                # If no result
                if good_fit > 0:
                    # Get the temperature result
                    T_mean, T_std, T_p5, T_p50, T_p95, NSS = get_T_result(T_sim, normalized_L, z, valid)

                    # Get the parameters result
                    Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = get_parameters_result(i_y, i_x, valid, normalized_L, qs_array, Hr_total_array, qm_array, H0_array, hr_array, k_array, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)    

                    # Save results in arrays
                    dTdz, dTdz_250_max, T_20km = save_result_1(i_y, i_x, z_obs, T_mean, z, dTdz, dTdz_250_max, T_20km)
                    Crustal_T, Uncer_T, Crustal_T_median = save_result_2(i_y, i_x, Crustal_T, T_mean, Uncer_T, T_std, Crustal_T_median, T_p50)
                    Crustal_T_p5, Crustal_T_p95, With_or_withoutD95_mask = save_result_3(i_y, i_x, Crustal_T_p5, Crustal_T_p95, T_p5, T_p95, With_or_withoutD95_mask, len(T_obs) - 1)
                    NSS_model, goodfit_n_model = save_result_4(i_y, i_x, NSS_model, NSS, goodfit_n_model, good_fit)

                # If output has no result -> run the model without mid-crustal constraint
                elif good_fit == 0:
                    # Save result as NaN at each bin
                    Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model = save_nan_result_1(i_y, i_x, Crustal_T, Uncer_T, Crustal_T_median, Crustal_T_p5, Crustal_T_p95, NSS_model, goodfit_n_model)
    
                    dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model = save_nan_result_2(i_y, i_x, dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model)

                    Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask = save_nan_result_3(i_y, i_x, Qm_model, Qc_Qs, H0_model, hr_model, k_model, With_or_withoutD95_mask)

    # Replace 0 with NaN
    dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model = zero2nan(dTdz, dTdz_250_max, T_20km, Qs_model, Qc_model, Qm_model, Qc_Qs, H0_model, hr_model, k_model)

    ## Save 3D thermal model results as NetCDF file
    # Create an empty folder to store modeling results
    crustal_T_folder = f'T_{start_time}'

    # Create empty folders 
    os.makedirs(crustal_T_folder, exist_ok = True)

    # Save 3D thermal model results as NetCDF file
    Crustal_T, lon_dim, lat_dim, max_z = store_3darr(Crustal_T)
    Uncer_T, lon_dim, lat_dim, max_z = store_3darr(Uncer_T)
    Crustal_T_median, lon_dim, lat_dim, max_z = store_3darr(Crustal_T_median)
    Crustal_T_p5, lon_dim, lat_dim, max_z = store_3darr(Crustal_T_p5)
    Crustal_T_p95, lon_dim, lat_dim, max_z = store_3darr(Crustal_T_p95)
    
    # If the heat diffusion option is on
    if Diffusion_2D:
        Crustal_T_diffuse = diffusion_2d(Crustal_T, minimum_pixel_size_deg, Diffusion_time, max_z)
        Uncer_T_diffuse = diffusion_2d(Uncer_T, minimum_pixel_size_deg, Diffusion_time, max_z)

        # Save diffused temperature at 20-km depth
        T_20km_diffuse = Crustal_T_diffuse[:, :, 20]

    # Make an array to store the latitude and longitude of the center of each pixel
    lat_arr_center = np.linspace((lat_max - (minimum_pixel_size_deg / 2)), ((lat_max - (minimum_pixel_size_deg * lat_dim)) + (minimum_pixel_size_deg / 2)), lat_dim)
    lon_arr_center = np.linspace((lon_min + (minimum_pixel_size_deg / 2)), ((lon_min + (minimum_pixel_size_deg * lon_dim)) - (minimum_pixel_size_deg / 2)), lon_dim)

    # Create NetCDF file
    nc_file = Dataset(f'{crustal_T_folder}/T_{start_time}.nc', 'w', format = 'NETCDF4')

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
    Temperature_median_var = nc_file.createVariable('Temperature_median', 'f4', ('latitude', 'longitude', 'depth'))
    Temperature_p5_var = nc_file.createVariable('Temperature_p5', 'f4', ('latitude', 'longitude', 'depth'))
    Temperature_p95_var = nc_file.createVariable('Temperature_p95', 'f4', ('latitude', 'longitude', 'depth'))

    if Diffusion_2D:
        Diffused_Temperature_var = nc_file.createVariable('Diffused_Temperature', 'f4', ('latitude', 'longitude', 'depth'))
        T_20km_diffuse_var = nc_file.createVariable('Temperature_at_20km_diffuse', 'f4', ('latitude', 'longitude'))
        Diffused_T_uncer_var = nc_file.createVariable('Diffused_temperature_uncertainty', 'f4', ('latitude', 'longitude', 'depth'))
    Qs_var = nc_file.createVariable('Surface_heat_flow', 'f4', ('latitude', 'longitude'))
    if Run_Ts:
        Ts_var = nc_file.createVariable('Ts', 'f4', ('latitude', 'longitude'))
        Ts_uncer_var = nc_file.createVariable('Ts_uncertainty', 'f4', ('latitude', 'longitude'))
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
        
    NSS_var = nc_file.createVariable('NSS', 'f4', ('latitude', 'longitude'))
    goodfit_n_var = nc_file.createVariable('Goodfit_n', 'f4', ('latitude', 'longitude'))
    dTdz_var = nc_file.createVariable('Crustal_dTdz', 'f4', ('latitude', 'longitude'))
    dTdz_250_max_var = nc_file.createVariable('dTdz_250_max', 'f4', ('latitude', 'longitude'))
    T_20km_var = nc_file.createVariable('Temperature_at_20km', 'f4', ('latitude', 'longitude'))
    With_or_withoutD95_mask_var = nc_file.createVariable('Variable_mask', 'f4', ('latitude', 'longitude'))
    Qs_model_var = nc_file.createVariable('Modeled_surface_heat_flow', 'f4', ('latitude', 'longitude'))
    Qc_model_var = nc_file.createVariable('Modeled_radiogenic_heat_flow', 'f4', ('latitude', 'longitude'))
    Qm_model_var = nc_file.createVariable('Modeled_mantle_heat_flow', 'f4', ('latitude', 'longitude'))
    Qc_Qs_var = nc_file.createVariable('Qc_Qs', 'f4', ('latitude', 'longitude'))
    H0_var = nc_file.createVariable('Modeled_H0', 'f4', ('latitude', 'longitude'))
    hr_var = nc_file.createVariable('Modeled_hr', 'f4', ('latitude', 'longitude'))
    k_var = nc_file.createVariable('Modeled_k', 'f4', ('latitude', 'longitude'))

    # Create the CRS variable
    crs_var = nc_file.createVariable('crs', np.int8, ())
    crs_var.standard_name = 'crs'
    crs_var.grid_mapping_name = 'latitude_longitude'
    crs_var.crs_wkt = ("GEOGCS['GCS_WGS_1984',DATUM['D_WGS_1984',""SPHEROID['WGS_1984',6378137.0,298.257223563]],""PRIMEM['Greenwich',0.0],""UNIT['Degree',0.0174532925199433]]")

    # Assign data to NetCDF file varaibles
    Lat_var[:] = lat_arr_center                                       # Latitude (center of pixel)
    Lon_var[:] = lon_arr_center                                       # Longitude (center of pixel)
    Dep_var[:] = np.arange(0, max_z, 1)                               # Depth (km)
    if Diffusion_2D:
        Diffused_Temperature_var[:, :, :] = Crustal_T_diffuse  # 3D thermal model results with static heat diffusion
        Diffused_T_uncer_var[:, :, :] = Uncer_T_diffuse        # 3D thermal model uncertainty with static heat diffusion
        T_20km_diffuse_var[:, :] = T_20km_diffuse              # Temperature at 20km depth (diffused)
    Temperature_var[:, :, :] = Crustal_T                       # 3D thermal model results
    Temperature_uncer_var[:, :, :] = Uncer_T                   # 3D thermal model uncertainty results

    Temperature_median_var[:, :, :] = Crustal_T_median         # 3D thermal model median results
    Temperature_p5_var[:, :, :] = Crustal_T_p5                 # 3D thermal model 5th pencentile results
    Temperature_p95_var[:, :, :] = Crustal_T_p95               # 3D thermal model 95th percentile results

    Qs_var[:, :] = hf                                          # Surface heat flow
    if Run_Ts:
        Ts_var[:, :] = Ts                                           # D95
        Ts_uncer_var[:, :] = Ts_uncer                               # D95 uncertainty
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

    NSS_var[:, :] = NSS_model                                         # Effective sample size 
    goodfit_n_var[:, :] = goodfit_n_model                             # Amount of good-fit (below Chi2 cutoff)
    dTdz_var[:, :] = dTdz                                             # Crustal scale geothermal gradient
    dTdz_250_max_var[:, :] = dTdz_250_max                             # Maximum geothermal gradient from 0 to 250 °C
    T_20km_var[:, :] = T_20km                                         # Temperature at 20km depth
    With_or_withoutD95_mask_var[:, :] = With_or_withoutD95_mask       # Mask to determine if thermal profile is constrained with D95 or not
    Qs_model_var[:, :] = Qs_model                                     # Modeled surface heat flow
    Qc_model_var[:, :] = Qc_model                                     # Modeled radiogenic heat flow
    Qm_model_var[:, :] = Qm_model                                     # Modeled mantle heat flow
    Qc_Qs_var[:, :] = Qc_Qs                                           # Qc / Qs
    H0_var[:, :] = H0_model                                           # Modeled surface radiogenic heat production
    hr_var[:, :] = hr_model                                           # Modeled radiogenic heating decay length scale
    k_var[:, :] = k_model                                             # Modeled thermal conductivity
    
    # Add metadata to each variable layer
    Lat_var.units  = 'degrees_north'
    Lon_var.units  = 'degrees_east'
    Dep_var.units = 'km'

    Temperature_var.long_name = 'Temperature weighted mean'
    Temperature_var.units  = '°C'
    Temperature_var.grid_mapping = 'crs'

    Temperature_uncer_var.long_name = 'Temperature uncertainty (weighted standarad deviation)'
    Temperature_uncer_var.units  = '°C'
    Temperature_uncer_var.grid_mapping = 'crs'

    Temperature_median_var.long_name = 'Temperature weighted median'
    Temperature_median_var.units  = '°C'
    Temperature_median_var.grid_mapping = 'crs'

    Temperature_p5_var.long_name = 'Temperature weighted 5th percentile'
    Temperature_p5_var.units  = '°C'
    Temperature_p5_var.grid_mapping = 'crs'

    Temperature_p95_var.long_name = 'Temperature weighted 95th percentile'
    Temperature_p95_var.units  = '°C'
    Temperature_p95_var.grid_mapping = 'crs'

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

    if Run_Ts:
        Ts_var.long_name = 'Surface temperature'
        Ts_var.units  = '°C'
        Ts_var.grid_mapping = 'crs'

        Ts_uncer_var.long_name = 'Surface temperature uncertainty'
        Ts_uncer_var.units  = '°C'
        Ts_uncer_var.grid_mapping = 'crs'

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
        LAB_var.long_name = 'Depth of lithosphere-asthenosphere boundary'
        LAB_var.units  = 'km'
        LAB_var.grid_mapping = 'crs'

    NSS_var.long_name = 'Effective sample size'
    NSS_var.units  = 'Unitless'
    NSS_var.grid_mapping = 'crs'

    goodfit_n_var.long_name = 'Amount of good-fit (below Chi2 cutoff)'
    goodfit_n_var.units  = '°C km-1'
    goodfit_n_var.grid_mapping = 'crs'

    dTdz_var.long_name = 'Crustal-scale geothermal gradient'
    dTdz_var.units  = '°C km-1'
    dTdz_var.grid_mapping = 'crs'

    dTdz_250_max_var.long_name = 'Maximum geothermal gradient from surface to depth at 250°C'
    dTdz_250_max_var.units  = '°C km-1'
    dTdz_250_max_var.grid_mapping = 'crs'

    T_20km_var.long_name = 'Temperature at 20km depth'
    T_20km_var.units  = '°C'
    T_20km_var.grid_mapping = 'crs'

    With_or_withoutD95_mask_var.long_name = 'Mask of number of constraints being used'
    With_or_withoutD95_mask_var.details = '(1 = all constraints; 2 = all constraints except one; 3 = all constraints except two;4 is with only one constrain'
    With_or_withoutD95_mask_var.units  = 'Dimensionless'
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
    Qc_Qs_var.units = 'Dimensionless'
    Qc_Qs_var.grid_mapping = 'crs'

    H0_var.long_name = 'Modeled surface radiogenic heat production'
    H0_var.units = 'µW m-3'
    H0_var.grid_mapping = 'crs'

    hr_var.long_name = 'Modeled radiogenic heating decay length scale'
    hr_var.units = 'km'
    hr_var.grid_mapping = 'crs'

    k_var.long_name = 'Modeled thermal conductivity'
    k_var.units = 'W/m/°C'
    k_var.grid_mapping = 'crs'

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
    nc_file.Project = 'Continental Lithopsheric Thermal Model (CLTM)'                 
    nc_file.description = 'This dataset contains 3D volume of continental geotherms, D95 result, input temperature constraints, and relevant thermal modeling results.'
    nc_file.references = 'Lee et al., 2026. A three-dimensional thermal model approach for the continental lithosphere: Thermal structures of the western United States and East Asia and implications for solid Earth processes.'
    nc_file.Time_of_Creation = f'{start_time}'

    nc_file.close()

    ## Creating an output config file
    if Run_D95 and quadtree:
        output_config(start_time, lat_max, lat_min, lon_max, lon_min, Run_Ts, Run_D95, Run_Curie, Run_Moho, Run_LAB, Iteration, T0_range, k_range, H0_range, qm_range, LAB_T_range, D95_T_config, Diffusion_2D, Diffusion_time, crustal_T_folder, quadtree = quadtree, min_EQ_cutoff = min_EQ_cutoff, fixed_pixel_size = fixed_pixel_size, maximum_pixel_size = maximum_pixel_size)

    else:
        output_config(start_time, lat_max, lat_min, lon_max, lon_min, Run_Ts, Run_D95, Run_Curie, Run_Moho, Run_LAB, Iteration, T0_range, k_range, H0_range, qm_range, LAB_T_range, D95_T_config, Diffusion_2D, Diffusion_time, crustal_T_folder)
        
    # Get current time
    end_time = get_time('end')
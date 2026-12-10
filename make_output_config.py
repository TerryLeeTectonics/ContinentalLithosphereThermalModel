# Terry Lee, 2025
# Import packages
import pandas as pd
import numpy as np

# Function to make a output configuration csv file
# -- Input: start_time, lat_max, lat_min, lon_max, lon_min, Run_D95, Run_Curie, Run_Moho, Run_LAB, maximum_pixel_size, quadtree, Iteration, T0_range, k_range,
#    H0_range, qm_range, goodfit, D95_T_config, Max_goodfit_profile, LAB_T_config, Uncertainty_box_fitting, Diffusion_2D, Diffusion_time,
#    crustal_T_folder, min_EQ_cutoff = 0, fixed_pixel_size = 0
# -- Return: None
def output_config(start_time, lat_max, lat_min, lon_max, lon_min, Run_D95, Run_Curie, Run_Moho, Run_LAB, Iteration, T0_range, k_range, H0_range, qm_range, LAB_T_range, goodfit, D95_T_config, Max_goodfit_profile, Uncertainty_box_fitting, Diffusion_2D, Diffusion_time, crustal_T_folder, quadtree = np.nan, min_EQ_cutoff = np.nan, fixed_pixel_size = np.nan, maximum_pixel_size = np.nan):

    config_output = pd.DataFrame()
    config_output['Start_time'] = [start_time]
    config_output['lat_max'] = [lat_max]
    config_output['lat_min'] = [lat_min]
    config_output['lon_max'] = [lon_max]
    config_output['lon_min'] = [lon_min]
    config_output['Run_D95'] = [Run_D95]
    config_output['Run_Curie'] = [Run_Curie]
    config_output['Run_Moho'] = [Run_Moho]
    config_output['Run_LAB'] = [Run_LAB]
    config_output['maximum_pixel_size'] = [maximum_pixel_size]
    if Run_D95 and quadtree:
        config_output['min_EQ_cutoff'] = [min_EQ_cutoff]
        config_output['quadtree'] = [quadtree]
        config_output['fixed_pixel_size'] = [fixed_pixel_size]
    config_output['Iteration'] = [Iteration]
    config_output['T0_range_min'] = [T0_range[0]]
    config_output['T0_range_max'] = [T0_range[1]]
    config_output['k_range_min'] = [k_range[0]]
    config_output['k_range_max'] = [k_range[1]]
    config_output['H0_range_min'] = [H0_range[0]]
    config_output['H0_range_max'] = [H0_range[1]]
    config_output['qm_range_min'] = [qm_range[0]]
    config_output['qm_range_max'] = [qm_range[1]]
    config_output['LAB_T_range_min'] = [LAB_T_range[0]]
    config_output['LAB_T_range_max'] = [LAB_T_range[1]]
    config_output['goodfit'] = [goodfit]
    config_output['D95_T_config'] = [D95_T_config]      
    config_output['Max_goodfit_profile'] = [Max_goodfit_profile]
    config_output['Uncertainty_box_fitting'] = [Uncertainty_box_fitting]
    config_output['Diffusion_2D'] = [Diffusion_2D]
    config_output['Diffusion_time'] = [Diffusion_time]

    config_output.to_csv(f'{crustal_T_folder}/output_config.csv')

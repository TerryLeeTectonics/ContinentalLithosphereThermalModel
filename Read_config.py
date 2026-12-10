# Terry Lee, 2025
# Import packages
import configparser
import numpy as np

## Function to read only Run_xxx config
# Input file nmae of config. file
# Return config and Run_D95 (True/Flase)
def read_config_D95(fname_config_file):
    # Now read configuration file
    config = configparser.ConfigParser(comment_prefixes = ('#', ';'))    # Remove comment
    config.read(fname_config_file)

    # Removing comments after each variable
    for section in config.sections():
        for key, value in config.items(section):
            config.set(section, key, value.split('#')[0].strip())

    # Select to use which temperature-depth constraints
    ConstraintSelection = {
        'Run_Ts': config.getboolean('ConstraintSelection', 'Run_Ts'),
        'Run_D95': config.getboolean('ConstraintSelection', 'Run_D95'),
        'Run_Curie': config.getboolean('ConstraintSelection', 'Run_Curie'),
        'Run_Moho': config.getboolean('ConstraintSelection', 'Run_Moho'),
        'Run_LAB': config.getboolean('ConstraintSelection', 'Run_LAB')}
    Run_D95 = ConstraintSelection['Run_D95']         # Decide to run D95 or not
            
    return Run_D95, config

## Function to read all the config
# Input config and Run_D95 (True/False)
# Return all the configuration parameters
def read_config(config, Run_D95):

    # Accessing parameters from each section:
    # Model boundary parameters
    GeographicBoundary = {
        'lat_max': float(config.get('GeographicBoundary', 'lat_max')),
        'lat_min': float(config.get('GeographicBoundary', 'lat_min')),
        'lon_max': float(config.get('GeographicBoundary', 'lon_max')),
        'lon_min': float(config.get('GeographicBoundary', 'lon_min')),
        'fixed_pixel_size': int(config.get('GeographicBoundary', 'fixed_pixel_size'))}

    # Select to use which temperature-depth constraints
    ConstraintSelection = {
        'Run_Ts': config.getboolean('ConstraintSelection', 'Run_Ts'),
        'Run_D95': config.getboolean('ConstraintSelection', 'Run_D95'),
        'Run_Curie': config.getboolean('ConstraintSelection', 'Run_Curie'),
        'Run_Moho': config.getboolean('ConstraintSelection', 'Run_Moho'),
        'Run_LAB': config.getboolean('ConstraintSelection', 'Run_LAB')}

    # D95 modeling parameters
    if Run_D95:
        D95 = {
            'fname_EQ_catalog': config.get('D95', 'fname_EQ_catalog'),
            'min_EQ_cutoff': int(config.get('D95', 'min_EQ_cutoff')),
            'quadtree': config.getboolean('D95', 'quadtree'),
            'maximum_pixel_size': int(config.get('D95', 'maximum_pixel_size'))}

    # Select to use which temperature-depth uncertainty
    InputUncertainty = {
        'Ts_uncer_variable': config.getboolean('InputUncertainty', 'Ts_uncer_variable'),
        'Ts_uncer': float(config.get('InputUncertainty', 'Ts_uncer')),
        'D95_T_uncer_variable': config.getboolean('InputUncertainty', 'D95_T_uncer_variable'),
        'D95_T_uncer': float(config.get('InputUncertainty', 'D95_T_uncer')),
        'Curie_z_uncer_variable': config.getboolean('InputUncertainty', 'Curie_z_uncer_variable'),
        'Curie_z_uncer_fix': float(config.get('InputUncertainty', 'Curie_z_uncer_fix')),
        'Curie_T_uncer': float(config.get('InputUncertainty', 'Curie_T_uncer')),
        'Mohoz_uncer_variable': config.getboolean('InputUncertainty', 'Mohoz_uncer_variable'),
        'Mohoz_uncer': float(config.get('InputUncertainty', 'Mohoz_uncer')),
        'MohoT_uncer_variable': config.getboolean('InputUncertainty', 'MohoT_uncer_variable'),
        'MohoT_uncer': float(config.get('InputUncertainty', 'MohoT_uncer'))}

    # Input constraints for thermal model
    InputData = {
        'fname_Ts': config.get('InputData', 'fname_Ts'),
        'fname_Ts_uncer': config.get('InputData', 'fname_Ts_uncer'), 
        'fname_heatflow': config.get('InputData', 'fname_heatflow'),
        'fname_D95_T_uncer': config.get('InputData', 'fname_D95_T_uncer'), 
        'fname_Curie': config.get('InputData', 'fname_Curie'),
        'fname_Curie_z_uncer': config.get('InputData', 'fname_Curie_z_uncer'),
        'fname_MohoT': config.get('InputData', 'fname_MohoT'),
        'fname_MohoT_uncer': config.get('InputData', 'fname_MohoT_uncer'),
        'fname_Mohoz': config.get('InputData', 'fname_Mohoz'),
        'fname_Mohoz_uncer': config.get('InputData', 'fname_Mohoz_uncer'),
        'fname_LAB': config.get('InputData', 'fname_LAB')}

    # Thermal model parameter
    ModelParameters = {
        'D95_T_config': float(config.get('ModelParameters', 'D95_T_config')),
        'Curie_depth_T': float(config.get('ModelParameters', 'Curie_depth_T')),
        'Qs_cutoff': float(config.get('ModelParameters', 'Qs_cutoff')),
        'Iteration': int(config.get('ModelParameters', 'Iteration')),
        'T0_range': np.array([float(x) for x in config.get('ModelParameters', 'T0_range').split(',')]),
        'k_range': np.array([float(x) for x in config.get('ModelParameters', 'k_range').split(',')]),
        'H0_range': np.array([float(x) for x in config.get('ModelParameters', 'H0_range').split(',')]),
        'qm_range': np.array([float(x) for x in config.get('ModelParameters', 'qm_range').split(',')]),
        'LAB_T_range': np.array([float(x) for x in config.get('ModelParameters', 'LAB_T_range').split(',')]),
        'Diffusion_2D': config.getboolean('ModelParameters', 'Diffusion_2D'),
        'Diffusion_time': float(config.get('ModelParameters', 'Diffusion_time'))}

    if Run_D95:
        return GeographicBoundary, ConstraintSelection, D95, InputUncertainty, InputData, ModelParameters

    else:
        return GeographicBoundary, ConstraintSelection, InputUncertainty, InputData, ModelParameters
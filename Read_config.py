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
        'maximum_pixel_size': int(config.get('GeographicBoundary', 'maximum_pixel_size'))}

    # Select to use which temperature-depth constraints
    ConstraintSelection = {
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
            'fixed_pixel_size': int(config.get('D95', 'fixed_pixel_size'))}

    # Input constraints for thermal model
    InputData = {
        'fname_heatflow': config.get('InputData', 'fname_heatflow'), 
        'fname_Curie': config.get('InputData', 'fname_Curie'),
        'fname_MohoT': config.get('InputData', 'fname_MohoT'),
        'fname_MohoT_uncer': config.get('InputData', 'fname_MohoT_uncer'),
        'fname_Mohoz': config.get('InputData', 'fname_Mohoz'),
        'fname_LAB': config.get('InputData', 'fname_LAB')}

    # Thermal model parameter
    ModelParameters = {
        'Curie_depth_T': float(config.get('ModelParameters', 'Curie_depth_T')),
        'Iteration': int(config.get('ModelParameters', 'Iteration')),
        'T0_range': np.array([float(x) for x in config.get('ModelParameters', 'T0_range').split(',')]),
        'k_range': np.array([float(x) for x in config.get('ModelParameters', 'k_range').split(',')]),
        'H0_range': np.array([float(x) for x in config.get('ModelParameters', 'H0_range').split(',')]),
        'qm_range': np.array([float(x) for x in config.get('ModelParameters', 'qm_range').split(',')]),
        'goodfit': float(config.get('ModelParameters', 'goodfit')),
        'moderatefit': float(config.get('ModelParameters', 'moderatefit')),
        'D95_T_config': float(config.get('ModelParameters', 'D95_T_config')),
        'Max_goodfit_profile': int(config.get('ModelParameters', 'Max_goodfit_profile')),
        'LAB_T_config': float(config.get('ModelParameters', 'LAB_T_config')),
        'Uncertainty_box_fitting': config.getboolean('ModelParameters', 'Uncertainty_box_fitting'),
        'Diffusion_2D': config.getboolean('ModelParameters', 'Diffusion_2D'),
        'Diffusion_time': float(config.get('ModelParameters', 'Diffusion_time'))}

    if Run_D95:
        return GeographicBoundary, ConstraintSelection, D95, InputData, ModelParameters

    else:
        return GeographicBoundary, ConstraintSelection, InputData, ModelParameters
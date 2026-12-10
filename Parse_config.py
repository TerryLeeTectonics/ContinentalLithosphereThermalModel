# Terry Lee, 2026
# Functions to parse the configuration parameters
# Import packages

# Function to parse GeographicBoundary
# -- Input argument: GeographicBoundary dictionary
# -- Return: lat_max, lat_min, lon_max, lon_min, and fixed_pixel_size
def parse_geobound(GeographicBoundary):
    lat_max = GeographicBoundary['lat_max']                           # Maximum latitude (North); °
    lat_min = GeographicBoundary['lat_min']                           # Minimum latitude (South); °
    lon_max = GeographicBoundary['lon_max']                           # Maximum longitude (East); °
    lon_min = GeographicBoundary['lon_min']                           # Minimum longitude (West); °
    fixed_pixel_size = GeographicBoundary['fixed_pixel_size']         # Fixed size when quadtree setting is off; m

    # Return
    return lat_max, lat_min, lon_max, lon_min, fixed_pixel_size

# Function to parse ConstraintSelection
# -- Input argument: ConstraintSelection dictionary
# -- Return: Run_Ts, Run_D95, Run_Curie, Run_Moho, and Run_LAB
def parse_constraintselection(ConstraintSelection):
    Run_Ts = ConstraintSelection['Run_Ts']           # Decide to run D95 or not
    Run_D95 = ConstraintSelection['Run_D95']         # Decide to run D95 or not
    Run_Curie = ConstraintSelection['Run_Curie']     # Decide to run Curie depth or not
    Run_Moho = ConstraintSelection['Run_Moho']       # Decide to run Moho dataset or not
    Run_LAB = ConstraintSelection['Run_LAB']         # Decide to run LAB or not

    # Return
    return Run_Ts, Run_D95, Run_Curie, Run_Moho, Run_LAB

# Function to parse D95
# -- Input argument: D95 dictionary
# -- Return: fname_EQ_catalog, min_EQ_cutoff, quadtree, and maximum_pixel_size
def parse_d95(D95):
    fname_EQ_catalog = D95['fname_EQ_catalog']                        # File name to earthquake catalog (csv)
    min_EQ_cutoff = D95['min_EQ_cutoff']                              # Minimum earthquake cutoff of each pixel
    quadtree = D95['quadtree']                                        # Quadtree setting; on = True, off = False
    maximum_pixel_size = D95['maximum_pixel_size']                    # Maximum pixel size when quadtree setting is on; m
    
    # Return
    return fname_EQ_catalog, min_EQ_cutoff, quadtree, maximum_pixel_size

# Function to parse InputUncertainty
# -- Input argument: InputUncertainty dictionary
# -- Return: Ts_uncer_variable, Ts_uncer, D95_T_uncer_variable, D95_T_uncer, Curie_z_uncer_variable, Curie_z_uncer_fix, Curie_T_uncer, Mohoz_uncer_variable, Mohoz_uncer, MohoT_uncer_variable, MohoT_uncer
def parse_inputuncertainty(InputUncertainty):
    Ts_uncer_variable = InputUncertainty['Ts_uncer_variable']           # Determine to use spatially variable surface temperature uncertainty or not
    Ts_uncer = InputUncertainty['Ts_uncer']                             # Fixed surface temperature uncertainty; °C [float]
    D95_T_uncer_variable = InputUncertainty['D95_T_uncer_variable']     # Determine to use spatially variable D95 temperature uncertainty or not
    D95_T_uncer = InputUncertainty['D95_T_uncer']                       # Fixed D95 temperature uncertainty; m [float]
    Curie_z_uncer_variable = InputUncertainty['Curie_z_uncer_variable'] # Determine to use spatially variable Curie depth uncertainty or not
    Curie_z_uncer_fix = InputUncertainty['Curie_z_uncer_fix']           # Fixed curie depth uncertainty; m [float]
    Curie_T_uncer = InputUncertainty['Curie_T_uncer']                   # Curie depth temperature uncertainty; °C [float]
    Mohoz_uncer_variable = InputUncertainty['Mohoz_uncer_variable']     # Determine to use spatially variable Moho depth uncertainty or not
    Mohoz_uncer = InputUncertainty['Mohoz_uncer']                       # Fixed crustal thickness uncertainty; m [float]
    MohoT_uncer_variable = InputUncertainty['MohoT_uncer_variable']     # Determine to use spatially variable Moho temperature uncertainty or not
    MohoT_uncer = InputUncertainty['MohoT_uncer']                       # Fixed crustal thickness uncertainty; m [float]
    
    # Return
    return Ts_uncer_variable, Ts_uncer, D95_T_uncer_variable, D95_T_uncer, Curie_z_uncer_variable, Curie_z_uncer_fix, Curie_T_uncer, Mohoz_uncer_variable, Mohoz_uncer, MohoT_uncer_variable, MohoT_uncer

# Function to parse InputData
# -- Input argument: InputData dictionary
# -- Return: fname_Ts, fname_Ts_uncer, fname_heatflow, fname_D95_T_uncer, fname_Curie, fname_Curie_z_uncer, fname_MohoT, fname_MohoT_uncer, fname_Mohoz, fname_Mohoz_uncer, fname_LAB
def parse_inputdata(InputData):
    fname_Ts = InputData['fname_Ts']                         # File name to surface heat flow data (tif)
    fname_Ts_uncer = InputData['fname_Ts_uncer']             # File name to D95 temperature uncertainty data (tif)
    fname_heatflow = InputData['fname_heatflow']             # File name to surface heat flow data (tif)
    fname_D95_T_uncer = InputData['fname_D95_T_uncer']       # File name to D95 temperature uncertainty data (tif)
    fname_Curie_z = InputData['fname_Curie']                 # File name to Curie depth (tif)
    fname_Curie_z_uncer = InputData['fname_Curie_z_uncer']   # File name to spatially variable Curie depth uncertainty (tif)
    fname_MohoT = InputData['fname_MohoT']                   # File name to Moho temperature data (tif)
    fname_MohoT_uncer = InputData['fname_MohoT_uncer']       # File name to spatially variable Moho temperature uncertainty data (tif)
    fname_Mohoz = InputData['fname_Mohoz']                   # File name to crustal thickness data (tif)
    fname_Mohoz_uncer = InputData['fname_Mohoz_uncer']       # File name to spatially variable Moho depth uncertainty data (tif)
    fname_LAB = InputData['fname_LAB']                       # File name to LAB depth (tif)

    # Return
    return fname_Ts, fname_Ts_uncer, fname_heatflow, fname_D95_T_uncer, fname_Curie_z, fname_Curie_z_uncer, fname_MohoT, fname_MohoT_uncer, fname_Mohoz, fname_Mohoz_uncer, fname_LAB

# Function to parse ModelParameters
# -- Input argument: ModelParameters dictionary
# -- Return: D95_T_config, Curie_depth_T, Qs_cutoff, Iteration, T0_range, k_range, H0_range, qm_range, LAB_T_range, NRMSE_threshold, Max_goodfit_profile, Uncertainty_box_fitting, Diffusion_2D, Diffusion_time
def parse_modelparameters(ModelParameters):
    D95_T_config = ModelParameters['D95_T_config']                        # D95 temperature; °C
    Curie_depth_T = ModelParameters['Curie_depth_T']                      # Temperature of the Curie depth; °C
    Qs_cutoff = ModelParameters['Qs_cutoff']                              # Allowable difference between model Qs and observed Qs; mW m-2
    Iteration = ModelParameters['Iteration']                              # Number of iterations during thermal modeling
    T0_range = ModelParameters['T0_range']                                # Range of surface temperature; °C
    k_range = ModelParameters['k_range']                                  # Range of thermal conductivity; W m-1 °C-1
    H0_range = ModelParameters['H0_range']                                # Range of surface radiogenic heat production; W m-3
    qm_range = ModelParameters['qm_range']                                # Range of mantle heat flow; W m-2
    LAB_T_range = ModelParameters['LAB_T_range']                          # Range of temperature at LAB; °C
    Diffusion_2D = ModelParameters['Diffusion_2D']                        # Option if model will conduct 2D lateral heat diffusion at each depth
    Diffusion_time = ModelParameters['Diffusion_time']                    # Total lateral heat diffusion time; Myr

    # Return
    return D95_T_config, Curie_depth_T, Qs_cutoff, Iteration, T0_range, k_range, H0_range, qm_range, LAB_T_range, Diffusion_2D, Diffusion_time


    
# Terry Lee, 2025
# Functions to parse the configuration parameters
# Import packages

# Function to parse GeographicBoundary
# -- Input argument: GeographicBoundary dictionary
# -- Return: lat_max, lat_min, lon_max, lon_min, and maximum_pixel_size
def parse_geobound(GeographicBoundary):
    lat_max = GeographicBoundary['lat_max']                           # Maximum latitude (North); °
    lat_min = GeographicBoundary['lat_min']                           # Minimum latitude (South); °
    lon_max = GeographicBoundary['lon_max']                           # Maximum longitude (East); °
    lon_min = GeographicBoundary['lon_min']                           # Minimum longitude (West); °
    maximum_pixel_size = GeographicBoundary['maximum_pixel_size']     # Maximum pixel size when quadtree setting is on; m

    # Return
    return lat_max, lat_min, lon_max, lon_min, maximum_pixel_size

# Function to parse ConstraintSelection
# -- Input argument: ConstraintSelection dictionary
# -- Return: Run_D95, Run_Curie, Run_Moho, and Run_LAB
def parse_constraintselection(ConstraintSelection):
    Run_D95 = ConstraintSelection['Run_D95']         # Decide to run D95 or not
    Run_Curie = ConstraintSelection['Run_Curie']     # Decide to run Curie depth or not
    Run_Moho = ConstraintSelection['Run_Moho']       # Decide to run Moho dataset or not
    Run_LAB = ConstraintSelection['Run_LAB']         # Decide to run LAB or not

    # Return
    return Run_D95, Run_Curie, Run_Moho, Run_LAB

# Function to parse D95
# -- Input argument: D95 dictionary
# -- Return: fname_EQ_catalog, min_EQ_cutoff, quadtree, and fixed_pixel_size
def parse_d95(D95):
    fname_EQ_catalog = D95['fname_EQ_catalog']         # File name to earthquake catalog (csv)
    min_EQ_cutoff = D95['min_EQ_cutoff']               # Minimum earthquake cutoff of each pixel
    quadtree = D95['quadtree']                         # Quadtree setting; on = True, off = False
    fixed_pixel_size = D95['fixed_pixel_size']         # Fixed size when quadtree setting is off; m

    # Return
    return fname_EQ_catalog, min_EQ_cutoff, quadtree, fixed_pixel_size

# Function to parse InputData
# -- Input argument: InputData dictionary
# -- Return: fname_heatflow, fname_Curie, fname_MohoT, fname_MohoT_uncer, fname_Mohoz, and fname_LAB
def parse_inputdata(InputData):
    fname_heatflow = InputData['fname_heatflow']             # File name to surface heat flow data (tif)
    fname_Curie = InputData['fname_Curie']                   # File name to Curie depth (tif)
    fname_MohoT = InputData['fname_MohoT']                   # File name to Moho temperature data (tif)
    fname_MohoT_uncer = InputData['fname_MohoT_uncer']       # File name to Moho temperature uncertainty data (tif)
    fname_Mohoz = InputData['fname_Mohoz']                   # File name to crustal thickness data (tif)
    fname_LAB = InputData['fname_LAB']                       # File name to LAB depth (tif)

    # Return
    return fname_heatflow, fname_Curie, fname_MohoT, fname_MohoT_uncer, fname_Mohoz, fname_LAB

# Function to parse ModelParameters
# -- Input argument: ModelParameters dictionary
# -- Return: Curie_depth_T, Iteration, T0_range, k_range, H0_range, qm_range, goodfit, moderatefit, D95_T_config, Max_goodfit_profile, LAB_T_config,
#    Uncertainty_box_fitting, Diffusion_2D, and Diffusion_time
def parse_modelparameters(ModelParameters):
    Curie_depth_T = ModelParameters['Curie_depth_T']                      # Temperature of the mid-crust constraint
    Iteration = ModelParameters['Iteration']                              # Number of iterations during thermal modeling
    T0_range = ModelParameters['T0_range']                                # Range of surface temperature; °C
    k_range = ModelParameters['k_range']                                  # Range of thermal conductivity; W m-1 °C-1
    H0_range = ModelParameters['H0_range']                                # Range of surface radiogenic heat production; W m-3
    qm_range = ModelParameters['qm_range']                                # Range of mantle heat flow; W m-2
    goodfit = ModelParameters['goodfit']                                  # Good-fit cutoff for NRMSE
    moderatefit = ModelParameters['moderatefit']                          # Moderate-fit cutoff for NRMSE
    D95_T_config = ModelParameters['D95_T_config']                        # D95 temperature; °C
    Max_goodfit_profile = ModelParameters['Max_goodfit_profile']          # Maximum number of good-fit profiles until the model is satisfied
    LAB_T_config = ModelParameters['LAB_T_config']                        # LAB temperature; °C
    Uncertainty_box_fitting = ModelParameters['Uncertainty_box_fitting']  # Option if the model use temperature-depth uncertainty fitting
    Diffusion_2D = ModelParameters['Diffusion_2D']                        # Option if model will conduct 2D lateral heat diffusion at each depth slice
    Diffusion_time = ModelParameters['Diffusion_time']                    # Total lateral heat diffusion time; Myr

    # Return
    return Curie_depth_T, Iteration, T0_range, k_range, H0_range, qm_range, goodfit, moderatefit, D95_T_config, Max_goodfit_profile, LAB_T_config, Uncertainty_box_fitting, Diffusion_2D, Diffusion_time


    
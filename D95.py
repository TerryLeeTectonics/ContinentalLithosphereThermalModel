# Terry Lee, 2025
# Import packages
import pandas as pd
import numpy as np
from osgeo import gdal, osr
from tqdm import tqdm

# Function to read earthquake catalog
# -- Input arguments of the file path of the earthquake catalog
# -- Return pandas dataframes of earthquake latitude, longitude, and depth
def read_EQ(fname_EQ_catalog):
    # Load Seismic data
    EQ_data = pd.read_csv(fname_EQ_catalog)   # Read catalog
    EQ_lon = EQ_data['lon']                   # Extract longitude
    EQ_lat = EQ_data['lat']                   # Extract latitude
    EQ_depth = EQ_data['dep']                 # Extract hypocenter depth

    # Return
    return EQ_lat, EQ_lon, EQ_depth

# Function for bootstrap resampling to calculate uncertainty
# -- Input arguments of iteration amount (n), how many resampling per iteration (size_frac), input sorted depth array (sorted_depth), and D-value
# -- Return standard deviation of resampled D95
def bootstrap_uncer(n, size_frac, sorted_depth, D95):
    # Calculate uncertainty with bootstrap resampling
    D_depth_resample = np.zeros((n))                           # Define an empty array with a length of n to store sampled D95
    resample_n = int(np.round(len(sorted_depth) * size_frac))  # Define the amount of resample for iteration

    # Start resampling
    for i in range(n):
        # Resample earthquake depth
        resample_dep = np.random.choice(sorted_depth, size = resample_n, replace = True)
        # Sort the resample depth
        resample_dep = np.sort(resample_dep)
        # Calculate D95 and append it to the resampled array
        D_depth_resample[i] = np.percentile(resample_dep, D95)                 

    # Get the standard deviation from the resampled distribution as reported uncertainty
    std = np.std(D_depth_resample)   

    # Return
    return std

# Function for calculating D95 with quadtree data structure
# -- Input earthquake latitude (df), longitude (df), depth(df), shape of the grid, maximum latitude, minimum latitude, minimum longitude, maximum longitude,
#    maximum pixel size (°), and minimum earhquake cutoff number
# -- Return numpy arrays of quadtree D95, D95 uncertainty, and number of earthquake per pixel
def d95_quad(EQ_lat, EQ_lon, EQ_depth, shape, lat_max, lat_min, lon_min, lon_max, maximum_pixel_size_deg, min_EQ_cutoff):
    # Set D-value: Percentile for defining seismogenic depth; 95%
    D95 = 95

    # For numbering
    nx = 0
    ny = 0

    # Resampling paramters
    n = 1000
    size_frac = 1

    # Define empty array for D95 binning
    N = np.zeros(shape)
    D_depth = np.zeros(shape)
    D95_uncer = np.zeros(shape)

    # Boolean array for quad tree structure method; to evaluate if each pixel has enough earthquake data (n >= 30)
    bool_tf = np.array((True, False))

    # Define quad tree sizes (x by x)
    quad_size = 1
    quad_size_2 = quad_size * 2                                               # Second-order tree shape
    quad_size_4 = quad_size_2 * 2                                             # Third-order tree shape
    quad_size_8 = quad_size_4 * 2                                             # Fourth-order tree shape

    ## Here start D95 modeling
    # Search goes spatially from North to South and West to East for each row
    # North to south (y direction)
    # ***FIRST ORDER TREE***
    print('Start D95 calculation with quadtree structure.')
    print('')
    for yi in tqdm(np.linspace(lat_max, lat_min, int(np.ceil(shape[0] / quad_size_8)))):       # (start, end, length) 
        # West to east (x direction)
        for xi in np.linspace(lon_min, lon_max, int(np.ceil(shape[1] / quad_size_8))):         # (start, end, length)

            # Initial pixel size equal to maximum pixel size
            increment_adapt = maximum_pixel_size_deg
            # Find the matching earthquake latitude in that bin
            ind_lat = np.where((EQ_lat <= yi) & (EQ_lat > (yi - increment_adapt)))
            # Find the matching earthquake longitude in that bin
            ind_lon = np.where((EQ_lon >= xi) & (EQ_lon < (xi + increment_adapt)))
            ind_latlon = np.intersect1d(ind_lat, ind_lon)                      # Find the matching latitude-longitude pairs

            # If the amount of earthquake at the parent bin is less than 30
            if len(ind_latlon) < min_EQ_cutoff: 
                for yf in range(nx, nx + 8, 1):
                    for xf in range(ny, ny + 8, 1):
                        # If the index location is smaller than the array size
                        if (yf <= (shape[1] - 1)) and (xf <= (shape[0] - 1)):
                            D_depth[xf][yf] = np.nan        # Define that pixel as NaN
                            D95_uncer[xf][yf] = np.nan      # Define that pixel as NaN

            # If the number of earthquake in the parent bin is greater than 120, proceed to calculate D95 in higher order tree structure
            elif len(ind_latlon) > (min_EQ_cutoff * 4):
    
                # ***SECOND ORDER TREE***
                increment_adapt = increment_adapt / 2                                     # Update pixel size in second-order tree; Size_max / 2

                ind_latlon_2 = np.empty((quad_size_2, quad_size_2), dtype = object)       # 2 x 2 grid within a larger grid for storing EQ indices

                ind_latlon_2_bool = np.zeros((quad_size_2, quad_size_2))                  # 2 x 2 grid within a larger grid for filtering

                nf = 1      # Factor to make sure it is binned in the correct location
    
                # Loop through 2 x 2 grid within the larger grid
                for yf in range(0, quad_size_2, 1):
                    for xf in range(0, quad_size_2, 1):
                        # Find the matching earthquake latitude in that bin
                        ind_lat_2 = np.where((EQ_lat <= (yi - (increment_adapt * yf))) & (EQ_lat > (yi - (increment_adapt * (yf + nf)))))
                        # Find the matching earthquake longitude in that bin
                        ind_lon_2 = np.where((EQ_lon >= (xi + (increment_adapt * xf))) & (EQ_lon < (xi + (increment_adapt * (xf + nf)))))
                        ind_latlon_2[xf][yf] = np.intersect1d(ind_lat_2, ind_lon_2)     # Find the matching latitude-longitude pairs

                        # Second-order tree filtering: Make sure each grid has at less 30 earthquakes
                        if len(ind_latlon_2[xf][yf]) >= min_EQ_cutoff:    # If that grid is greater or equal to 30 earthquakes
                            ind_latlon_2_bool[xf][yf] = True       # Define that grid as 'True'
                        else:                                      # If that grid is less than 30 earthquakes
                            ind_latlon_2_bool[xf][yf] = False      # Define that grid as 'Flase'
                
                # Project 2 x 2 grid into a 8 x 8 grid within the larger grid
                ind_latlon_2_v2 = ind_latlon_2[np.repeat(np.arange(ind_latlon_2.shape[0]), 4), :]
                ind_latlon_2_v2 = ind_latlon_2_v2[:, np.repeat(np.arange(ind_latlon_2_v2.shape[1]), 4)]

                # Second-order tree filtering result
                ind_latlon_2_bool_inters = np.intersect1d(ind_latlon_2_bool, bool_tf)

                # If each grid in a 2 x 2 setting has at least 30 earthquakes --> proceed to third-order tree (4 x 4 grid)
                if len(ind_latlon_2_bool_inters) == 1 and ind_latlon_2_bool_inters[0] == True:
        
                    # ***THIRD ORDER TREE***
                    increment_adapt = increment_adapt / 2
    
                    ind_latlon_4 = np.empty((quad_size_4, quad_size_4), dtype = object)       # 4 x 4 grid within a larger grid for storing EQ indices

                    ind_latlon_4_bool = np.zeros((quad_size_4, quad_size_4))                  # 4 x 4 grid within a larger grid for filtering
        
                    # Loop through third-order tree, a 4 x 4 grid within the larger grid
                    for yf in range(0, quad_size_4, 1):
                        for xf in range(0, quad_size_4, 1):  
                            # Find the matching earthquake latitude in that bin
                            ind_lat_4 = np.where((EQ_lat <= (yi - (increment_adapt * yf))) & (EQ_lat > (yi - (increment_adapt * (yf + nf)))))
                            # Find the matching earthquake longitude in that bin
                            ind_lon_4 = np.where((EQ_lon >= (xi + (increment_adapt * xf))) & (EQ_lon < (xi + (increment_adapt * (xf + nf)))))
                            ind_latlon_4[xf][yf] = np.intersect1d(ind_lat_4, ind_lon_4)       # Find the matching latitude-longitude pairs
                
                            # Third-order tree (4 x 4 grid) filtering: Make sure each grid has at less 30 earthquakes
                            if len(ind_latlon_4[xf][yf]) > min_EQ_cutoff:   # If that grid is greater or equal to 30 earthquakes
                                ind_latlon_4_bool[xf][yf] = True     # Define that grid as 'True'
                            else:                                    # If that grid is less than 30 earthquakes
                                ind_latlon_4_bool[xf][yf] = False    # Define that grid as 'Flase'
                    
                    # Project 4 x 4 grid into a 8 x 8 grid within the larger grid            
                    ind_latlon_4_v2 = ind_latlon_4[np.repeat(np.arange(ind_latlon_4.shape[0]), 2), :]
                    ind_latlon_4_v2 = ind_latlon_4_v2[:, np.repeat(np.arange(ind_latlon_4_v2.shape[1]), 2)]

                    # Third-order tree filtering result
                    ind_latlon_4_bool_inters = np.intersect1d(ind_latlon_4_bool, bool_tf)
        
                    # If each grid in a 4 x 4 setting (third-order tree) has at least 30 earthquakes --> proceed to fourth-order tree (8 x 8 grid)
                    if len(ind_latlon_4_bool_inters) == 1 and ind_latlon_4_bool_inters[0] == True:
            
                        ## ***FOURTH-ORDER TREE***
                        increment_adapt = increment_adapt / 2
        
                        ind_latlon_8 = np.empty((quad_size_8, quad_size_8), dtype = object)      # 8 x 8 grid within a larger grid for storing EQ indices
            
                        ind_latlon_8_bool = np.zeros((quad_size_8, quad_size_8))                 # 8 x 8 grid within a larger grid for filtering 

                        # Loop through fourth-order tree, a 8 x 8 grid within the larger grid
                        for yf in range(0, quad_size_8, 1):
                            for xf in range(0, quad_size_8, 1):
                                # Find the matching earthquake latitude in that bin
                                ind_lat_8 = np.where((EQ_lat <= (yi - (increment_adapt * yf))) & (EQ_lat > (yi - (increment_adapt * (yf + nf)))))
                                # Find the matching earthquake longitude in that bin
                                ind_lon_8 = np.where((EQ_lon >= (xi + (increment_adapt * xf))) & (EQ_lon < (xi + (increment_adapt * (xf + nf)))))
                                ind_latlon_8[xf][yf] = np.intersect1d(ind_lat_8, ind_lon_8)     # Find the matching latitude-longitude pairs

                                # Third order tree (8 x 8 grid) filtering: Make sure each grid has at less 30 earthquakes
                                if len(ind_latlon_8[xf][yf]) >= min_EQ_cutoff:  # If that grid is greater or equal to 30 earthquakes
                                    ind_latlon_8_bool[xf][yf] = True    # Define that grid as 'True'
                                else:                                   # If that grid is less than 30 earthquakes
                                    ind_latlon_8_bool[xf][yf] = False   # Define that grid as 'Flase'
                        
                        # Fourth-order tree filtering result
                        ind_latlon_8_bool_inters = np.intersect1d(ind_latlon_8_bool, bool_tf)

                        # If each grid in an 8 x 8 setting (fourth-order tree) has at least 30 earthquakes --> Calculate D95 in fourth-order tree
                        if len(ind_latlon_8_bool_inters) == 1 and ind_latlon_8_bool_inters[0] == True:
                            # Loop through actual model location
                            for yf in range(nx, nx + quad_size_8, 1):        # Loop through y direction (North to South)
                                for xf in range(ny, ny + quad_size_8, 1):    # Loop through x direction (West to East)
                                    if (yf <= (shape[1] - 1)) and (xf <= (shape[0] - 1)):
                                        # Get the correct index
                                        x_ind = xf - ny        
                                        y_ind = yf - nx
                        
                                        N[xf][yf] = len(ind_latlon_8[x_ind][y_ind])                           # Get the amount of earthquake at that bin  
                                        sorted_depth = np.sort(EQ_depth.iloc[ind_latlon_8[x_ind][y_ind]])     # Sort depth in ascending order
                                        D_depth[xf][yf] = np.percentile(sorted_depth, D95)                    # Calculate the D95 depth

                                        # Calculate uncertainty with bootstrap resampling
                                        std = bootstrap_uncer(n, size_frac, sorted_depth, D95)
                                        # Append uncertainty to empty array
                                        D95_uncer[xf][yf] = std
                        
                        # If each grid in an 8 x 8 setting (fourth-order tree) doesn't have at least 30 earthquakes --> Calculate D95 in third-order tree
                        else:
                            # Loop through actual model location
                            for yf in range(nx, nx + quad_size_8, 1):      # Loop through y direction (North to South)
                                for xf in range(ny, ny + quad_size_8, 1):  # Loop through x direction (West to East)
                                    if (yf <= (shape[1] - 1)) and (xf <= (shape[0] - 1)):
                                        # Get the correct index
                                        x_ind = xf - ny
                                        y_ind = yf - nx
                        
                                        N[xf][yf] = len(ind_latlon_4_v2[x_ind][y_ind])                             # Get the amount of earthquake at that bin 
                                        sorted_depth = np.sort(EQ_depth.iloc[ind_latlon_4_v2[x_ind][y_ind]])       # Sort depth in ascending order
                                        D_depth[xf][yf] = np.percentile(sorted_depth, D95)                         # Calculate and append the D95 depth

                                        # Calculate uncertainty with bootstrap resampling
                                        std = bootstrap_uncer(n, size_frac, sorted_depth, D95)
                                        # Append uncertainty to empty array
                                        D95_uncer[xf][yf] = std 
                        
                    # If each grid in an 4 x 4 setting (third-order tree) doesn't have at least 30 earthquakes --> Calculate D95 in second-order tree
                    else:
                        # Loop through actual model location
                        for yf in range(nx, nx + quad_size_8, 1):        # Loop through y direction (North to South)
                            for xf in range(ny, ny + quad_size_8, 1):    # Loop through x direction (West to East)
                                if (yf <= (shape[1] - 1)) and (xf <= (shape[0] - 1)):
                                    # Get the correct index
                                    x_ind = xf - ny
                                    y_ind = yf - nx
                    
                                    N[xf][yf] = len(ind_latlon_2_v2[x_ind][y_ind])                         # Get the amount of earthquake at that bin 
                                    sorted_depth = np.sort(EQ_depth.iloc[ind_latlon_2_v2[x_ind][y_ind]])   # Sort depth in ascending order
                                    D_depth[xf][yf] = np.percentile(sorted_depth, D95)                     # Calculate and append the D95 depth

                                    # Calculate uncertainty with bootstrap resampling
                                    std = bootstrap_uncer(n, size_frac, sorted_depth, D95)
                                    # Append uncertainty to empty array
                                    D95_uncer[xf][yf] = std
                    
                # If each grid in an 2 x 2 setting (second-order tree) doesn't have at least 30 earthquakes --> Calculate D95 in first-order tree   
                else:
                    # Loop through actual model location
                    for yf in range(nx, nx + quad_size_8, 1):       # Loop through y direction (North to South)
                        for xf in range(ny, ny + quad_size_8, 1):   # Loop through x direction (West to East)
                            if (yf <= (shape[1] - 1)) and (xf <= (shape[0] - 1)):
                                N[xf][yf] = len(ind_latlon)                           # Get the amount of earthquake at that bin 
                                sorted_depth = np.sort(EQ_depth.iloc[ind_latlon])     # Sort depth in ascending order
                                D_depth[xf][yf] = np.percentile(sorted_depth, D95)    # Calculate and append the D95 depth

                                # Calculate uncertainty with bootstrap resampling
                                std = bootstrap_uncer(n, size_frac, sorted_depth, D95)
                                # Append uncertainty to empty array
                                D95_uncer[xf][yf] = std               

            else:
                # Loop through actual model location
                for yf in range(nx, nx + quad_size_8, 1):        # Loop through y direction (North to South)
                    for xf in range(ny, ny + quad_size_8, 1):    # Loop through x direction (West to East)
                        if (yf <= (shape[1] - 1)) and (xf <= (shape[0] - 1)):
                        
                            N[xf][yf] = len(ind_latlon)                            # Get the amount of earthquake at that bin 
                            sorted_depth = np.sort(EQ_depth.iloc[ind_latlon])      # Sort depth in ascending order
                            D_depth[xf][yf] = np.percentile(sorted_depth, D95)     # Calculate and append the D95 depth

                            # Calculate uncertainty with bootstrap resampling
                            std = bootstrap_uncer(n, size_frac, sorted_depth, D95)
                            # Append uncertainty to empty array
                            D95_uncer[xf][yf] = std

            # Update ny during each loop from West to East
            nx = nx + quad_size_8

        # Reset ny after looping through each row    
        nx = 0

        # Update nx after during each loop from North to South
        ny = ny + quad_size_8

    ## Here export D95 modeling result
    # Convert empty bin to nan
    D_depth = np.where(D_depth == 0, np.nan, D_depth)
    D95_uncer = np.where(D95_uncer == 0, np.nan, D95_uncer)
    N = np.where(N == 0, np.nan, N)

    return D_depth, D95_uncer, N

# Function to calculate D95 in a fixed bin width
# -- Input earthquake latitude (df), longitude (df), depth (df), fixed pixel size (m), maximum latitude, minimum latitude, minimum longitude, maximum longitude,
#    and minimum earthquake cutoff number
# -- Return numpy arrays of D95, D95 uncertainty, number of earthquake per pixel, and fixed pixel size (°)
def d95_fix(EQ_lat, EQ_lon, EQ_depth, fixed_pixel_size, lat_max, lat_min, lon_min, lon_max, min_EQ_cutoff):

    # Parameter for resampling
    n = 1000
    size_frac = 1
    
    ## Here set model geographic extents
    fixed_pixel_size_deg = (fixed_pixel_size / 1000) / 111                  # Fixed bin width; meter to unit [=] degree 

    fixed_shape = [len(np.arange(lat_max, lat_min + fixed_pixel_size_deg, -fixed_pixel_size_deg)), \
                   len(np.arange(lon_min, lon_max + fixed_pixel_size_deg, -fixed_pixel_size_deg))]
                   
    # Longitude and latitude model boundary
    print('Longitude bound:', lon_min, lon_max)
    print('Latitude bound:', lat_min, lat_max)
    print('D95 resolution:', fixed_pixel_size_deg, 'degree')
    print('')

    # Create empty array to store D95 result
    N = np.zeros(fixed_shape)
    D_depth = np.zeros(fixed_shape)
    D95_uncer = np.zeros(fixed_shape)

    ## Search goes spatially from North to South and West to East for each row
    # North to south (y direction)
    print('Start D95 calculation with fixed pixel size.')
    print('')
    for yi in tqdm(np.linspace(lat_max, lat_min, fixed_shape[0])):                       # (start, end, shape) 
        # West to east (x direction)
        for xi in np.linspace(lon_min, lon_max, fixed_shape[1]):                         # (start, end, shape)
    
            ind_lat = np.where((EQ_lat <= yi) & (EQ_lat > (yi - fixed_pixel_size)))
            ind_lon = np.where((EQ_lon >= xi) & (EQ_lon < (xi + fixed_pixel_size)))
    
            ind_latlon = np.intersect1d(ind_lat, ind_lon)
            N[nx][ny] = len(ind_latlon)
    
            if len(ind_latlon) >= min_EQ_cutoff:
                sorted_depth = np.sort(EQ_depth.iloc[ind_latlon])              # Sort depth in ascending order
                D_depth[nx][ny] = np.percentile(sorted_depth, D95)             # Calculate the D95 depth

                # Calculate uncertainty with bootstrap resampling
                std = bootstrap_uncer(n, size_frac, sorted_depth, D95)
                # Append uncertainty to empty array
                D95_uncer[xf][yf] = std
    
        ## Update ny during each loop from West to East
        ny = ny + 1

    ## Reset ny after looping through each row    
    ny = 0

    ## Update nx after during each loop from North to South
    nx = nx + 1

    # Convert empty bin to nan
    D_depth = np.where(D_depth == 0, np.nan, D_depth)
    D95_uncer = np.where(D95_uncer == 0, np.nan, D95_uncer)
    N = np.where(N == 0, np.nan, N)

    # Return
    return D_depth, D95_uncer, N, fixed_pixel_size_deg


## Function to resample numpy array
## -- Input argument: original array, minimum longitude, maximum latitude, fixed pixel size (°), and minimum pixel size (°)
## -- Return a resampled data in a numpy array
def d95_fix_tif(data, lon_min, lat_max, fixed_pixel_size_deg, minimum_pixel_size_deg):
    # Here create a GeoTIF for fixed pixel size D95
    data_shape = np.shape(data)    # Get shape of data
    height = data_shape[0]         # Define height dimension
    width = data_shape[1]          # Define width dimension
    bands = 1                      # Only 1 band
    
    # Get geotransform
    geotransform = (lon_min, fixed_pixel_size_deg, 0, lat_max, 0, -fixed_pixel_size_deg)  
    
    # Create a tif and define its spatial information
    driver = gdal.GetDriverByName('MEM')                    
    data_tif = driver.Create('', width, height, bands, gdal.GDT_Float32)    # Create a tif
    data_tif.SetGeoTransform(geotransform)
    
    # Set coordinate system and insert data
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)                           # Set the spatial reference to EPSG:4326 (WGS 84)
    data_tif.SetProjection(srs.ExportToWkt())
    data_tif.GetRasterBand(1).WriteArray(data)

    # Resample data to the minimum pixel size
    data_tif = gdal.Warp('', data_tif, format = 'MEM', dstSRS = 'EPSG:4326',
                    outputBounds = window, xRes = minimum_pixel_size_deg, yRes = minimum_pixel_size_deg)

    # Save tif as array
    data_arr = data_tif.ReadAsArray()                  # Read tif as numpy array
    data_arr = np.flipud(data_arr)                      # Flip data upside-down
    data_arr = np.where(data_arr < 0, np.nan, data_arr)  # Replace value <0 with NaN

    data_tif = None

    # Return
    return data_arr
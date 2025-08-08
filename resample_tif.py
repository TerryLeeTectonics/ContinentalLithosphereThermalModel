# Terry Lee, 2025
# Import packages
from osgeo import gdal, osr
import numpy as np

# Function to resample tif to a certain extent and resolution
# Input minimum longitude, maximum latitude, maximum longitude, minimum latitude, resolution (°), and filename of original tif
# Return a numpy array of resampled tif
def resample_tif(lon_min, lat_max, lon_max, lat_min, res, fname):

    window = (lon_min, lat_max, lon_max, lat_min + res)    # Define cropping window
    tif = gdal.Open(fname)
    warp = gdal.Warp('', tif, format = 'MEM', dstSRS = 'EPSG:4326',
                     outputBounds = window, xRes = res, yRes = res)
    
    print('Dimension:')
    print('x Dimension:', warp.RasterXSize, ' ', 'y dimension:', warp.RasterYSize, ' ', 'Pixel resolution (°):', warp.GetGeoTransform()[1])
    print(' ')

    # Save tif as array
    tif_arr = warp.ReadAsArray()                       # Read tif as numpy array
    tif_arr = np.flipud(tif_arr)                       # Flip data upside-down
    tif_arr = np.where(tif_arr < 0, np.nan, tif_arr)   # Replace value smaller -10 with NaN
    warp = None                                        # Close tif

    # Return
    return tif_arr

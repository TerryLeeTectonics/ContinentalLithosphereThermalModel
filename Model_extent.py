## Terry Lee, 2025
## Function to calculate the minimum pixel size in unit of degree
# Input maximum pixel size (m)
# Return maximum pixel size (°), minimum pixel size (m), minimum pixel size (°)
def extent(maximum_pixel_size):
    # Here set model geographic extents
    maximum_pixel_size_deg = (maximum_pixel_size / 1000) / 111                          # Largest bin width; meter to unit [=] degree
    minimum_pixel_size = maximum_pixel_size / 8                                         # Smallest bin width; unit [=] m
    minimum_pixel_size_deg = (minimum_pixel_size / 1000) / 111                          # Smallest bin width; meter to unit [=] degree 
    
    return maximum_pixel_size_deg, minimum_pixel_size, minimum_pixel_size_deg
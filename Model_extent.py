## Terry Lee, 2025
## Function to calculate the minimum pixel size in unit of degree
# Input maximum pixel size (m), Run_D95, quadtree
# Return maximum pixel size (°), minimum pixel size (m), minimum pixel size (°)
def extent(maximum_pixel_size, Run_D95, quadtree = False):
    if Run_D95:
        if quadtree:
            # Here set model resolution
            maximum_pixel_size_deg = (maximum_pixel_size / 1000) / 111                          # Largest bin width; meter to unit [=] degree
            minimum_pixel_size = maximum_pixel_size / 8                                         # Smallest bin width; unit [=] m
            minimum_pixel_size_deg = (minimum_pixel_size / 1000) / 111                          # Smallest bin width; meter to unit [=] degree
        else:
            # Here set model resolution
            maximum_pixel_size_deg = (maximum_pixel_size / 1000) / 111                          # Largest bin width; meter to unit [=] degree
            minimum_pixel_size = maximum_pixel_size                                             # Fixed bin width; unit [=] m
            minimum_pixel_size_deg = (minimum_pixel_size / 1000) / 111                          # Fixed bin width; meter to unit [=] degree
    else:
        # Here set model resolution
        maximum_pixel_size_deg = (maximum_pixel_size / 1000) / 111                          # Largest bin width; meter to unit [=] degree
        minimum_pixel_size = maximum_pixel_size                                             # Fixed bin width; unit [=] m
        minimum_pixel_size_deg = (minimum_pixel_size / 1000) / 111                          # Fixed bin width; meter to unit [=] degree        
    
    return maximum_pixel_size_deg, minimum_pixel_size, minimum_pixel_size_deg
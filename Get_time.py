# Terry Lee, 2025
# Get current time

# Import packages
from datetime import datetime

# Function to get current time
# -- Input: 'start' or 'end'
# -- Return: Current time in string
def get_time(string):
    # Get current time as start time
    time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')   # Get current time
    print('Model ', string, ' time:', time)
    print('')

    # Return
    return time



    
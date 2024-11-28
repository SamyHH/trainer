###ENVIROMENT VARIABLES###

import os
import numpy as np

########VARIABLES#######
MODEL_TARGET = os.environ.get("MODEL_TARGET") #load the model variable target defined in the .env file
BUCKET_NAME = os.environ("BUCKET_NAME")


#######CONTANTS#######
LOCAL_REGISTRY_PATH =  os.path.join(os.path.expanduser('~'), "trainer", "trainer", "ml_logic") # check the correct path

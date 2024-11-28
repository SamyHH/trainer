###USE IT RESULTS AND MODELS###

from trainer.params import * #at the moment is defined to used only MODEL_TARGET

import glob
import os
import time
import pickle

from tensorflow import keras
from google.cloud import storage

###SAVE THE MODEL###

def save_model(model: keras.Model = None) -> None: ###Function returns none, indicating it doesn't produce a return value. It performs actions (saving the model) instead.
    """
    Local Storage: By default, the model is saved locally at a path derived from LOCAL_REGISTRY_PATH with a timestamp in the filename.
    Cloud Storage: If a variable MODEL_TARGET is set to 'gcs', the model is also uploaded to Google Cloud Storage (GCS).
    MLflow Integration: If MODEL_TARGET is set to 'mlflow', the model is saved to MLflow instead of GCS.
    """

    timestamp = time.strftime("%Y%m%d-%H%M%S")

    # Save the model locally
    model_path = os.path.join(LOCAL_REGISTRY_PATH, "models", f"{timestamp}.h5")
    model.save(model_path)

    print("✅ Model saved locally")

    if MODEL_TARGET == "gcs":
        from google.cloud import storage

        model_filename = model_path.split("/")[-1] # e.g. "20230208-161047.h5" for instance, is the file we get when we train the model
        client = storage.Client() #creates a client to interact with GCS. storage.Client() initializes a connection to Google Cloud Storage using credentials that are usually set up in the environment.
        bucket = client.bucket(BUCKET_NAME) #Accesses a specific bucket in Google Cloud Storage.
        blob = bucket.blob(f"models/{model_filename}") #Prepares a reference to where the file will be stored in the bucket.
        blob.upload_from_filename(model_path) #Uploads the local file to the specified blob in the storage bucket. Takes the local file located at model_path and uploads its contents to the cloud storage at the blob's location.

        print("✅ Model saved to GCS")

        return None

    return None


###PRINT WHERE THE MODEL WAS SAVED###
if __name__ == "__main__":
    if MODEL_TARGET == "gcs":
            print("saving to cloud")
    else:
        print("saving locally")

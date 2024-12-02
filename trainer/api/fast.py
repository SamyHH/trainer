from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.background import BackgroundTasks
from google.cloud import storage
from trainer.params import *

app = FastAPI()

# Allowing all middleware is optional, but good practice for dev purposes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

@app.get("/predict")
def predict():
    pass

@app.get("/download-model")
def download_model(exercise_id: int, background_tasks: BackgroundTasks):
    """
    Endpoint to download a model from Google Cloud Storage and serve it as a file.
    """

    client = storage.Client()
    blobs = list(client.get_bucket(BUCKET_NAME).list_blobs(prefix=f"models/{exercise_id}"))

    try:
        # Get the latest blob based on the updated timestamp
        latest_blob = max(blobs, key=lambda x: x.updated)
        local_temp_file = os.path.join(LOCAL_REGISTRY_PATH, "model.keras")

        # Download the blob to the local file
        latest_blob.download_to_filename(local_temp_file)
        print(f"Model downloaded to {local_temp_file}")

        # Schedule file cleanup after response is sent
        background_tasks.add_task(os.remove, local_temp_file)

        # Serve the file as a downloadable response
        return FileResponse(local_temp_file, media_type="application/octet-stream", filename="model.keras")

    except Exception as e:
        print(f"Error downloading model: {e}")
        raise HTTPException(status_code=500, detail="Failed to download the model")


# Define a root `/` endpoint
@app.get('/')
def root():
    return {'ok': True}

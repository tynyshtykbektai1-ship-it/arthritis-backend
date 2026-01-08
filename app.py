from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
from ultralytics import YOLO

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"],
)

try:
    model = YOLO('best.pt')
    print('model loaded succesfully')
except Exception as e:
    print('error model loading:' + e)


@app.get('/')
async def root():
    return {'message': 'arthritis detection api started'}
@app.post('/arthritis-detector')
async def predict_arthritis(file:UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    results = model(image)
    probs = results[0].probs
    class_id = int(probs.top1)
    confidence = float(probs.top1conf)
    print(results[0].names[class_id])
    print(round(confidence,3))
    return {
        'prediction': results[0].names[class_id],
        'confidence': round(confidence,3)
    }
        
import os
import sys

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

# чтобы helping_funcs находился при запуске из любой папки
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helping_funcs import add_synthetic_data, make_prediction_func, make_dashboard, DASHBOARD_PATH

app = FastAPI(title="Clustering regions")

INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html')


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX_PATH)


class SyntheticData(BaseModel):
    done: bool = False

class Prediction(BaseModel):
    done: bool = False
    file_name: str
    dashboard_url: str



@app.get("/create_data", response_model=SyntheticData)
def create_data() -> SyntheticData:
    add_synthetic_data()
    return {'done': True}


@app.get("/make_prediction", response_model=Prediction)
def make_prediction() -> Prediction:
    features, scaled = make_prediction_func()
    path = make_dashboard(features, scaled)
    return {'done': True, 'file_name': os.path.basename(path), 'dashboard_url': '/dashboard'}


@app.get("/dashboard")
def dashboard():
    if not os.path.exists(DASHBOARD_PATH):
        raise HTTPException(status_code=404, detail='Сначала вызовите /make_prediction')
    return FileResponse(DASHBOARD_PATH)

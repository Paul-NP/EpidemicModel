import io
import json
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from epidemmo import ModelBuilder, ModelIO
from epidemmo.model import EpidemicModel

import matplotlib
matplotlib.use("Agg")  # Обязательно до импорта pyplot
from matplotlib import pyplot as plt

from pathlib import Path






app = FastAPI(title="Epidemic Model API")


# --- 1. Схемы данных (Pydantic) ---

class ModelData(BaseModel):
    """Принимает JSON-структуру модели от фронтенда."""
    name: str
    stages: list[dict[str, Any]]
    factors: list[dict[str, Any]]
    flows: list[dict[str, Any]]
    duration: int


class VerificationResult(BaseModel):
    passed: bool
    errors: list[str]


class CSVResponse(BaseModel):
    csv_data: str


# --- 2. Класс математической модели ---

# --- 3. Слой кэширования ---

def _build_not_cached(canonical_json: str) -> EpidemicModel:
    model_io = ModelIO(struct_version='web_io')
    model = model_io.load_from_str(canonical_json)
    return model

def get_model(data: ModelData) -> EpidemicModel:
    canonical_json = json.dumps(data.model_dump(), sort_keys=True, ensure_ascii=False)
    return _build_not_cached(canonical_json)

@lru_cache(maxsize=64)
def _build_compute_cached(canonical_json: str) -> EpidemicModel:
    """Создаёт и решает модель, кэшируя результат по её каноническому JSON."""
    data = ModelData.model_validate_json(canonical_json)
    model = _build_not_cached(canonical_json)
    model.start(data.duration)
    return model

def get_computed_model(data: ModelData) -> EpidemicModel:
    canonical_json = json.dumps(data.model_dump(), sort_keys=True, ensure_ascii=False)
    return _build_compute_cached(canonical_json)


# --- 4. API Эндпоинты ---

@app.post("/api/verify")
async def verify_model(data: ModelData) -> VerificationResult:
    """Проверяет модель перед вычислениями (не требует кэширования расчётов)."""
    try:
        model = get_model(data)
        return VerificationResult(passed=True, errors=[])
    except Exception as e:
        return VerificationResult(passed=False, errors=[str(e)])


@app.post("/api/compute")
async def compute_model(data: ModelData) -> CSVResponse:
    """Возвращает CSV-таблицу результатов."""
    model: EpidemicModel = get_computed_model(data)
    df = model.result_df
    csv_text = df.to_csv(index_label="step")
    return CSVResponse(csv_data=csv_text)


@app.post("/api/get_png")
async def get_png(data: ModelData) -> Response:
    """Возвращает PNG-изображение графика."""
    model: EpidemicModel = get_computed_model(data)
    model.plot()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=300)
    plt.close("all")

    return Response(content=buf.getvalue(), media_type="image/png")

@app.post("/api/get_tex")
async def get_tex(data: ModelData) -> Response:
    """Возвращает LaTeX-код уравнений."""
    model = get_model(data)
    return Response(content=model.get_latex(), media_type="text/plain")


# В самом конце файла server.py:
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
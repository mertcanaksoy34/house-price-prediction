"""Local FastAPI entry point for the approved CatBoost inference contract."""

from contextlib import asynccontextmanager
from decimal import Decimal, InvalidOperation
import json
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .inference import (
    ARTIFACT_DIRECTORY, MAX_CATEGORY_LENGTH, PRICE_UNIT, ArtifactError, PredictionError, load_predictor,
)
from .preprocessing import AREA_MAX, AREA_MIN, FEATURE_COLUMNS, INPUT_CATEGORIES, MAX_ROOM_COUNT


MAX_BODY_BYTES = 4096
EXAMPLE = {
    "property_type": "House", "city": "Karachi", "location": "Example Location",
    "Area_in_Marla": 5, "baths": 2, "bedrooms": 3,
}
REQUEST_BODY = {
    "required": True,
    "content": {
        "application/json": {
            "schema": {
                "type": "object", "required": list(FEATURE_COLUMNS), "additionalProperties": False,
                "properties": {
                    **{key: {"type": "string", "minLength": 1, "maxLength": MAX_CATEGORY_LENGTH}
                       for key in INPUT_CATEGORIES},
                    "Area_in_Marla": {"type": "number", "minimum": AREA_MIN, "maximum": AREA_MAX},
                    **{key: {"type": "integer", "minimum": 0, "maximum": MAX_ROOM_COUNT}
                       for key in ("baths", "bedrooms")},
                },
            },
            "example": EXAMPLE,
        },
    },
}
logger = logging.getLogger(__name__)


class PredictionResponse(BaseModel):
    prediction: float
    model_id: str
    price_unit: str
    currency_verified: bool


def _strict_json_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON property.")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("Nonfinite JSON numbers are unsupported.")


async def read_property(request: Request) -> dict:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, detail="Expected application/json.")
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length) > 10:
            raise HTTPException(422, detail="Invalid Content-Length.")
        if int(length) > MAX_BODY_BYTES:
            raise HTTPException(413, detail="Request body exceeds the local limit.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise HTTPException(413, detail="Request body exceeds the local limit.")
        body.extend(chunk)
    try:
        record = json.loads(body.decode("utf-8"), parse_float=Decimal, parse_constant=_reject_constant,
                            object_pairs_hook=_strict_json_object)
    except (ValueError, InvalidOperation, UnicodeError, RecursionError) as error:
        raise HTTPException(422, detail="Expected a valid JSON property object.") from error
    if not isinstance(record, dict):
        raise HTTPException(422, detail="Expected one JSON property object.")
    return record


def load_local_artifact():
    directory = Path(os.getenv("HOUSE_PRICE_ARTIFACT_DIR", str(ARTIFACT_DIRECTORY)))
    return load_predictor(directory / "catboost_trial_11.cbm", directory / "artifact_metadata.json")


def create_app(loader=load_local_artifact, *, price_unit: str = PRICE_UNIT) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application):
        application.state.predictor = None
        try:
            application.state.predictor = await run_in_threadpool(loader)
        except ArtifactError:
            logger.warning("Verified local model unavailable.")
        yield
        application.state.predictor = None

    application = FastAPI(title="House Price Prediction", version="1.0.0", lifespan=lifespan)
    application.state.predictor = None

    @application.get("/health", responses={503: {"description": "Verified model unavailable"}})
    async def health(request: Request):
        predictor = request.app.state.predictor
        if predictor is None:
            return JSONResponse({"status": "unavailable", "ready": False}, status_code=503)
        return {"status": "ok", "ready": True, "model_id": predictor.model_id}

    @application.post("/predict", response_model=PredictionResponse, openapi_extra={"requestBody": REQUEST_BODY},
                      responses={413: {"description": "Request exceeds 4096 bytes"},
                                 415: {"description": "Expected application/json"},
                                 422: {"description": "Invalid property features"},
                                 500: {"description": "Model prediction failed"},
                                 503: {"description": "Verified model unavailable"}})
    async def predict(request: Request):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, detail="Verified model unavailable.")
        record = await read_property(request)
        try:
            value = await run_in_threadpool(predictor.predict_one, record)
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from error
        except PredictionError as error:
            logger.error("Local model prediction failed.")
            raise HTTPException(500, detail="Model prediction failed.") from error
        return PredictionResponse(prediction=value, model_id=predictor.model_id, price_unit=price_unit,
                                  currency_verified=False)

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)

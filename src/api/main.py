
import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from src.features.block_feature_extractor import iter_log_features
from src.models.inference import InferenceEngine, InferenceError


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "artifacts"
    / "hdfs_logistic_v1.json"
)

MAX_BATCH_SIZE = 1000
MAX_LOG_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the API starts."""

    app.state.engine = InferenceEngine.from_file(MODEL_PATH)

    yield

    app.state.engine = None


app = FastAPI(
    title="HDFS Anomaly Detection API",
    description=(
        "API for estimating anomaly probabilities "
        "from HDFS block event-count features and raw HDFS logs."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    """One block represented by its event-count features."""

    model_config = ConfigDict(extra="forbid")

    features: dict[str, object]


class BatchPredictionRequest(BaseModel):
    """Multiple blocks represented by event-count features."""

    model_config = ConfigDict(extra="forbid")

    samples: list[dict[str, object]] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )


@app.exception_handler(InferenceError)
async def inference_error_handler(
    request: Request,
    error: InferenceError,
):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid inference input",
            "detail": str(error),
        },
    )


@app.get("/health")
async def health(request: Request):
    """Check whether the API and model are ready."""

    engine = getattr(request.app.state, "engine", None)

    return {
        "status": "healthy" if engine is not None else "unavailable",
        "model_loaded": engine is not None,
    }


@app.get("/model/info")
async def model_info(request: Request):
    """Return model metadata."""

    engine = request.app.state.engine

    return engine.get_model_info()


@app.post("/predict")
async def predict(
    payload: PredictionRequest,
    request: Request,
):
    """Predict the anomaly probability for one block."""

    engine = request.app.state.engine

    return engine.predict_one(payload.features)


@app.post("/predict/batch")
async def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
):
    """Predict anomaly probabilities for multiple blocks."""

    engine = request.app.state.engine

    results = engine.predict_many(payload.samples)

    return {
        "count": len(results),
        "predictions": results,
    }


@app.post("/predict/log")
async def predict_log(request: Request):
    """
    Accept a raw HDFS log as the HTTP request body.

    The upload is streamed to temporary disk storage.
    Predictions are then streamed back as NDJSON.
    """

    content_length = request.headers.get("content-length")

    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid Content-Length header.",
            )

        if declared_size > MAX_LOG_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Log upload exceeds the 2 GiB limit.",
            )

    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix="hdfs_api_upload_",
        suffix=".log",
    )

    bytes_received = 0

    try:
        with os.fdopen(file_descriptor, "wb") as destination:
            async for chunk in request.stream():
                bytes_received += len(chunk)

                if bytes_received > MAX_LOG_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Log upload exceeds the 2 GiB limit.",
                    )

                destination.write(chunk)

        if bytes_received == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded log is empty.",
            )

    except Exception:
        Path(temporary_path).unlink(missing_ok=True)
        raise

    engine = request.app.state.engine

    def generate_predictions():
        """
        Generate one NDJSON record per block.

        The temporary upload remains available until processing ends.
        """

        processed_blocks = 0

        try:
            for block_id, features in iter_log_features(
                Path(temporary_path)
            ):
                prediction = engine.predict_one(features)

                record = {
                    "type": "prediction",
                    "block_id": block_id,
                    **prediction,
                }

                yield json.dumps(
                    record,
                    separators=(",", ":"),
                ) + "\n"

                processed_blocks += 1

            summary = {
                "type": "summary",
                "status": "completed",
                "blocks_processed": processed_blocks,
                "bytes_received": bytes_received,
            }

            yield json.dumps(
                summary,
                separators=(",", ":"),
            ) + "\n"

        except Exception:
            error_record = {
                "type": "error",
                "status": "failed",
                "blocks_processed": processed_blocks,
                "message": "Log processing failed.",
            }

            yield json.dumps(
                error_record,
                separators=(",", ":"),
            ) + "\n"

        finally:
            Path(temporary_path).unlink(missing_ok=True)

    return StreamingResponse(
        generate_predictions(),
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": 'inline; filename="predictions.ndjson"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )

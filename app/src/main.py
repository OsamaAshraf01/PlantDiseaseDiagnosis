"""Vision Model sub-service: leaf segmentation + disease classification.

Run locally:
    $ cd app && uvicorn src.main:app --reload --port 8001

Env:
    SEGMENTER_PATH / CLASSIFIER_PATH — weight files (default: src/*.pth|*.pt)
    BACKEND_URL — backbone base URL for diagnosis reporting (optional)
    BACKEND_API_KEY — X-API-Key sent to backbone (optional)
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from src.config import settings
from src.models import preload_models
from src.routes import router
from src.ui import INDEX_PAGE

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eager load so failures show up in container logs at startup;
    # routes still lazy-load, so /health works even if weights are missing.
    status = preload_models()
    logger.info("[%s] model preload: %s", settings.APP_NAME, status)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="AgriTwin Vision Model",
        description=(
            "Leaf segmentation (Mask R-CNN) + disease classification "
            "(ResNet-50) + Grad-CAM. Sub-service of AgriTwin; optionally "
            "reports results to the backbone via POST /api/diagnose "
            "with field_id + report=true."
        ),
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.get("/", response_class=HTMLResponse, tags=["UI"])
    def index():
        return INDEX_PAGE

    return app


app = create_app()

"""
FastAPI Application Factory — creates and configures the API server.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler
from api.limiter import limiter

from config.settings import CORS_ORIGINS, FRONTEND_DIR

# Import route components
from api.routes.alerts import router as alerts_router
from api.routes.sensors import router as sensors_router
from api.routes.chat import router as chat_router
from api.routes.status import router as status_router
from api.routes.injection import router as injection_router
from api.routes.feedback import router as feedback_router
from api.websocket import router as ws_router

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Datacenter Anomaly Detection Agent",
        description="Real-time anomaly detection for Tier III datacenter telemetry",
        version="1.0.0",
    )

    # Rate limiting
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # CORS
    # Starlette raises AssertionError if allow_origins=["*"] and allow_credentials=True.
    # We resolve wildcard to common local development origins to prevent this.
    origins = CORS_ORIGINS
    if "*" in CORS_ORIGINS:
        origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # API routes
    app.include_router(alerts_router, prefix="/api/alerts", tags=["Alerts"])
    app.include_router(sensors_router, prefix="/api/sensors", tags=["Sensors"])
    app.include_router(chat_router, prefix="/api/chat", tags=["Chatbot"])
    app.include_router(status_router, prefix="/api/status", tags=["Status"])
    app.include_router(injection_router, prefix="/api/inject", tags=["Injection"])
    app.include_router(feedback_router, prefix="/api/feedback", tags=["Feedback"])

    # WebSocket (Authentication verified internally on handshake)
    app.include_router(ws_router)

    # Serve frontend static files
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/")
        async def serve_frontend():
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return app

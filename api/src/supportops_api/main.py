from fastapi import FastAPI

from supportops_api.routes import ask, health


def create_app() -> FastAPI:
    app = FastAPI(title="SupportOps API", version="0.1.0")
    app.include_router(health.router)
    app.include_router(ask.router)
    return app

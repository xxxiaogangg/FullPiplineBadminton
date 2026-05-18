from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from badminton_platform.ui.routes.runs import router as runs_router
from badminton_platform.ui.services.run_reader import DEFAULT_MEDIA_ROOTS


def create_app(default_runs_dir: str | Path = "runs") -> FastAPI:
    app = FastAPI(title="FullPiplineBadminton Run Inspector")
    app.state.default_runs_dir = Path(default_runs_dir)
    app.state.allowed_media_roots = (app.state.default_runs_dir, *DEFAULT_MEDIA_ROOTS)

    package_dir = Path(__file__).resolve().parent
    app.mount(
        "/static",
        StaticFiles(directory=package_dir / "static"),
        name="static",
    )
    app.include_router(runs_router)
    return app


app = create_app()

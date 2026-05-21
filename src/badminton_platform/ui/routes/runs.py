from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from badminton_platform.ui.services.run_reader import RunReader, resolve_video_path
from badminton_platform.ui.services.task_launcher import TaskLauncher


router = APIRouter()
templates = Jinja2Templates(
    directory=str(Path(__file__).resolve().parents[1] / "templates")
)


def _runs_dir(request: Request, override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    return request.app.state.default_runs_dir


@router.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse(url="/runs", status_code=303)


@router.get("/runs", response_class=HTMLResponse)
def list_runs(request: Request, runs_dir: str | None = None) -> HTMLResponse:
    reader = RunReader(_runs_dir(request, runs_dir))
    return templates.TemplateResponse(
        request,
        "run_pages/list.html",
        {"runs": reader.list_runs(), "runs_dir": reader.runs_dir},
    )


@router.get("/runs/new", response_class=HTMLResponse)
def new_run(request: Request, runs_dir: str | None = None) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "run_pages/new.html",
        {
            "runs_dir": _runs_dir(request, runs_dir),
        },
    )


@router.post("/runs")
async def create_run(request: Request) -> RedirectResponse:
    form = parse_qs((await request.body()).decode("utf-8"), keep_blank_values=True)
    video_path = _form_value(form, "video_path")
    config_path = _form_value(form, "config_path")
    annotation_path = _form_value(form, "annotation_path")
    runs_dir = _form_value(form, "runs_dir") or "runs"
    launcher = TaskLauncher(_runs_dir(request, runs_dir))
    run_id = launcher.launch_sync(
        video_path=video_path,
        config_path=config_path or None,
        annotation_path=annotation_path or None,
    )
    return RedirectResponse(url=f"/runs/{run_id}?runs_dir={launcher.runs_dir}", status_code=303)


@router.get("/runs/{run_id}", response_class=HTMLResponse)
def run_detail(request: Request, run_id: str, runs_dir: str | None = None) -> HTMLResponse:
    reader = RunReader(_runs_dir(request, runs_dir))
    detail = reader.read_run(run_id)
    return templates.TemplateResponse(
        request,
        "run_pages/detail.html",
        {
            "run": detail,
            "runs_dir": reader.runs_dir,
        },
    )


@router.get("/runs/{run_id}/overlay-data")
def run_overlay_data(
    request: Request,
    run_id: str,
    start_frame: int,
    end_frame: int,
    runs_dir: str | None = None,
) -> JSONResponse:
    reader = RunReader(_runs_dir(request, runs_dir))
    return JSONResponse(reader.read_overlay_window(run_id, start_frame, end_frame))


@router.get("/runs/{run_id}/video")
def run_video(
    request: Request,
    run_id: str,
    runs_dir: str | None = None,
    variant: str | None = None,
) -> FileResponse:
    try:
        video_path = resolve_video_path(
            _runs_dir(request, runs_dir),
            run_id,
            allowed_media_roots=getattr(request.app.state, "allowed_media_roots", None),
            variant=variant,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(video_path, media_type="video/mp4", filename=video_path.name)


@router.get("/runs/{run_id}/status")
def run_status(request: Request, run_id: str, runs_dir: str | None = None) -> JSONResponse:
    reader = RunReader(_runs_dir(request, runs_dir))
    detail = reader.read_run(run_id)
    return JSONResponse(detail.status_payload())


def _form_value(form: dict[str, list[str]], name: str) -> str:
    values = form.get(name) or [""]
    return values[0]

"""Local HTTP dashboard and refresh controls."""
from contextlib import asynccontextmanager
from pathlib import Path
import re

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from news_service import TOPICS, check_refresh_token, today


class TopicSelection(BaseModel):
    topics: list[str]


def create_web(service):
    @asynccontextmanager
    async def lifespan(app):
        try:
            service.mirror.restore(service.store)
        except Exception as exc:
            service.set_status(error=f"Dataset restore unavailable ({type(exc).__name__}); using local state")
        service.trigger()
        try:
            yield
        finally:
            service.wait()

    web = FastAPI(title="Daily News Stickers", lifespan=lifespan)

    @web.get("/", response_class=HTMLResponse)
    def home():
        service.trigger()
        return Path(__file__).with_name("dashboard.html").read_text()

    @web.get("/api/state")
    def state():
        service.trigger()
        return {**service.store.read(), "selected_topics": service.store.topics(), "available_topics": list(TOPICS),
                "today": today(), "status": service.get_status()}

    @web.post("/api/topics")
    def topics(selection: TopicSelection):
        try:
            service.save_topics(selection.topics)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, "Topics saved locally; dataset sync unavailable") from exc
        service.trigger(force=True)
        return {"saved": True, "topics": service.store.topics()}

    @web.post("/refresh", status_code=202)
    def refresh(authorization: str | None = Header(default=None)):
        if not check_refresh_token(authorization):
            raise HTTPException(401, "Invalid refresh token or refresh endpoint disabled")
        started = service.trigger(force=True)
        return {"started": started, "status": service.get_status()}

    @web.get("/images/{name}")
    def image(name: str):
        if not re.fullmatch(r"[a-f0-9]{16}\.png", name):
            raise HTTPException(404)
        with service.store.lock:
            current = service.store.current()
            path = current / "images" / name if current else None
            if not path or not path.is_file():
                raise HTTPException(404)
            return Response(path.read_bytes(), media_type="image/png", headers={"Cache-Control": "no-store"})

    return web

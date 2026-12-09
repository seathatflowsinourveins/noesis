"""Official Apache-2.0 OpenBB Open Data Platform (ODP) wrapped ONLY with a FINOS widget-type mapper.

Zero custom charts, zero custom UI, zero yfinance, zero AGPL packages.
Wraps `openbb_platform_api.main:app` and maps legacy OpenBB Workspace widget types
(`table` -> `aggrid-table`, `chart` -> `plotly`, `ssrm_table` -> `aggrid-ssrm`)
on `GET /widgets.json` so FINOS Workspace (:1420) renders official OpenBB ODP US Equity,
Options, FRED, SEC, Cboe, FINRA, BLS, Federal Reserve, and Quantitative endpoints natively.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi.middleware.cors import CORSMiddleware
from openbb_platform_api.main import app as odp_app
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

_FINOS_TYPE_MAP: dict[str, str] = {
    "table": "aggrid-table",
    "chart": "plotly",
    "ssrm_table": "aggrid-ssrm",
    "metric": "aggrid-table",
    "live_grid": "aggrid-livegrid",
}
_FINOS_ALLOWED_TYPES = {
    "aggrid-table",
    "aggrid-livegrid",
    "aggrid-ssrm",
    "aggrid-sql",
    "plotly",
    "markdown",
    "html",
    "iframe",
    "pdf",
    "newsfeed",
}


class FinosWidgetTypeMapperMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        if request.url.path != "/widgets.json" or response.status_code != 200:
            return response
        chunks = [chunk async for chunk in response.body_iterator]
        raw = b"".join(chunks)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return Response(
                content=raw,
                status_code=response.status_code,
                media_type=response.media_type,
            )
        if isinstance(payload, dict):
            mapped: dict[str, Any] = {}
            for wid, wdef in payload.items():
                if not isinstance(wdef, dict):
                    mapped[wid] = wdef
                    continue
                item = dict(wdef)
                orig_type = str(item.get("type") or "table")
                new_type = _FINOS_TYPE_MAP.get(orig_type, orig_type)
                if new_type not in _FINOS_ALLOWED_TYPES:
                    continue
                item["type"] = new_type
                item.pop("mcp_tool", None)
                if isinstance(item.get("params"), list):
                    norm_params: list[Any] = []
                    for p in item["params"]:
                        if isinstance(p, dict):
                            p2 = dict(p)
                            p2.pop("optional", None)
                            p2.setdefault("type", "text")
                            norm_params.append(p2)
                        else:
                            norm_params.append(p)
                    item["params"] = norm_params
                mapped[wid] = item
            return JSONResponse(content=mapped)
        return Response(
            content=raw,
            status_code=response.status_code,
            media_type=response.media_type,
        )


odp_app.add_middleware(FinosWidgetTypeMapperMiddleware)
odp_app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:1420",
        "http://localhost:1420",
        "http://127.0.0.1:11420",
        "http://localhost:11420",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@odp_app.get("/prompts.json")
def odp_prompts() -> dict[str, Any]:
    return {}


app = odp_app

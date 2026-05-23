from __future__ import annotations

import os

from fastapi import FastAPI, Query
from fastapi import Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from backend.service import build_dashboard_payload


app = FastAPI(title="ORAM API", version="1.0.0")
bearer_scheme = HTTPBearer()

DEFAULT_ADMIN_USERNAME = os.getenv("ORAM_ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD = os.getenv("ORAM_ADMIN_PASSWORD", "qwer1234!")
DEFAULT_ACCESS_TOKEN = os.getenv("ORAM_ACCESS_TOKEN", "oram-local-admin-token")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    accessToken: str
    tokenType: str
    user: dict[str, str]


def verify_access_token(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> str:
    if credentials.credentials != DEFAULT_ACCESS_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 액세스 토큰입니다.",
        )
    return credentials.credentials


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/auth/login", response_model=LoginResponse)
def login(payload: LoginRequest) -> LoginResponse:
    if payload.username != DEFAULT_ADMIN_USERNAME or payload.password != DEFAULT_ADMIN_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="아이디 또는 비밀번호가 올바르지 않습니다.",
        )

    return LoginResponse(
        accessToken=DEFAULT_ACCESS_TOKEN,
        tokenType="bearer",
        user={"username": DEFAULT_ADMIN_USERNAME, "role": "admin"},
    )


@app.get("/api/dashboard")
def dashboard(
    soar_enabled: bool = False,
    mitigated_users: list[str] = Query(default=[]),
    _token: str = Depends(verify_access_token),
) -> dict:
    return build_dashboard_payload(soar_enabled=soar_enabled, mitigated_users=mitigated_users)

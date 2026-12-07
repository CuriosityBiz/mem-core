"""Authentication shared by MCP and A2A transports."""

from __future__ import annotations

import os

from fastmcp.server.auth import AuthProvider, RemoteAuthProvider
from fastmcp.server.auth.providers.jwt import JWTVerifier, StaticTokenVerifier
from pydantic import AnyHttpUrl

from tantu_cli.connectors.config import ConnectorSettings


def build_auth(settings: ConnectorSettings) -> AuthProvider | None:
    """Build token validation and OAuth resource discovery from instance config."""
    if settings.auth_mode == "none":
        return None
    if settings.auth_mode == "bearer":
        token = os.environ.get(settings.token_env, "")
        if len(token) < 32:
            raise ValueError(
                f"Set {settings.token_env} to a random token of at least 32 characters"
            )
        scopes = ["memory:read"]
        if settings.allow_write:
            scopes.append("memory:write")
        return StaticTokenVerifier(
            tokens={token: {"client_id": "tantu-client", "scopes": scopes}},
            required_scopes=["memory:read"],
        )
    verifier = JWTVerifier(
        jwks_uri=settings.oauth_jwks_uri,
        issuer=settings.oauth_issuer,
        audience=settings.oauth_audience,
        required_scopes=["memory:read"],
    )
    return RemoteAuthProvider(
        token_verifier=verifier,
        authorization_servers=[AnyHttpUrl(settings.oauth_issuer)],
        base_url=settings.public_url,
        scopes_supported=["memory:read", "memory:write"],
        resource_name="Tantu memory",
    )

"""Validated instance configuration for memory connectors."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlparse

from dynaconf import Dynaconf  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConnectorSettings(BaseModel):
    """Bind transport, authorization and memory scope at server startup.

    A connector is one trust boundary: every authenticated caller receives
    access to this configured project. Use separate instances/DBs for tenants.
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    db: str = "tantu.db"
    provider: Literal["config", "fake"] = "config"
    project: str = Field(default="default", min_length=1)
    allow_write: bool = False
    transport: Literal["stdio", "http"] = "stdio"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    public_url: str = ""
    auth_mode: Literal["none", "bearer", "oauth"] = "none"
    token_env: str = "TANTU_CONNECTOR_TOKEN"
    oauth_issuer: str = ""
    oauth_jwks_uri: str = ""
    oauth_audience: str = ""
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "[::1]"]
    )

    @model_validator(mode="after")
    def validate_boundary(self) -> Self:
        """Fail before serving when a remote boundary lacks authentication."""
        if not self.project.strip() or not self.db.strip():
            raise ValueError("project and db must not be blank")
        if self.transport == "http" and self.auth_mode == "none":
            if self.host not in {"localhost", "127.0.0.1", "::1"} or self.public_url:
                raise ValueError("Remote HTTP requires bearer or OAuth authentication")
        if self.auth_mode == "oauth":
            for name in ("public_url", "oauth_issuer", "oauth_jwks_uri"):
                value = getattr(self, name)
                parsed = urlparse(value)
                if (
                    parsed.scheme != "https"
                    or not parsed.hostname
                    or parsed.username is not None
                    or parsed.password is not None
                    or parsed.query
                    or parsed.fragment
                ):
                    raise ValueError(f"{name} must be a credential-free HTTPS URL")
            if not self.oauth_audience:
                raise ValueError("oauth_audience is required for OAuth")
        if self.public_url:
            parsed = urlparse(self.public_url)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("public_url must be a credential-free HTTPS URL")
            if parsed.hostname not in self.allowed_hosts:
                raise ValueError("Add the public_url hostname to allowed_hosts")
        return self


def load_connector_settings(path: str | Path) -> ConnectorSettings:
    """Read YAML with TANTU_CONNECTOR_ environment overrides.

    Relative database paths are resolved against the configuration file, so
    clients started from different working directories share the same store.
    """
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Connector config not found: {config_path}")
    raw = {
        key.lower(): value
        for key, value in Dynaconf(
            settings_files=[str(config_path)], envvar_prefix="TANTU_CONNECTOR"
        )
        .as_dict()
        .items()
        if not key.endswith("_FOR_DYNACONF") and key != "RENAMED_VARS"
    }
    # A token referenced by token_env is a secret, not a settings field.
    # Dynaconf otherwise imports it when its name shares our settings prefix.
    token_name = raw.get("token_env", "TANTU_CONNECTOR_TOKEN")
    prefix = "TANTU_CONNECTOR_"
    if isinstance(token_name, str) and token_name.startswith(prefix):
        raw.pop(token_name[len(prefix) :].lower(), None)
    settings = ConnectorSettings(**raw)
    database = Path(settings.db).expanduser()
    if not database.is_absolute():
        database = config_path.parent / database
    return settings.model_copy(update={"db": str(database.resolve())})

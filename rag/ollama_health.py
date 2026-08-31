"""Utilities for checking Ollama server health and installed models."""

from __future__ import annotations

import json
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


# ============================================================
# NORMALIZE OLLAMA URL
# ============================================================

def normalize_base_url(
    base_url: str,
) -> str:
    """
    Normalize the Ollama server URL.

    Examples:

    127.0.0.1:11434
    ->
    http://127.0.0.1:11434

    http://127.0.0.1:11434/
    ->
    http://127.0.0.1:11434
    """

    base_url = (
        base_url
        or ""
    ).strip().rstrip("/")

    if not base_url:
        return "http://127.0.0.1:11434"

    parsed = urlparse(
        base_url
    )

    if not parsed.scheme:

        return (
            f"http://{base_url}"
        )

    return base_url


# ============================================================
# GET INSTALLED OLLAMA MODELS
# ============================================================

def list_local_models(
    base_url: str,
    timeout: float = 3.0,
) -> list[str]:
    """
    Return a sorted list of locally installed Ollama models.

    Example:

    [
        "nomic-embed-text:latest",
        "qwen2.5:1.5b",
        "qwen2.5:7b",
    ]
    """

    base = normalize_base_url(
        base_url
    )

    url = (
        f"{base}/api/tags"
    )

    request = Request(
        url,
        headers={
            "Accept": "application/json",
        },
    )

    try:

        with urlopen(
            request,
            timeout=timeout,
        ) as response:

            payload = json.loads(
                response
                .read()
                .decode("utf-8")
            )

    except URLError as exc:

        raise RuntimeError(
            f"Cannot reach Ollama at {base}. "
            "Make sure Ollama is running."
        ) from exc

    except Exception as exc:

        raise RuntimeError(
            f"Failed to query Ollama at {base}: "
            f"{exc}"
        ) from exc


    models = payload.get(
        "models",
        [],
    )

    names = []

    for model in models:

        name = model.get(
            "name"
        )

        if (
            isinstance(
                name,
                str,
            )
            and name.strip()
        ):

            names.append(
                name.strip()
            )


    return sorted(
        set(names)
    )


# ============================================================
# CHECK WHETHER MODEL EXISTS
# ============================================================

def model_is_available(
    requested_model: str,
    installed_models: list[str],
) -> bool:
    """
    Check whether a requested Ollama model exists.

    Supports:

    qwen2.5:1.5b
    qwen2.5
    nomic-embed-text
    """

    if not requested_model:
        return False

    requested_model = (
        requested_model.strip()
    )

    # --------------------------------------------------------
    # EXACT MATCH
    # --------------------------------------------------------

    if requested_model in installed_models:
        return True


    # --------------------------------------------------------
    # MODEL WITHOUT TAG
    # --------------------------------------------------------
    #
    # Example:
    #
    # requested:
    # nomic-embed-text
    #
    # installed:
    # nomic-embed-text:latest
    #

    if ":" not in requested_model:

        prefix = (
            f"{requested_model}:"
        )

        for installed in installed_models:

            if installed.startswith(
                prefix
            ):

                return True


    return False


# ============================================================
# REQUIRE MODELS
# ============================================================

def require_models(
    base_url: str,
    required_models: list[str],
) -> None:
    """
    Verify that all required Ollama models are installed.

    Raises RuntimeError with commands the user can run
    when one or more models are missing.
    """

    installed_models = list_local_models(
        base_url
    )

    missing = []

    for model in required_models:

        if not model:
            continue

        if not model_is_available(
            model,
            installed_models,
        ):

            missing.append(
                model
            )


    if not missing:
        return


    pull_commands = "\n".join(
        f"ollama pull {model}"
        for model in missing
    )


    raise RuntimeError(
        "Missing Ollama model(s): "
        + ", ".join(missing)
        + "\n\nInstall them with:\n"
        + pull_commands
    )


# ============================================================
# CHECK OLLAMA CONNECTION
# ============================================================

def ollama_is_running(
    base_url: str,
) -> bool:
    """
    Return True if Ollama can be reached.
    """

    try:

        list_local_models(
            base_url
        )

        return True

    except Exception:

        return False
"""WebSocket origin check in GEML.asgi (#86).

Uses asgiref's ApplicationCommunicator: channels.testing imports daphne, which is not a
dependency of this project.
"""
import json

import pytest
from asgiref.testing import ApplicationCommunicator
from channels.layers import get_channel_layer
from django.conf import settings

from GEML.asgi import application

PATH = "/ws/progreso/"


async def connect(origin=None):
    """Open a WebSocket handshake; return the communicator and whether it was accepted."""
    headers = [(b"origin", origin.encode())] if origin else []
    scope = {
        "type": "websocket",
        "path": PATH,
        "raw_path": PATH.encode(),
        "query_string": b"",
        "headers": headers,
        "subprotocols": [],
    }
    communicator = ApplicationCommunicator(application, scope)
    await communicator.send_input({"type": "websocket.connect"})
    response = await communicator.receive_output(timeout=1)
    return communicator, response["type"] == "websocket.accept"


@pytest.mark.asyncio
async def test_frontend_origin_connects_and_receives_progress():
    # The first allowed origin, so the test also holds with a local .env.
    communicator, accepted = await connect(settings.CORS_ALLOWED_ORIGINS[0])
    assert accepted

    await get_channel_layer().group_send(
        "progreso_group", {"type": "send_progress", "step": "eda", "status": "running"}
    )
    message = await communicator.receive_output(timeout=1)

    assert message["type"] == "websocket.send"
    assert json.loads(message["text"]) == {"step": "eda", "status": "running"}
    await communicator.send_input({"type": "websocket.disconnect", "code": 1000})
    await communicator.wait(timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin",
    [
        "http://evil.example",
        "http://localhost:8080",  # same host as the frontend, another port
        None,  # no Origin header
    ],
)
async def test_other_origins_are_rejected(origin):
    communicator, accepted = await connect(origin)

    assert not accepted
    await communicator.wait(timeout=1)

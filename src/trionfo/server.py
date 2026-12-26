"""Web server that lets people play at a table from their browsers, over WebSockets."""

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from trionfo.table import Table, apply_message, player_view

# Close code for a connection that breaks the rules of the server (RFC 6455).
POLICY_VIOLATION = 1008
PAGE = Path(__file__).parent / "static" / "index.html"


async def _send(socket: WebSocket, message: dict[str, Any]) -> None:
    """Send a message, ignoring a connection that has just closed.

    Args:
        socket: Connection of one person; when it closes, Room.serve removes it from the room.
        message: Message to send as JSON.
    """
    with suppress(WebSocketDisconnect, RuntimeError):
        await socket.send_json(message)


async def _close(socket: WebSocket) -> None:
    """Close a connection, even if it is already dead, as after a phone loses its network.

    Args:
        socket: Connection to close.
    """
    with suppress(WebSocketDisconnect, RuntimeError):
        await socket.close()


class Room:
    """A table with the open connection of each person sitting at it.

    Attributes:
        table: Table with the hand in progress.
        delay: Seconds to wait before each action of an agent, so that people can follow.
        sockets: Open connection of each connected person, by absolute seat.
        lock: Held while the hand changes, so that two connections never change it together.
    """

    def __init__(self, table: Table, delay: float = 1.0) -> None:
        """Open a room where nobody is connected yet.

        Args:
            table: Table with the hand to play.
            delay: Seconds to wait before each action of an agent.
        """
        self.table = table
        self.delay = delay
        self.sockets: dict[int, WebSocket] = {}
        self.lock = asyncio.Lock()

    async def send_views(self) -> None:
        """Send to each connected person the view of its own seat, and only that one."""
        for seat, socket in list(self.sockets.items()):
            await _send(socket, {"view": player_view(self.table, seat)})

    async def run_agents(self) -> None:
        """Let the agents act until a person must, waiting while someone is not connected."""
        people = {seat for seat, agent in enumerate(self.table.agents) if agent is None}
        while self.table.turn() not in people | {None} and people <= self.sockets.keys():
            await asyncio.sleep(self.delay)
            self.table.step_agent()
            await self.send_views()

    async def serve(self, seat: int, socket: WebSocket) -> None:
        """Handle the connection of one person until it closes.

        A new connection to the same seat takes the place of the old one, so a page can be
        reloaded in the middle of a hand.

        Args:
            seat: Absolute seat of the person.
            socket: Its connection, already accepted.
        """
        old = self.sockets.get(seat)
        self.sockets[seat] = socket
        try:
            if old is not None:
                await _close(old)
            async with self.lock:
                await self.send_views()
                await self.run_agents()
            while self.sockets.get(seat) is socket:
                text = await socket.receive_text()
                async with self.lock:
                    try:
                        apply_message(self.table, seat, text)
                    except ValueError as error:
                        await _send(socket, {"error": str(error)})
                        continue
                    await self.send_views()
                    await self.run_agents()
        except WebSocketDisconnect:
            pass
        finally:
            if self.sockets.get(seat) is socket:
                del self.sockets[seat]


def create_app(room: Room) -> FastAPI:
    """Build the web application serving one room.

    Args:
        room: Room to serve.

    Returns:
        The application: the page at /, and /ws/{seat} for the connection of each person.
    """
    app = FastAPI()

    @app.get("/")
    async def page() -> FileResponse:
        return FileResponse(PAGE)

    @app.websocket("/ws/{seat}")
    async def connect(socket: WebSocket, seat: int) -> None:
        if not 0 <= seat < len(room.table.agents) or room.table.agents[seat] is not None:
            await socket.close(POLICY_VIOLATION)
            return
        await socket.accept()
        await room.serve(seat, socket)

    return app

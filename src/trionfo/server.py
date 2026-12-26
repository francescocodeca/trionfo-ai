"""Web server that lets people play at a table from their browsers, over WebSockets."""

import asyncio
import secrets
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from trionfo.cards import NUM_PLAYERS
from trionfo.table import Table, apply_message, player_view

# Close code for a connection that breaks the rules of the server (RFC 6455).
POLICY_VIOLATION = 1008
PAGE = Path(__file__).parent / "static" / "index.html"
# Letters and digits of the room codes, without those easily confused: I, L, O, 0 and 1.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 5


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
        tokens: Secret of the browser that took each seat, by absolute seat.
        last_used: Time of the last connection or disconnection, from time.monotonic.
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
        self.tokens: dict[int, str] = {}
        self.last_used = time.monotonic()
        self.lock = asyncio.Lock()

    def people(self) -> set[int]:
        """Return the absolute seats reserved to people."""
        return {seat for seat, agent in enumerate(self.table.agents) if agent is None}

    def claim(self, seat: int, token: str) -> bool:
        """Take a seat, or take it back after a page is reloaded.

        The first token to ask for a seat owns it for as long as the room exists.

        Args:
            seat: Absolute seat asked for.
            token: Secret chosen by the browser, never sent to the other players.

        Returns:
            True if the seat is reserved to people and now belongs to this token.
        """
        if seat not in self.people() or not token:
            return False
        return self.tokens.setdefault(seat, token) == token

    async def send_views(self) -> None:
        """Send to each connected person the view of its own seat, and only that one.

        With the view goes the list of the people not connected, as seats relative to the
        receiver, since the agents wait for them.
        """
        for seat, socket in list(self.sockets.items()):
            absent = sorted(self.people() - self.sockets.keys())
            missing = [(other - seat) % NUM_PLAYERS for other in absent]
            await _send(socket, {"view": player_view(self.table, seat), "missing": missing})

    async def run_agents(self) -> None:
        """Let the agents act until a person must, waiting while someone is not connected."""
        people = self.people()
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
        self.last_used = time.monotonic()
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
            left = self.sockets.get(seat) is socket
            if left:
                del self.sockets[seat]
            self.last_used = time.monotonic()
        if left:
            await self.send_views()


class Lobby:
    """The open rooms, each with the code people use to find it.

    Attributes:
        make_table: Function that deals a hand, given the absolute seats of the people.
        delay: Seconds each room waits before an action of an agent.
        max_rooms: Most rooms open together, so that nobody can fill the memory of the server.
        max_idle: Seconds after which a room with nobody connected may be removed.
        rooms: Open rooms, by code.
    """

    def __init__(
        self,
        make_table: Callable[[set[int]], Table],
        delay: float = 1.0,
        max_rooms: int = 200,
        max_idle: float = 3600.0,
    ) -> None:
        """Start without rooms.

        Args:
            make_table: Function that deals a hand, given the absolute seats of the people.
            delay: Seconds each room waits before an action of an agent.
            max_rooms: Most rooms open together.
            max_idle: Seconds after which a room with nobody connected may be removed.
        """
        self.make_table = make_table
        self.delay = delay
        self.max_rooms = max_rooms
        self.max_idle = max_idle
        self.rooms: dict[str, Room] = {}

    def open_room(self, people: set[int]) -> str:
        """Open a room, after removing the abandoned ones.

        Args:
            people: Absolute seats reserved to people; agents play the others.

        Returns:
            The code of the room, drawn from a generator that cannot be predicted.

        Raises:
            RuntimeError: If too many rooms are open.
        """
        oldest = time.monotonic() - self.max_idle
        self.rooms = {c: r for c, r in self.rooms.items() if r.sockets or r.last_used > oldest}
        if len(self.rooms) >= self.max_rooms:
            raise RuntimeError("Too many open tables")
        while (code := "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))) in (
            self.rooms
        ):
            pass
        self.rooms[code] = Room(self.make_table(people), self.delay)
        return code


class NewRoom(BaseModel):
    """Request to open a room.

    Attributes:
        people: Absolute seats reserved to people, at least one.
    """

    people: set[Literal[0, 1, 2, 3]] = Field(min_length=1)


def create_app(lobby: Lobby) -> FastAPI:
    """Build the web application.

    Args:
        lobby: The rooms to serve, usually none at the start.

    Returns:
        The application: the page at /, POST /rooms to open a room, GET /rooms/{code} for its
        seats, and /ws/{code}/{seat}?token=... for the connection of each person.
    """
    app = FastAPI()

    @app.get("/")
    async def page() -> FileResponse:
        return FileResponse(PAGE)

    @app.post("/rooms")
    async def open_room(request: NewRoom) -> dict[str, str]:
        try:
            return {"code": lobby.open_room(set(request.people))}
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/rooms/{code}")
    async def seats(code: str) -> dict[str, list[int]]:
        room = lobby.rooms.get(code)
        if room is None:
            raise HTTPException(404, "No table with this code")
        return {"free": sorted(room.people() - room.tokens.keys())}

    @app.websocket("/ws/{code}/{seat}")
    async def connect(socket: WebSocket, code: str, seat: int, token: str = "") -> None:
        room = lobby.rooms.get(code)
        if room is None or not room.claim(seat, token):
            await socket.close(POLICY_VIOLATION)
            return
        await socket.accept()
        await room.serve(seat, socket)

    return app

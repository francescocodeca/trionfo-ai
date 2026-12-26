"""Web server that lets people play at a table from their browsers, over WebSockets."""

import asyncio
import json
import secrets
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from trionfo.agents import Agent
from trionfo.cards import NUM_PLAYERS
from trionfo.table import Table, apply_message, player_view

# Seat of the person who opens a table: the only one who decides who sits where.
HOST = 0
# Codes sent to a page when its connection is closed, in the range left to applications.
SEAT_LOST = 4001
NO_ROOM = 4004
STATIC = Path(__file__).parent / "static"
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


async def _close(socket: WebSocket, code: int = 1000) -> None:
    """Close a connection, even if it is already dead, as after a phone loses its network.

    Args:
        socket: Connection to close.
        code: Reason of the closure, read by the page.
    """
    with suppress(WebSocketDisconnect, RuntimeError):
        await socket.close(code)


class PageFiles(StaticFiles):
    """Files of the page, which browsers must check for changes before using a stored copy.

    Without this, after an update a browser could run the old script with the new page.
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        """Return a file, adding the header that asks for the check.

        Args:
            *args: Passed to StaticFiles.
            **kwargs: Passed to StaticFiles.

        Returns:
            The file, or a short "not modified" answer if the stored copy is still good.
        """
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


class Room:
    """A table with the open connection of each person sitting at it.

    Attributes:
        table: Table with the hand in progress.
        agent: Agent that takes every seat without a person.
        started: Whether the host has started the match; before, nobody sees any card.
        delay: Seconds to wait before an action of an agent, so that people can follow; double
            after a trick is over.
        sockets: Open connection of each connected person, by absolute seat.
        tokens: Secret of the browser that took each seat, by absolute seat.
        last_used: Time of the last connection or disconnection, from time.monotonic.
        lock: Held while the hand changes, so that two connections never change it together.
    """

    def __init__(self, table: Table, agent: Agent, delay: float = 1.5) -> None:
        """Open a room where nobody is connected yet.

        Args:
            table: Table with the hand to play.
            agent: Agent that takes every seat without a person.
            delay: Seconds to wait before each action of an agent.
        """
        self.table = table
        self.agent = agent
        self.started = False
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

        The first token to ask for a seat owns it until the host gives the seat to an agent.

        Args:
            seat: Absolute seat asked for.
            token: Secret chosen by the browser, never sent to the other players.

        Returns:
            True if the seat is reserved to people and now belongs to this token.
        """
        if seat not in self.people() or not token:
            return False
        return self.tokens.setdefault(seat, token) == token

    def occupant(self, seat: int) -> str:
        """Return who is at a seat, in the words the page understands.

        Args:
            seat: Absolute seat.

        Returns:
            "ai"; "here" for a connected person; "away" for a person who took the seat but is not
            connected; "free" if the seat waits for a person.
        """
        if seat not in self.people():
            return "ai"
        if seat in self.sockets:
            return "here"
        return "away" if seat in self.tokens else "free"

    async def send_views(self) -> None:
        """Send to each connected person who is at the table and the view of its own seat only.

        Seats are relative to the receiver, as in player_view. There is no view before the start.
        """
        for seat, socket in list(self.sockets.items()):
            message = {
                "seats": [self.occupant((seat + r) % NUM_PLAYERS) for r in range(NUM_PLAYERS)],
                "view": player_view(self.table, seat) if self.started else None,
            }
            await _send(socket, message)

    async def set_person(self, seat: int, person: bool) -> None:
        """Open a seat to a person or give it to the agent, also in the middle of a hand.

        The cards stay with the seat, so whoever arrives goes on with them. A person who loses the
        seat is disconnected.

        Args:
            seat: Absolute seat to change, not the one of the host.
            person: True for a person, False for the agent.
        """
        if person:
            self.table.agents[seat] = None
            return
        self.table.agents[seat] = self.agent
        self.tokens.pop(seat, None)
        socket = self.sockets.pop(seat, None)
        if socket is not None:
            await _close(socket, SEAT_LOST)

    async def act(self, seat: int, text: str) -> None:
        """Take the action in a message: one of the host about the room, or one of the game.

        The host sends {"type": "seat", "seat": 2, "person": true} to change a seat, and
        {"type": "start"} to start the match. The others are described in apply_message.

        Args:
            seat: Absolute seat of the player who sent the message.
            text: The message as received; nothing in it is trusted.

        Raises:
            ValueError: If the message is not valid or not allowed now.
        """
        match json.loads(text):
            case {"type": "seat", "seat": int(other), "person": bool(person)} if seat == HOST:
                if other == HOST or not 0 <= other < NUM_PLAYERS:
                    raise ValueError(f"Seat {other} cannot be changed")
                await self.set_person(other, person)
            case {"type": "start"} if seat == HOST:
                if self.people() != self.sockets.keys():
                    raise ValueError("Someone is not connected")
                self.started = True
            case _ if self.started:
                apply_message(self.table, seat, text)
            case _:
                raise ValueError("The match has not started")

    async def run_agents(self) -> None:
        """Let the agents act until a person must, waiting while someone is not connected."""
        if not self.started:
            return
        people = self.people()
        while self.table.turn() not in people | {None} and people <= self.sockets.keys():
            # Twice as long after a trick, or its last card would be covered too soon.
            trick_over = self.table.state.past_tricks and not self.table.state.trick
            await asyncio.sleep(2 * self.delay if trick_over else self.delay)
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
                    if self.sockets.get(seat) is not socket:
                        break  # The seat was lost while waiting for the lock.
                    try:
                        await self.act(seat, text)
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
        make_table: Function that deals a hand, with a person at the seat of the host and the
            agent at the others.
        agent: Agent that takes every seat without a person.
        delay: Seconds each room waits before an action of an agent.
        max_rooms: Most rooms open together, so that nobody can fill the memory of the server.
        max_idle: Seconds after which a room with nobody connected may be removed.
        rooms: Open rooms, by code.
    """

    def __init__(
        self,
        make_table: Callable[[], Table],
        agent: Agent,
        delay: float = 1.5,
        max_rooms: int = 1000,
        max_idle: float = 3600.0,
    ) -> None:
        """Start without rooms.

        Args:
            make_table: Function that deals a hand, with a person only at the seat of the host.
            agent: Agent that takes every seat without a person.
            delay: Seconds each room waits before an action of an agent.
            max_rooms: Most rooms open together.
            max_idle: Seconds after which a room with nobody connected may be removed.
        """
        self.make_table = make_table
        self.agent = agent
        self.delay = delay
        self.max_rooms = max_rooms
        self.max_idle = max_idle
        self.rooms: dict[str, Room] = {}

    def open_room(self) -> str:
        """Open a room, after removing the abandoned ones.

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
        self.rooms[code] = Room(self.make_table(), self.agent, self.delay)
        return code


def create_app(lobby: Lobby) -> FastAPI:
    """Build the web application.

    Args:
        lobby: The rooms to serve, usually none at the start.

    Returns:
        The application: the page at /, its files in /static, POST /rooms to open a room,
        GET /rooms/{code} for its free seats, and /ws/{code}/{seat}?token=... for the connection
        of each person.
    """
    app = FastAPI()
    app.mount("/static", PageFiles(directory=STATIC))

    @app.get("/")
    async def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.post("/rooms")
    async def open_room() -> dict[str, str]:
        try:
            return {"code": lobby.open_room()}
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
        # Accepted even when refused, or the page could not read the reason.
        await socket.accept()
        room = lobby.rooms.get(code)
        if room is None or not room.claim(seat, token):
            await _close(socket, NO_ROOM if room is None else SEAT_LOST)
            return
        await room.serve(seat, socket)

    return app

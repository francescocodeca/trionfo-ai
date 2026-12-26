"""Tests for the web server, with simulated connections."""

import asyncio
import json
import re
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from trionfo.agents import FixedTrumpAgent, HeuristicAgent
from trionfo.cards import NUM_PLAYERS, RANK_NAMES, SUIT_NAMES, deal
from trionfo.server import CODE_LENGTH, Lobby, create_app
from trionfo.table import Table


def make_lobby(chooser=0, **options):
    """Return a lobby whose rooms all have the same deal."""
    agent = FixedTrumpAgent(HeuristicAgent())

    def make_table(people):
        agents = [None if s in people else agent for s in range(NUM_PLAYERS)]
        return Table(deal(np.random.default_rng(0)), chooser, agents)

    return Lobby(make_table, delay=0, **options)


@pytest.fixture
def make_client():
    """Return a function that starts a server; all its connections share one event loop."""
    clients = []

    def make(lobby):
        client = TestClient(create_app(lobby))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def make_room(make_client):
    """Return a function that opens a room and gives a way to connect to its seats."""

    def make(people, chooser=0):
        lobby = make_lobby(chooser)
        client = make_client(lobby)
        code = client.post("/rooms", json={"people": sorted(people)}).json()["code"]

        def connect(seat, token=None):
            token = f"secret{seat}" if token is None else token
            return client.websocket_connect(f"/ws/{code}/{seat}?token={token}")

        return connect, lobby.rooms[code]

    return make


def act(socket, view):
    """Send the first legal action of a view."""
    if view["trump_choices"]:
        trump, cricca = view["trump_choices"][0]
        socket.send_json({"move": view["move"], "type": "trump", "trump": trump, "cricca": cricca})
    else:
        socket.send_json({"move": view["move"], "type": "card", "card": view["legal_cards"][0]})


@pytest.mark.parametrize("chooser", range(NUM_PLAYERS))
def test_one_person_plays_a_whole_hand_with_three_agents(make_room, chooser):
    connect, _ = make_room({0}, chooser)
    with connect(0) as socket:
        view = socket.receive_json()["view"]
        while view["turn"] is not None:
            if view["turn"] == 0:
                act(socket, view)
            view = socket.receive_json()["view"]
    assert view["hand"] == []
    assert sum(view["points"]) in (11, 14)


def test_two_people_get_only_their_own_view(make_room):
    connect, room = make_room({0, 2})
    with connect(0) as first:
        first.receive_json()
        with connect(2) as second:
            views = [first.receive_json()["view"], second.receive_json()["view"]]
            assert [tuple(v["hand"]) for v in views] == [room.table.state.hands[s] for s in (0, 2)]
            act(first, views[0])
            # The partner is told at once, without asking.
            assert second.receive_json()["view"]["trump"] is not None


def test_agents_wait_until_every_person_is_connected(make_room):
    connect, room = make_room({0, 2}, chooser=1)
    with connect(0) as first:
        assert first.receive_json()["view"]["trump"] is None
        first.send_json({"move": 0, "type": "cancel"})
        assert "error" in first.receive_json()
        assert room.table.state.trump is None
        with connect(2):
            assert first.receive_json()["view"]["trump"] is None
            assert first.receive_json()["view"]["trump"] is not None


def test_a_refused_action_is_answered_only_to_its_sender(make_room):
    connect, _ = make_room({0, 2})
    with connect(0) as first:
        first.receive_json()
        with connect(2) as second:
            view = first.receive_json()["view"]
            second.receive_json()
            second.send_text("not json")
            assert "error" in second.receive_json()
            act(first, view)
            assert "view" in first.receive_json()
            assert "view" in second.receive_json()


def test_a_reloaded_page_takes_its_seat_back(make_room):
    connect, room = make_room({0})
    with connect(0) as old:
        view = old.receive_json()["view"]
        with connect(0) as new:
            assert new.receive_json()["view"] == view
            with pytest.raises(WebSocketDisconnect):
                old.receive_json()
            act(new, view)
            assert new.receive_json()["view"]["trump"] is not None
            assert list(room.sockets) == [0]


class FakeSocket:
    """Connection that records what it gets, or fails on every use if given an error."""

    def __init__(self, error=None):
        self.error = error
        self.sent = []

    async def send_json(self, message):
        if self.error is not None:
            raise self.error
        self.sent.append(message)

    async def close(self):
        if self.error is not None:
            raise self.error

    async def receive_text(self):
        raise WebSocketDisconnect(1000)


@pytest.mark.parametrize("error", [WebSocketDisconnect(1006), RuntimeError("closed")])
def test_a_person_can_come_back_after_the_old_connection_died(make_room, error):
    _, room = make_room({0, 2})
    room.sockets = {0: FakeSocket(error), 2: FakeSocket(error)}
    new = FakeSocket()
    asyncio.run(room.serve(0, new))
    assert new.sent[0]["view"]["turn"] == 0


@pytest.mark.parametrize("seat", ["1", "4", "-1", "x"])
def test_seats_of_agents_and_unknown_seats_are_closed(make_room, seat):
    connect, _ = make_room({0})
    with pytest.raises(WebSocketDisconnect):
        with connect(seat):
            pass


def test_page_is_served_and_names_the_cards_as_the_engine_does(make_client):
    response = make_client(make_lobby()).get("/")
    assert response.status_code == 200
    names = {k: json.loads(v) for k, v in re.findall(r"const (\w+) = (\[.*\]);", response.text)}
    assert names["SUITS"] == list(SUIT_NAMES)
    assert names["RANKS"] == list(RANK_NAMES)


def test_a_seat_belongs_to_the_first_browser_that_takes_it(make_room):
    connect, room = make_room({0, 2})
    with connect(0, "mine") as socket:
        view = socket.receive_json()["view"]
        for token in ("other", ""):
            with pytest.raises(WebSocketDisconnect):
                with connect(0, token):
                    pass
        # The owner was not disturbed.
        act(socket, view)
        assert socket.receive_json()["view"]["trump"] is not None
    # The seat stays taken while its owner is away.
    with pytest.raises(WebSocketDisconnect):
        with connect(0, "other"):
            pass
    with connect(0, "mine") as socket:
        assert "view" in socket.receive_json()
    assert room.tokens == {0: "mine"}


def test_rooms_have_different_codes_and_separate_hands(make_client):
    lobby = make_lobby()
    client = make_client(lobby)
    codes = [client.post("/rooms", json={"people": [0, 2]}).json()["code"] for _ in range(2)]
    assert codes[0] != codes[1]
    assert all(len(code) == CODE_LENGTH for code in codes)
    with client.websocket_connect(f"/ws/{codes[0]}/0?token=a") as socket:
        act(socket, socket.receive_json()["view"])
        assert socket.receive_json()["view"]["trump"] is not None
    assert lobby.rooms[codes[1]].table.state.trump is None
    assert client.get(f"/rooms/{codes[0]}").json() == {"free": [2]}
    assert client.get(f"/rooms/{codes[1]}").json() == {"free": [0, 2]}


def test_unknown_codes_are_refused(make_client):
    client = make_client(make_lobby())
    assert client.get("/rooms/AAAAA").status_code == 404
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/AAAAA/0?token=a"):
            pass


@pytest.mark.parametrize("people", [[], [4], [-1], ["x"], None])
def test_rooms_with_bad_seats_are_refused(make_client, people):
    lobby = make_lobby()
    assert make_client(lobby).post("/rooms", json={"people": people}).status_code == 422
    assert lobby.rooms == {}


def test_only_abandoned_rooms_make_place_for_new_ones(make_client):
    lobby = make_lobby(max_rooms=2, max_idle=60)
    client = make_client(lobby)
    empty, played = (client.post("/rooms", json={"people": [0]}).json()["code"] for _ in range(2))
    assert client.post("/rooms", json={"people": [0]}).status_code == 503
    lobby.rooms[empty].last_used -= 61
    with client.websocket_connect(f"/ws/{played}/0?token=a") as socket:
        socket.receive_json()
        lobby.rooms[played].last_used -= 61
        assert client.post("/rooms", json={"people": [0]}).status_code == 200
    assert empty not in lobby.rooms
    assert played in lobby.rooms


def test_people_are_told_who_is_not_connected(make_room):
    connect, _ = make_room({0, 3}, chooser=1)
    with connect(0) as first:
        assert first.receive_json()["missing"] == [3]
        with connect(3) as second:
            assert first.receive_json()["missing"] == second.receive_json()["missing"] == []
            message = first.receive_json()
            while message["view"]["turn"] != 3:
                message = first.receive_json()
        assert first.receive_json()["missing"] == [3]


def test_server_does_not_need_pytorch():
    # The free hosting has 512 MB of memory, and render.yaml does not install PyTorch.
    code = "import sys, trionfo.server, trionfo.numpy_q; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0

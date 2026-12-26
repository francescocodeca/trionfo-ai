"""Tests for the web server, with simulated connections."""

import asyncio
import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from trionfo.agents import FixedTrumpAgent, HeuristicAgent
from trionfo.cards import NUM_PLAYERS, RANK_NAMES, SUIT_NAMES, deal
from trionfo.server import Room, create_app
from trionfo.table import Table


@pytest.fixture
def make_client():
    """Return a function that opens a server; all its connections share one event loop."""
    clients = []

    def make(people, chooser=0):
        agent = FixedTrumpAgent(HeuristicAgent())
        agents = [None if s in people else agent for s in range(NUM_PLAYERS)]
        room = Room(Table(deal(np.random.default_rng(0)), chooser, agents), delay=0)
        client = TestClient(create_app(room))
        client.__enter__()
        clients.append(client)
        return client, room

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def act(socket, view):
    """Send the first legal action of a view."""
    if view["trump_choices"]:
        trump, cricca = view["trump_choices"][0]
        socket.send_json({"move": view["move"], "type": "trump", "trump": trump, "cricca": cricca})
    else:
        socket.send_json({"move": view["move"], "type": "card", "card": view["legal_cards"][0]})


@pytest.mark.parametrize("chooser", range(NUM_PLAYERS))
def test_one_person_plays_a_whole_hand_with_three_agents(make_client, chooser):
    client, _ = make_client({0}, chooser)
    with client.websocket_connect("/ws/0") as socket:
        view = socket.receive_json()["view"]
        while view["turn"] is not None:
            if view["turn"] == 0:
                act(socket, view)
            view = socket.receive_json()["view"]
    assert view["hand"] == []
    assert sum(view["points"]) in (11, 14)


def test_two_people_get_only_their_own_view(make_client):
    client, room = make_client({0, 2})
    with client.websocket_connect("/ws/0") as first:
        first.receive_json()
        with client.websocket_connect("/ws/2") as second:
            views = [first.receive_json()["view"], second.receive_json()["view"]]
            assert [tuple(v["hand"]) for v in views] == [room.table.state.hands[s] for s in (0, 2)]
            act(first, views[0])
            # The partner is told at once, without asking.
            assert second.receive_json()["view"]["trump"] is not None


def test_agents_wait_until_every_person_is_connected(make_client):
    client, room = make_client({0, 2}, chooser=1)
    with client.websocket_connect("/ws/0") as first:
        assert first.receive_json()["view"]["trump"] is None
        first.send_json({"move": 0, "type": "cancel"})
        assert "error" in first.receive_json()
        assert room.table.state.trump is None
        with client.websocket_connect("/ws/2"):
            assert first.receive_json()["view"]["trump"] is None
            assert first.receive_json()["view"]["trump"] is not None


def test_a_refused_action_is_answered_only_to_its_sender(make_client):
    client, _ = make_client({0, 2})
    with client.websocket_connect("/ws/0") as first:
        first.receive_json()
        with client.websocket_connect("/ws/2") as second:
            view = first.receive_json()["view"]
            second.receive_json()
            second.send_text("not json")
            assert "error" in second.receive_json()
            act(first, view)
            assert "view" in first.receive_json()
            assert "view" in second.receive_json()


def test_a_reloaded_page_takes_its_seat_back(make_client):
    client, room = make_client({0})
    with client.websocket_connect("/ws/0") as old:
        view = old.receive_json()["view"]
        with client.websocket_connect("/ws/0") as new:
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
def test_a_person_can_come_back_after_the_old_connection_died(make_client, error):
    _, room = make_client({0, 2})
    room.sockets = {0: FakeSocket(error), 2: FakeSocket(error)}
    new = FakeSocket()
    asyncio.run(room.serve(0, new))
    assert new.sent[0]["view"]["turn"] == 0


@pytest.mark.parametrize("seat", ["1", "4", "-1", "x"])
def test_seats_of_agents_and_unknown_seats_are_closed(make_client, seat):
    client, _ = make_client({0})
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/{seat}"):
            pass


def test_page_is_served_and_names_the_cards_as_the_engine_does(make_client):
    client, _ = make_client({0})
    response = client.get("/")
    assert response.status_code == 200
    names = {k: json.loads(v) for k, v in re.findall(r"const (\w+) = (\[.*\]);", response.text)}
    assert names["SUITS"] == list(SUIT_NAMES)
    assert names["RANKS"] == list(RANK_NAMES)

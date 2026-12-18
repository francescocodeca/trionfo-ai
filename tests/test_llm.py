"""Tests for the text rendering of an observation for a language-model agent."""

import re

import numpy as np
import pytest

from trionfo.cards import NUM_PLAYERS, RANK_NAMES, SUIT_NAMES, deal
from trionfo.cards import card_from_names as card
from trionfo.game import (
    choose_trump,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)
from trionfo.llm import SEAT_NAMES, observation_text

CARD_PATTERN = rf"({'|'.join(RANK_NAMES)}) di ({'|'.join(SUIT_NAMES)})"
PLAY_PATTERN = rf"({'|'.join(SEAT_NAMES)}): {CARD_PATTERN}(\*?)"


def mentioned_cards(text):
    return [card(rank, suit_name) for rank, suit_name in re.findall(CARD_PATTERN, text)]


def played_by_label(text):
    # Card -> (seat label, marked as winner) for every card shown as played in the text.
    return {
        card(rank, suit_name): (label, star == "*")
        for label, rank, suit_name, star in re.findall(PLAY_PATTERN, text)
    }


def play_states(seed):
    # Every state of one hand in which a card is to be played, with random legal choices.
    rng = np.random.default_rng(seed)
    state = new_hand(deal(rng), seed % NUM_PLAYERS)
    legal = legal_trump_choices(state)
    state = choose_trump(state, *legal[rng.integers(len(legal))])
    states = []
    while legal := legal_plays(state):
        states.append(state)
        state = play(state, legal[rng.integers(len(legal))])
    return states


def played_cards(state):
    tricks = [*state.past_tricks, (state.leader, state.trick)]
    return [c for _, cards in tricks for c in cards]


@pytest.mark.parametrize("seed", range(30))
def test_text_mentions_only_own_hand_and_played_cards(seed):
    for state in play_states(seed):
        for seat in range(NUM_PLAYERS):
            legal = legal_plays(state) if seat == to_move(state) else []
            text = observation_text(observation(state, seat), legal)
            assert set(mentioned_cards(text)) == set(state.hands[seat]) | set(played_cards(state))
            others = {c for s in range(NUM_PLAYERS) if s != seat for c in state.hands[s]}
            assert not others & set(mentioned_cards(text))


@pytest.mark.parametrize("seed", range(30))
def test_legal_line_lists_the_legal_cards(seed):
    for state in play_states(seed):
        legal = legal_plays(state)
        text = observation_text(observation(state, to_move(state)), legal)
        line = next(x for x in text.splitlines() if x.startswith("Legal cards: "))
        assert mentioned_cards(line) == legal


@pytest.mark.parametrize("seed", range(30))
def test_each_played_card_is_labelled_with_the_seat_that_played_it(seed):
    for state in play_states(seed):
        tricks = [*state.past_tricks, (state.leader, state.trick)]
        for seat in range(NUM_PLAYERS):
            labels = played_by_label(observation_text(observation(state, seat), []))
            expected = {
                c: SEAT_NAMES[(leader + k - seat) % NUM_PLAYERS]
                for leader, cards in tricks
                for k, c in enumerate(cards)
            }
            assert {c: label for c, (label, _) in labels.items()} == expected


@pytest.mark.parametrize("seed", range(30))
def test_marked_winner_leads_the_next_trick(seed):
    state = play_states(seed)[-1]
    seat = to_move(state)
    labels = played_by_label(observation_text(observation(state, seat), []))
    leaders = [leader for leader, _ in state.past_tricks[1:]] + [state.leader]
    for (_, cards), next_leader in zip(state.past_tricks, leaders, strict=True):
        winners = [labels[c][0] for c in cards if labels[c][1]]
        assert winners == [SEAT_NAMES[(next_leader - seat) % NUM_PLAYERS]]
    assert not any(labels[c][1] for c in state.trick)


@pytest.mark.parametrize("seed", range(30))
def test_first_line_names_trump_chooser_and_cricca(seed):
    state = play_states(seed)[0]
    for seat in range(NUM_PLAYERS):
        first = observation_text(observation(state, seat), []).splitlines()[0]
        chooser = SEAT_NAMES[(state.chooser - seat) % NUM_PLAYERS]
        cricca = "cricca declared" if state.cricca else "no cricca"
        assert first == f"Trump: {SUIT_NAMES[state.trump]}. Chosen by: {chooser} ({cricca})."


def test_first_move_shows_no_tricks_and_the_chooser_leads():
    state = play_states(0)[0]
    text = observation_text(observation(state, state.chooser), legal_plays(state))
    assert "Completed tricks: none." in text
    assert "Current trick: you lead." in text


def test_cricca_is_shown_when_declared():
    hands = [
        [card(r, "denari") for r in ("Asso", "2", "3")]
        + [card(r, "coppe") for r in RANK_NAMES[:7]],
        [card(r, "coppe") for r in RANK_NAMES[7:]] + [card(r, "spade") for r in RANK_NAMES[:7]],
        [card(r, "spade") for r in RANK_NAMES[7:]] + [card(r, "bastoni") for r in RANK_NAMES[:7]],
        [card(r, "bastoni") for r in RANK_NAMES[7:]] + [card(r, "denari") for r in RANK_NAMES[:7]],
    ]
    state = choose_trump(new_hand(hands, 0), 0, True)
    text = observation_text(observation(state, 1), [])
    assert text.splitlines()[0] == "Trump: denari. Chosen by: Previous opponent (cricca declared)."


def test_observation_text_needs_trump():
    state = new_hand(deal(np.random.default_rng(0)), 0)
    with pytest.raises(ValueError):
        observation_text(observation(state, 0), [])

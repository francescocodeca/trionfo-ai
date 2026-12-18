"""Tests for the language-model agent: text of an observation, prompt and model calls."""

import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

from trionfo.agents import HeuristicAgent
from trionfo.cards import NUM_PLAYERS, RANK_NAMES, SUIT_NAMES, card_name, deal, strength, suit
from trionfo.cards import card_from_names as card
from trionfo.game import (
    choose_trump,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    team_thirds,
    to_move,
)
from trionfo.llm import (
    RULES,
    SEAT_NAMES,
    LLMAgent,
    facts_text,
    move_prompt,
    observation_text,
    parse_card,
    points_text,
)
from trionfo.play import play_hand
from trionfo.rules import trick_winner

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


@pytest.mark.parametrize(
    ("thirds", "text"),
    [(0, "0"), (1, "1/3"), (2, "2/3"), (3, "1"), (10, "3 1/3"), (35, "11 2/3")],
)
def test_points_text(thirds, text):
    assert points_text(thirds) == text


def fact_line(text, start):
    lines = [line for line in text.splitlines() if line.startswith(start)]
    assert len(lines) <= 1
    return lines[0] if lines else None


@pytest.mark.parametrize("seed", range(30))
def test_facts_mention_only_cards_the_player_may_know(seed):
    for state in play_states(seed):
        for seat in range(NUM_PLAYERS):
            text = facts_text(observation(state, seat))
            allowed = set(state.hands[seat]) | set(played_cards(state))
            if state.cricca:
                allowed |= {card(r, SUIT_NAMES[state.trump]) for r in ("Asso", "2", "3")}
            assert set(mentioned_cards(text)) <= allowed


@pytest.mark.parametrize("seed", range(30))
def test_final_points_match_the_engine(seed):
    last = play_states(seed)[-1]
    state = play(last, legal_plays(last)[0])
    for seat in range(NUM_PLAYERS):
        ours, theirs = team_thirds(state)[seat % 2], team_thirds(state)[1 - seat % 2]
        line = fact_line(facts_text(observation(state, seat)), "- Points taken so far:")
        assert line == (
            f"- Points taken so far: your team {points_text(ours)}, "
            f"opponents {points_text(theirs)}."
        )


@pytest.mark.parametrize("seed", range(30))
def test_current_winner_is_shown_only_during_a_trick(seed):
    for state in play_states(seed):
        seat = to_move(state)
        line = fact_line(facts_text(observation(state, seat)), "- Winning the current trick:")
        if not state.trick:
            assert line is None
            continue
        k = trick_winner(list(state.trick), state.trump)
        who = SEAT_NAMES[(state.leader + k - seat) % NUM_PLAYERS]
        c = state.trick[k]
        assert line == f"- Winning the current trick: {who}, with {card_name(c)}."


@pytest.mark.parametrize("seed", range(30))
def test_every_stated_missing_suit_is_true(seed):
    for state in play_states(seed):
        for seat in range(NUM_PLAYERS):
            line = fact_line(facts_text(observation(state, seat)), "- Known missing suits:")
            pattern = rf"({'|'.join(SEAT_NAMES)}) has no ({'|'.join(SUIT_NAMES)})"
            for label, suit_name in re.findall(pattern, line):
                assert label != "You"
                holder = (seat + SEAT_NAMES.index(label)) % NUM_PLAYERS
                assert all(SUIT_NAMES[suit(c)] != suit_name for c in state.hands[holder])


def test_a_seat_that_does_not_follow_is_shown_as_missing_the_suit():
    hands = [
        [card(r, "denari") for r in RANK_NAMES[:5]] + [card(r, "coppe") for r in RANK_NAMES[:5]],
        [card(r, "denari") for r in RANK_NAMES[5:]] + [card(r, "coppe") for r in RANK_NAMES[5:]],
        [card(r, "spade") for r in RANK_NAMES[:5]] + [card(r, "bastoni") for r in RANK_NAMES[:5]],
        [card(r, "spade") for r in RANK_NAMES[5:]] + [card(r, "bastoni") for r in RANK_NAMES[5:]],
    ]
    state = choose_trump(new_hand(hands, 0), 0, False)
    state = play(play(state, card("4", "denari")), card("Cavallo", "denari"))
    state = play(state, card("4", "spade"))  # seat 2 has no denari
    expected = {0: "Partner", 1: "Next opponent", 3: "Previous opponent"}
    for seat, label in expected.items():
        line = fact_line(facts_text(observation(state, seat)), "- Known missing suits:")
        assert line == f"- Known missing suits: {label} has no denari."
    line = fact_line(facts_text(observation(state, 2)), "- Known missing suits:")
    assert line == "- Known missing suits: none."


@pytest.mark.parametrize("seed", range(30))
def test_master_cards_are_exactly_those_no_other_hand_can_beat(seed):
    for state in play_states(seed):
        for seat in range(NUM_PLAYERS):
            line = fact_line(facts_text(observation(state, seat)), "- Your cards that no other")
            others = [c for s in range(NUM_PLAYERS) if s != seat for c in state.hands[s]]
            expected = [
                c
                for c in state.hands[seat]
                if not any(suit(o) == suit(c) and strength(o) > strength(c) for o in others)
            ]
            assert mentioned_cards(line) == expected


@pytest.mark.parametrize("seed", range(30))
def test_unseen_counts_match_the_other_hands(seed):
    for state in play_states(seed):
        for seat in range(NUM_PLAYERS):
            line = fact_line(facts_text(observation(state, seat)), "- Cards not yet seen")
            others = [c for s in range(NUM_PLAYERS) if s != seat for c in state.hands[s]]
            counts = ", ".join(
                f"{name} {sum(suit(c) == s for c in others)}" for s, name in enumerate(SUIT_NAMES)
            )
            assert line == f"- Cards not yet seen, held by the other three players: {counts}."


def test_cricca_cards_still_held_are_shown():
    hands = [
        [card(r, "denari") for r in ("Asso", "2", "3")]
        + [card(r, "coppe") for r in RANK_NAMES[:7]],
        [card(r, "coppe") for r in RANK_NAMES[7:]] + [card(r, "spade") for r in RANK_NAMES[:7]],
        [card(r, "spade") for r in RANK_NAMES[7:]] + [card(r, "bastoni") for r in RANK_NAMES[:7]],
        [card(r, "bastoni") for r in RANK_NAMES[7:]] + [card(r, "denari") for r in RANK_NAMES[:7]],
    ]
    state = play(choose_trump(new_hand(hands, 0), 0, True), card("Asso", "denari"))
    text = facts_text(observation(state, 1))
    assert (
        fact_line(text, "- Previous opponent still holds")
        == "- Previous opponent still holds (shown by the cricca): 2 di denari, 3 di denari."
    )


def test_facts_text_needs_trump():
    state = new_hand(deal(np.random.default_rng(0)), 0)
    with pytest.raises(ValueError):
        facts_text(observation(state, 0))


def test_rules_give_the_engine_order_of_ranks_and_the_seat_names():
    assert "highest first: " + ", ".join(reversed(RANK_NAMES)) + "." in RULES
    assert "You, Next opponent, Partner, Previous opponent" in RULES
    assert all(name in RULES for name in SUIT_NAMES)


@pytest.mark.parametrize("seed", range(10))
def test_move_prompt_adds_the_facts_only_when_asked(seed):
    for state in play_states(seed):
        obs, legal = observation(state, to_move(state)), legal_plays(state)
        assert move_prompt(obs, legal, facts=False) == observation_text(obs, legal)
        expected = observation_text(obs, legal) + "\n\nCertain facts:\n" + facts_text(obs)
        assert move_prompt(obs, legal) == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Asso di denari", "Asso di denari"),
        ("  asso di DENARI.\n", "Asso di denari"),
        ("I play Re di coppe because it is safe.", "Re di coppe"),
        ("Re di spade", None),  # not legal
        ("Asso di denari or Re di coppe", None),  # two cards
        ("Asso", None),
        ("", None),
    ],
)
def test_parse_card(reply, expected):
    legal = [card("Asso", "denari"), card("Re", "coppe"), card("4", "bastoni")]
    assert parse_card(reply, legal) == (None if expected is None else card(*expected.split(" di ")))


class FakeClient:
    """Stands in for openai.OpenAI: replies from a list, or the first legal card if None."""

    HEADERS = {"x-ratelimit-remaining-requests": "9", "content-type": "application/json"}

    def __init__(self, replies=None):
        self.replies = list(replies) if replies is not None else None
        self.requests = []
        self.responses = self
        self.with_raw_response = self

    def create(self, **request):
        self.requests.append(request)
        if self.replies is not None:
            reply = self.replies.pop(0)
        else:
            prompt = request["input"][0]["content"]
            line = next(x for x in prompt.splitlines() if x.startswith("Legal cards: "))
            reply = line.removeprefix("Legal cards: ").split(", ")[0]
        usage = SimpleNamespace(
            input_tokens=100,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
            output_tokens=5,
            output_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
        response = SimpleNamespace(output_text=reply, usage=usage)
        return SimpleNamespace(headers=self.HEADERS, parse=lambda: response)


def llm_agent(client, facts=True):
    return LLMAgent(HeuristicAgent(), client, "test-model", "none", np.random.default_rng(0), facts)


def first_move(seed=0):
    state = play_states(seed)[0]
    return observation(state, to_move(state)), legal_plays(state)


def test_a_single_legal_card_is_played_without_calling_the_model():
    client = FakeClient([])
    obs, legal = first_move()
    assert llm_agent(client).play_card(obs, legal[:1]) == legal[0]
    assert client.requests == []


@pytest.mark.parametrize("facts", [True, False])
def test_a_legal_reply_is_played_and_logged(facts):
    obs, legal = first_move()
    client = FakeClient([card_name(legal[1])])
    agent = llm_agent(client, facts)
    assert agent.play_card(obs, legal) == legal[1]
    [request] = client.requests
    assert request["model"] == "test-model"
    assert request["instructions"] == RULES
    assert request["reasoning"] == {"effort": "none"}
    assert request["input"] == [{"role": "user", "content": move_prompt(obs, legal, facts)}]
    [call] = agent.calls
    assert (call["move"], call["attempt"], call["card"], agent.fallbacks) == (1, 1, legal[1], 0)
    assert call["input_tokens"] == 100 and call["reasoning_tokens"] == 0
    assert call["rate_limits"] == {"x-ratelimit-remaining-requests": "9"}


def test_an_illegal_reply_is_followed_by_one_retry():
    obs, legal = first_move()
    illegal = next(c for c in range(40) if c not in legal)
    client = FakeClient([card_name(illegal), card_name(legal[2])])
    agent = llm_agent(client)
    assert agent.play_card(obs, legal) == legal[2]
    first, second = client.requests
    assert second["input"][:2] == [
        first["input"][0],
        {"role": "assistant", "content": card_name(illegal)},
    ]
    assert second["input"][2]["role"] == "user"
    assert set(mentioned_cards(second["input"][2]["content"])) == set(legal)
    assert [c["attempt"] for c in agent.calls] == [1, 2]
    assert agent.calls[0]["card"] == illegal and agent.fallbacks == 0


def test_two_failed_replies_give_a_random_legal_card():
    obs, legal = first_move()
    client = FakeClient(["I am not sure.", "Re di nothing"])
    agent = llm_agent(client)
    assert agent.play_card(obs, legal) in legal
    assert len(client.requests) == 2 and agent.fallbacks == 1


def test_trump_and_cancel_come_from_the_wrapped_agent():
    hand = tuple(deal(np.random.default_rng(0))[0])
    agent, fixed = llm_agent(FakeClient([])), HeuristicAgent()
    legal = legal_trump_choices(new_hand([list(hand)] * 4, 0))
    assert agent.choose_trump(hand, legal) == fixed.choose_trump(hand, legal)
    assert agent.cancel_hand(hand) == fixed.cancel_hand(hand)


@pytest.mark.parametrize("seed", range(5))
def test_a_whole_hand_can_be_played_by_llm_agents(seed):
    client = FakeClient()
    agent = llm_agent(client)
    hands = deal(np.random.default_rng(seed))
    state = play_hand(hands, seed % NUM_PLAYERS, [agent] * NUM_PLAYERS)
    assert len(state.past_tricks) == 10
    assert agent.fallbacks == 0
    assert [c["move"] for c in agent.calls] == list(range(1, len(agent.calls) + 1))


def test_calls_are_spaced_by_the_minimum_interval():
    obs, legal = first_move()
    client = FakeClient([card_name(legal[0])] * 3)
    agent = LLMAgent(HeuristicAgent(), client, "m", "none", np.random.default_rng(0), True, 0.05)
    start = time.monotonic()
    for _ in range(3):
        agent.play_card(obs, legal)
    assert time.monotonic() - start >= 0.1

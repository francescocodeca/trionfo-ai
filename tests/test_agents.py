"""Tests for the agents and the fixed policies."""

from collections import Counter

import numpy as np
import pytest

from trionfo.agents import (
    CANCEL_MAX_TRUMPS,
    CancelModelAgent,
    CancelRuleAgent,
    FixedTrumpAgent,
    HeuristicAgent,
    QAgent,
    RandomAgent,
    fixed_cancel,
    fixed_trump_choice,
    heuristic_follow,
    heuristic_lead,
    model_cancel,
    ranked_trump_suits,
)
from trionfo.cards import NUM_CARDS, NUM_PLAYERS, NUM_STRENGTHS, deal, suit
from trionfo.cards import card_from_names as card
from trionfo.encoding import (
    PAIR_SIZE,
    STATE_SIZE,
    TRUMP_CHOICE_SIZE,
    encode_pairs,
    encode_trump_choice,
    relative_card,
)
from trionfo.game import (
    Observation,
    can_cancel,
    choose_trump,
    cricca_suits,
    hand_points,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)
from trionfo.linear import LinearQ
from trionfo.play import play_hand
from trionfo.rules import legal_cards


def cards(ranks, suit_name):
    return [card(rank, suit_name) for rank in ranks]


@pytest.mark.parametrize(
    ("hand", "expected"),
    [
        (
            cards(["Fante", "Cavallo", "Re"], "coppe") + cards(["4", "5", "6", "7"], "spade"),
            (2, False),
        ),
        (cards(["Fante", "Cavallo", "Re"], "coppe") + cards(["4", "5", "6"], "spade"), (1, False)),
        (cards(["3", "4"], "coppe") + cards(["Asso", "4"], "spade"), (1, False)),
        (cards(["Re"], "bastoni") + cards(["Re"], "coppe"), (1, False)),
        (
            cards(["Asso", "2", "3"], "denari") + cards(["4", "5", "6", "7", "Fante"], "spade"),
            (0, True),
        ),
        (
            cards(["Asso", "2", "3"], "bastoni")
            + cards(["Asso", "2", "3"], "coppe")
            + cards(["4", "5", "6", "7"], "spade"),
            (1, True),
        ),
        (
            cards(["Asso", "2", "3"], "coppe")
            + cards(["4", "Asso", "2", "3"], "bastoni")
            + cards(["5", "6", "7"], "spade"),
            (3, True),
        ),
    ],
)
def test_fixed_trump_choice_examples(hand, expected):
    assert fixed_trump_choice(tuple(sorted(hand))) == expected


@pytest.mark.parametrize("seed", range(20))
def test_fixed_trump_choice_is_legal_and_declares_every_cricca(seed):
    state = new_hand(deal(np.random.default_rng(seed)), seed % 4)
    hand = state.hands[state.chooser]
    trump, declared = fixed_trump_choice(hand)
    assert (trump, declared) in legal_trump_choices(state)
    assert declared == bool(cricca_suits(hand))


@pytest.mark.parametrize(
    ("hand", "expected"),
    [
        (
            cards(["Fante", "Cavallo", "Re"], "coppe") + cards(["4", "5", "6"], "spade"),
            [1, 2, 0, 3],
        ),
        (
            cards(["3", "4"], "coppe") + cards(["Asso", "4"], "spade") + cards(["7"], "bastoni"),
            [1, 2, 3, 0],
        ),
    ],
)
def test_ranked_trump_suits_examples(hand, expected):
    assert ranked_trump_suits(tuple(sorted(hand))) == expected


@pytest.mark.parametrize("seed", range(20))
def test_ranked_trump_suits_orders_by_length_and_starts_with_the_fixed_rule(seed):
    for hand in deal(np.random.default_rng(seed)):
        ranked = ranked_trump_suits(tuple(hand))
        lengths = [sum(suit(c) == s for c in hand) for s in ranked]
        assert sorted(ranked) == list(range(4))
        assert lengths == sorted(lengths, reverse=True)
        if not cricca_suits(tuple(hand)):
            assert ranked[0] == fixed_trump_choice(tuple(hand))[0]


@pytest.mark.parametrize(
    ("lengths", "expected"),
    [
        ((3, 3, 2, 2), True),
        ((2, 3, 3, 2), True),
        ((3, 3, 3, 1), True),
        ((4, 2, 2, 2), False),
        ((2, 2, 2, 4), False),
        ((4, 4, 1, 1), False),
    ],
)
def test_fixed_cancel_cancels_only_with_three_trumps(lengths, expected):
    hand = tuple(NUM_STRENGTHS * s + f for s, n in enumerate(lengths) for f in range(n))
    assert fixed_cancel(hand) is expected


@pytest.mark.parametrize("seed", range(200))
def test_fixed_cancel_on_cancellable_hands_depends_on_the_longest_suit(seed):
    hands = deal(np.random.default_rng(seed))
    for seat, hand in enumerate(hands):
        if not can_cancel(new_hand(hands, seat)):
            continue
        longest = max(sum(suit(c) == s for c in hand) for s in range(4))
        assert fixed_cancel(tuple(hand)) is (longest <= CANCEL_MAX_TRUMPS)


def trump_count_model(sign, offset):
    # Estimate of a choice = sign * (cards of the candidate trump suit) + offset.
    model = LinearQ(TRUMP_CHOICE_SIZE)
    model.w[:NUM_STRENGTHS] = sign
    model.b = offset
    return model


@pytest.mark.parametrize(("offset", "cancelled"), [(-0.1, True), (0.1, False)])
def test_model_cancel_cancels_when_the_estimate_is_below_zero(offset, cancelled):
    hand = tuple(NUM_STRENGTHS * s + f for s, n in enumerate((4, 2, 2, 2)) for f in range(n))
    assert model_cancel(trump_count_model(0.0, offset), hand) is cancelled


def test_model_cancel_uses_the_fixed_rule_trump_not_the_best_estimate():
    # Rule's trump has 3 cards: estimate -0.5; a 2-card suit would get +0.5.
    hand = tuple(NUM_STRENGTHS * s + f for s, n in enumerate((3, 3, 2, 2)) for f in range(n))
    assert model_cancel(trump_count_model(-1.0, 2.5), hand) is True


@pytest.mark.parametrize("seed", range(200))
def test_model_cancel_with_trump_count_minus_three_and_a_half_matches_the_rule(seed):
    model = trump_count_model(1.0, -(CANCEL_MAX_TRUMPS + 0.5))
    hands = deal(np.random.default_rng(seed))
    for seat, hand in enumerate(hands):
        if can_cancel(new_hand(hands, seat)):
            assert model_cancel(model, tuple(hand)) is fixed_cancel(tuple(hand))


@pytest.mark.parametrize(
    ("method", "legal"),
    [
        ("choose_trump", [(0, False), (1, False), (1, True), (2, False), (3, False)]),
        ("play_card", [3, 17, 25]),
    ],
)
def test_random_agent_picks_every_legal_action_uniformly(method, legal):
    agent = RandomAgent(np.random.default_rng(0))
    draws = [getattr(agent, method)(None, legal) for _ in range(6000)]
    assert all(type(draw) is type(legal[0]) for draw in draws)
    counts = Counter(draws)
    assert set(counts) == set(legal)
    for action in legal:
        assert counts[action] / len(draws) == pytest.approx(1 / len(legal), abs=0.02)


def lead_obs(hand, past_tricks=()):
    return Observation(
        hand=tuple(sorted(hand)),
        chooser=0,
        trump=3,
        cricca=False,
        leader=0,
        trick=(),
        past_tricks=tuple(past_tricks),
    )


SPADE_TRICK_WITH_THE_3 = (2, tuple(cards(["3", "4", "5", "6"], "spade")))


@pytest.mark.parametrize(
    ("hand", "past_tricks", "expected"),
    [
        # Rule 1: master Ace outside trump, here after the 3 has gone and with the 2 in hand.
        (
            cards(["Asso", "2"], "spade") + cards(["4"], "coppe"),
            [SPADE_TRICK_WITH_THE_3],
            card("Asso", "spade"),
        ),
        # Rule 1: the cricca makes the Ace master, and it comes before the 3 of rule 2.
        (cards(["Asso", "2", "3"], "coppe") + cards(["4"], "denari"), [], card("Asso", "coppe")),
        # An Ace that is not master is not led: rule 3 voids coppe instead.
        (cards(["Asso"], "spade") + cards(["4"], "coppe"), [], card("4", "coppe")),
        # A master Ace of trump is not led: rule 4 leads the cheapest card outside trump.
        (
            cards(["Asso", "2", "3"], "bastoni") + cards(["5", "Re"], "denari"),
            [],
            card("5", "denari"),
        ),
        # Rule 2: with the 3 and the 2, lead the 3.
        (cards(["2", "3"], "coppe") + cards(["4"], "spade"), [], card("3", "coppe")),
        # Rule 3: the shortest suit without points, even if another suit has a lower card.
        (
            cards(["7"], "spade") + cards(["5", "6"], "coppe") + cards(["4", "Re"], "denari"),
            [],
            card("7", "spade"),
        ),
        # Rule 4: cheapest card outside trump, a Fante before a Re and before the Ace.
        (
            cards(["Re", "Asso"], "coppe")
            + cards(["Fante", "Cavallo"], "spade")
            + cards(["4"], "bastoni"),
            [],
            card("Fante", "spade"),
        ),
        # Rule 4: an Ace outside trump before a trump.
        (cards(["Asso"], "coppe") + cards(["4"], "bastoni"), [], card("Asso", "coppe")),
        # Rule 4: only trumps left, the lowest.
        (cards(["4", "Re"], "bastoni"), [], card("4", "bastoni")),
    ],
)
def test_heuristic_lead_examples(hand, past_tricks, expected):
    assert heuristic_lead(lead_obs(hand, past_tricks), sorted(hand)) == expected


def test_heuristic_lead_plays_the_only_legal_card_after_a_cricca():
    hand = cards(["Asso", "2", "3"], "bastoni") + cards(["4"], "coppe")
    assert heuristic_lead(lead_obs(hand), [card("Asso", "bastoni")]) == card("Asso", "bastoni")


@pytest.mark.parametrize("seed", range(20))
def test_heuristic_lead_is_always_legal(seed):
    rng = np.random.default_rng(seed)
    state = new_hand(deal(rng), seed % 4)
    state = choose_trump(state, *fixed_trump_choice(state.hands[state.chooser]))
    while not all(hand == () for hand in state.hands):
        legal = legal_plays(state)
        if not state.trick:
            assert heuristic_lead(observation(state, to_move(state)), legal) in legal
        state = play(state, legal[rng.integers(len(legal))])


def follow_obs(hand, trick, past_tricks=()):
    return Observation(
        hand=tuple(sorted(hand)),
        chooser=0,
        trump=3,
        cricca=False,
        leader=(NUM_PLAYERS - len(trick)) % NUM_PLAYERS,
        trick=tuple(trick),
        past_tricks=tuple(past_tricks),
    )


SPADE_TRICKS = [
    (0, tuple(cards(["5", "6", "7", "Fante"], "spade"))),
    (0, tuple(cards(["Cavallo", "Re"], "spade") + cards(["4", "5"], "coppe"))),
]
NEXT_VOID_IN_SPADE = (2, tuple(cards(["Re", "5", "6"], "spade") + cards(["4"], "coppe")))


@pytest.mark.parametrize(
    ("hand", "trick", "past_tricks", "expected"),
    [
        # Rule 5, last: the partner wins, load the card with the most points outside trump.
        (
            cards(["Asso", "Fante"], "spade") + cards(["6"], "denari"),
            cards(["4", "Re", "5"], "coppe"),
            [],
            card("Asso", "spade"),
        ),
        # Rule 5, last: equal points, give the Re and keep the 3.
        (
            cards(["Re", "3"], "spade") + cards(["4"], "denari"),
            cards(["4", "Re", "5"], "coppe"),
            [],
            card("Re", "spade"),
        ),
        # Rule 5, last and following suit: load without overtaking the partner.
        (
            cards(["6", "Cavallo"], "coppe") + cards(["Asso"], "spade"),
            cards(["4", "Re", "5"], "coppe"),
            [],
            card("Cavallo", "coppe"),
        ),
        # Rule 5, third: the partner's 3 is master and many spade are unseen, load.
        (
            cards(["Asso", "5"], "denari"),
            cards(["3", "4"], "spade"),
            [],
            card("Asso", "denari"),
        ),
        # Third: the partner's Re is not master, give the cheapest card and do not cut him.
        (
            cards(["Asso", "5"], "denari") + cards(["4"], "bastoni"),
            cards(["Re", "4"], "spade"),
            [],
            card("5", "denari"),
        ),
        # Third: only two spade unseen, a cut is likely, do not load.
        (
            cards(["Asso", "5"], "denari"),
            cards(["3", "4"], "spade"),
            SPADE_TRICKS,
            card("5", "denari"),
        ),
        # Third: the next player has shown no spade, do not load.
        (
            cards(["Asso", "5"], "denari"),
            cards(["3", "4"], "spade"),
            [NEXT_VOID_IN_SPADE],
            card("5", "denari"),
        ),
        # Third: a master trump led by the partner cannot be cut, load.
        (
            cards(["Asso", "5"], "denari"),
            cards(["3", "4"], "bastoni"),
            [],
            card("Asso", "denari"),
        ),
        # Rule 6, ace second: with the Ace and the 2, the Ace instead of the cheaper Re.
        (cards(["Asso", "2", "Re"], "coppe"), cards(["5"], "coppe"), [], card("Asso", "coppe")),
        # No ace second without the 2 or the 3: the Re wins more cheaply.
        (cards(["Asso", "Re"], "coppe"), cards(["5"], "coppe"), [], card("Re", "coppe")),
        # No ace second when the Ace would not win: give the cheapest card.
        (cards(["Asso", "2", "Re"], "coppe"), cards(["3"], "coppe"), [], card("Re", "coppe")),
        # Rule 7: win in suit with the lowest winning card.
        (
            cards(["Cavallo", "3"], "coppe"),
            cards(["Fante", "4", "6"], "coppe"),
            [],
            card("Cavallo", "coppe"),
        ),
        # Rule 7: cut with the lowest trump when the trick holds points.
        (
            cards(["4", "6"], "bastoni") + cards(["7"], "denari"),
            cards(["Re", "4", "5"], "coppe"),
            [],
            card("4", "bastoni"),
        ),
        # Rule 8: no points on the trick, do not cut.
        (
            cards(["4"], "bastoni") + cards(["7"], "denari"),
            cards(["4", "5", "6"], "coppe"),
            [],
            card("7", "denari"),
        ),
        # Rule 8: cannot win, give the cheapest card of the suit.
        (cards(["4", "Re"], "coppe"), cards(["3"], "coppe"), [], card("4", "coppe")),
        # Rule 8: only trumps and no points, never the highest trump.
        (cards(["4", "Asso"], "bastoni"), cards(["4"], "coppe"), [], card("4", "bastoni")),
    ],
)
def test_heuristic_follow_examples(hand, trick, past_tricks, expected):
    obs = follow_obs(hand, trick, past_tricks)
    assert heuristic_follow(obs, legal_cards(sorted(hand), trick)) == expected


@pytest.mark.parametrize("seed", range(20))
def test_heuristic_follow_is_always_legal(seed):
    rng = np.random.default_rng(seed)
    state = new_hand(deal(rng), seed % 4)
    state = choose_trump(state, *fixed_trump_choice(state.hands[state.chooser]))
    while not all(hand == () for hand in state.hands):
        legal = legal_plays(state)
        if state.trick:
            assert heuristic_follow(observation(state, to_move(state)), legal) in legal
        state = play(state, legal[rng.integers(len(legal))])


@pytest.mark.parametrize("seed", range(20))
def test_heuristic_agent_uses_the_fixed_trump_rule_and_the_lead_and_follow_rules(seed):
    rng = np.random.default_rng(seed)
    agent = HeuristicAgent()
    state = new_hand(deal(rng), seed % 4)
    hand = state.hands[state.chooser]
    assert agent.choose_trump(hand, legal_trump_choices(state)) == fixed_trump_choice(hand)
    state = choose_trump(state, *fixed_trump_choice(hand))
    while not all(hand == () for hand in state.hands):
        legal = legal_plays(state)
        obs = observation(state, to_move(state))
        rule = heuristic_follow if obs.trick else heuristic_lead
        assert agent.play_card(obs, legal) == rule(obs, legal)
        state = play(state, legal[rng.integers(len(legal))])


@pytest.mark.parametrize("seed", range(20))
def test_heuristic_agents_play_whole_hands_deterministically(seed):
    hands = deal(np.random.default_rng(seed))
    state = play_hand(hands, seed % 4, [HeuristicAgent()] * 4)
    assert sum(hand_points(state)) == (14 if state.cricca else 11)
    assert play_hand(hands, seed % 4, [HeuristicAgent()] * 4) == state


class LastCardSpy:
    def __init__(self):
        self.calls = []

    def choose_trump(self, hand, legal):
        raise AssertionError("the wrapped agent must not choose trump")

    def play_card(self, obs, legal):
        self.calls.append((obs, legal))
        return legal[-1]


@pytest.mark.parametrize("seed", range(20))
def test_fixed_trump_agent_uses_the_fixed_rule_and_delegates_every_card(seed):
    spy = LastCardSpy()
    agent = FixedTrumpAgent(spy)
    state = new_hand(deal(np.random.default_rng(seed)), seed % 4)
    hand = state.hands[state.chooser]
    assert agent.choose_trump(hand, legal_trump_choices(state)) == fixed_trump_choice(hand)
    state = choose_trump(state, *fixed_trump_choice(hand))
    obs = observation(state, to_move(state))
    legal = legal_plays(state)
    assert agent.play_card(obs, legal) == legal[-1]
    assert spy.calls == [(obs, legal)]


@pytest.mark.parametrize(("lengths", "cancelled"), [((3, 3, 2, 2), True), ((4, 2, 2, 2), False)])
def test_cancel_rule_agent_cancels_a_worthless_hand_only_with_three_trumps(lengths, cancelled):
    chooser_hand = [NUM_STRENGTHS * s + f for s, n in enumerate(lengths) for f in range(n)]
    rest = [c for c in range(NUM_CARDS) if c not in chooser_hand]
    hands = [chooser_hand, rest[:10], rest[10:20], rest[20:]]
    state = play_hand(hands, 0, [CancelRuleAgent(HeuristicAgent())] * 4)
    assert state.cancelled is cancelled


@pytest.mark.parametrize("seed", range(200))
def test_cancel_rule_agent_plays_like_the_wrapped_agent_when_it_does_not_cancel(seed):
    hands, chooser = deal(np.random.default_rng(seed)), seed % 4
    wrapped = play_hand(hands, chooser, [CancelRuleAgent(HeuristicAgent())] * 4)
    plain = play_hand(hands, chooser, [HeuristicAgent()] * 4)
    hand = tuple(sorted(hands[chooser]))
    should_cancel = can_cancel(new_hand(hands, chooser)) and fixed_cancel(hand)
    assert wrapped.cancelled is should_cancel
    if not should_cancel:
        assert wrapped == plain


@pytest.mark.parametrize(("offset", "cancelled"), [(-0.1, True), (0.1, False)])
def test_cancel_model_agent_cancels_a_worthless_hand_when_the_estimate_is_below_zero(
    offset, cancelled
):
    chooser_hand = [NUM_STRENGTHS * s + f for s, n in enumerate((4, 2, 2, 2)) for f in range(n)]
    rest = [c for c in range(NUM_CARDS) if c not in chooser_hand]
    hands = [chooser_hand, rest[:10], rest[10:20], rest[20:]]
    agent = CancelModelAgent(HeuristicAgent(), trump_count_model(0.0, offset))
    assert play_hand(hands, 0, [agent] * 4).cancelled is cancelled


@pytest.mark.parametrize("seed", range(200))
def test_cancel_model_agent_with_the_rule_as_model_plays_like_cancel_rule_agent(seed):
    hands, chooser = deal(np.random.default_rng(seed)), seed % 4
    model = trump_count_model(1.0, -(CANCEL_MAX_TRUMPS + 0.5))
    with_model = play_hand(hands, chooser, [CancelModelAgent(HeuristicAgent(), model)] * 4)
    with_rule = play_hand(hands, chooser, [CancelRuleAgent(HeuristicAgent())] * 4)
    assert with_model == with_rule


def opening_obs(seed):
    # The chooser leads the first trick: all ten cards are legal.
    rng = np.random.default_rng(seed)
    state = choose_trump(new_hand(deal(rng), 0), seed % 4, False)
    return observation(state, 0), legal_plays(state)


@pytest.mark.parametrize("seed", range(20))
def test_q_agent_greedy_plays_the_card_with_the_highest_value(seed):
    obs, legal = opening_obs(seed)
    model = LinearQ(PAIR_SIZE)
    # Value of each card = its reordered index, so the best card is the one with the largest.
    model.w[STATE_SIZE : STATE_SIZE + NUM_CARDS] = np.arange(NUM_CARDS)
    agent = QAgent(model, 0.0, np.random.default_rng(seed))
    best = max(legal, key=lambda c: relative_card(c, obs.trump))
    assert agent.play_card(obs, legal) == best
    np.testing.assert_array_equal(agent.chosen, encode_pairs(obs, [best]))


def test_q_agent_breaks_ties_at_random():
    obs, legal = opening_obs(0)
    agent = QAgent(LinearQ(PAIR_SIZE), 0.0, np.random.default_rng(0))
    counts = Counter(agent.play_card(obs, legal) for _ in range(30 * len(legal)))
    assert set(counts) == set(legal)
    assert len(agent.chosen) == 30 * len(legal)


def test_q_agent_with_epsilon_one_ignores_the_model():
    obs, legal = opening_obs(1)
    model = LinearQ(PAIR_SIZE)
    model.w[STATE_SIZE : STATE_SIZE + NUM_CARDS] = np.arange(NUM_CARDS)
    agent = QAgent(model, 1.0, np.random.default_rng(1))
    counts = Counter(agent.play_card(obs, legal) for _ in range(30 * len(legal)))
    assert set(counts) == set(legal)


@pytest.mark.parametrize("seed", range(5))
def test_q_agent_self_play_keeps_one_row_per_card_played(seed):
    rng = np.random.default_rng(seed)
    agent = QAgent(LinearQ(PAIR_SIZE), 0.1, rng)
    play_hand(deal(rng), seed % NUM_PLAYERS, [agent] * NUM_PLAYERS)
    assert len(agent.chosen) == NUM_CARDS
    assert all(row.shape == (PAIR_SIZE,) for row in agent.chosen)


def test_q_agent_without_keep_rows_plays_the_same_cards_and_keeps_none():
    hands, chooser = deal(np.random.default_rng(7)), 3
    keeping = QAgent(LinearQ(PAIR_SIZE), 0.1, np.random.default_rng(7))
    not_keeping = QAgent(LinearQ(PAIR_SIZE), 0.1, np.random.default_rng(7), keep_rows=False)
    first = play_hand(hands, chooser, [keeping] * NUM_PLAYERS)
    second = play_hand(hands, chooser, [not_keeping] * NUM_PLAYERS)
    assert first == second
    assert len(keeping.chosen) == NUM_CARDS
    assert not_keeping.chosen == []


def trump_start(seed):
    state = new_hand(deal(np.random.default_rng(seed)), seed % NUM_PLAYERS)
    return state.hands[state.chooser], legal_trump_choices(state)


@pytest.mark.parametrize("seed", range(20))
def test_q_agent_trump_model_greedy_picks_the_longest_suit(seed):
    hand, legal = trump_start(seed)
    model = LinearQ(TRUMP_CHOICE_SIZE)
    # Value of a choice = number of trump cards, so the best is a longest suit.
    model.w[:NUM_STRENGTHS] = 1.0
    agent = QAgent(LinearQ(PAIR_SIZE), 0.0, np.random.default_rng(seed), trump_model=model)
    trump, cricca = agent.choose_trump(hand, legal)
    assert (trump, cricca) in legal
    lengths = [sum(suit(c) == s for c in hand) for s, _ in legal]
    assert sum(suit(c) == trump for c in hand) == max(lengths)
    np.testing.assert_array_equal(agent.trump_row, encode_trump_choice(hand, trump, cricca))


def test_q_agent_trump_model_declares_the_cricca_when_it_is_worth_most():
    hand = cards(["Asso", "2", "3"], "spade") + cards(["4", "5", "6", "7"], "coppe")
    hand += cards(["4", "5", "6"], "bastoni")
    legal = legal_trump_choices(new_hand([hand, [], [], []], 0))
    model = LinearQ(TRUMP_CHOICE_SIZE)
    model.w[-1] = 1.0
    agent = QAgent(LinearQ(PAIR_SIZE), 0.0, np.random.default_rng(0), trump_model=model)
    assert agent.choose_trump(tuple(sorted(hand)), legal) == (suit(card("3", "spade")), True)


def test_q_agent_trump_model_with_epsilon_one_tries_every_legal_choice():
    hand, legal = trump_start(3)
    agent = QAgent(
        LinearQ(PAIR_SIZE),
        0.0,
        np.random.default_rng(3),
        trump_model=LinearQ(TRUMP_CHOICE_SIZE),
        trump_epsilon=1.0,
    )
    assert {agent.choose_trump(hand, legal) for _ in range(30 * len(legal))} == set(legal)


@pytest.mark.parametrize("seed", range(5))
def test_q_agent_without_trump_model_uses_the_fixed_rule_and_no_random_numbers(seed):
    hand, legal = trump_start(seed)
    rng = np.random.default_rng(seed)
    before = rng.bit_generator.state
    agent = QAgent(LinearQ(PAIR_SIZE), 0.1, rng, trump_epsilon=1.0)
    assert agent.choose_trump(hand, legal) == fixed_trump_choice(hand)
    assert rng.bit_generator.state == before
    assert agent.trump_row is None

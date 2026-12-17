"""Tests for the PettingZoo environment and its raw observation."""

import numpy as np
import pytest
from pettingzoo.test import api_test

from trionfo.agents import CancelRuleAgent, HeuristicAgent, fixed_cancel
from trionfo.cards import HAND_SIZE, NUM_CARDS, NUM_PLAYERS, NUM_SUITS, deal, suit
from trionfo.cards import card_from_names as card
from trionfo.env import (
    CANCEL_ACTION,
    NUM_ACTIONS,
    OBSERVATION_SIZE,
    TrionfoEnv,
    action_mask,
    encode_observation,
    trump_action,
)
from trionfo.game import (
    can_cancel,
    choose_trump,
    first_chooser,
    hand_points,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
)
from trionfo.play import play_hand

SEAT_START = NUM_CARDS + NUM_SUITS + NUM_PLAYERS + 1
TRICK_START = SEAT_START + NUM_PLAYERS * NUM_CARDS


def cards(ranks, suit_name):
    return [card(rank, suit_name) for rank in ranks]


def random_hand_states(seed):
    # Every state of one hand with a random trump and random legal cards, trump chosen first.
    rng = np.random.default_rng(seed)
    state = new_hand(deal(rng), seed % NUM_PLAYERS)
    states = [state]
    legal = legal_trump_choices(state)
    state = choose_trump(state, *legal[rng.integers(len(legal))])
    while legal := legal_plays(state):
        states.append(state)
        state = play(state, legal[rng.integers(len(legal))])
    return states + [state]


def test_observation_size():
    assert OBSERVATION_SIZE == 609


@pytest.mark.parametrize("seed", range(20))
def test_encode_observation_before_trump_shows_only_the_hand_and_the_chooser(seed):
    state = new_hand(deal(np.random.default_rng(seed)), seed % NUM_PLAYERS)
    for seat in range(NUM_PLAYERS):
        v = encode_observation(observation(state, seat))
        assert v.dtype == np.int8 and v.shape == (OBSERVATION_SIZE,)
        assert np.flatnonzero(v[:NUM_CARDS]).tolist() == sorted(state.hands[seat])
        assert not v[NUM_CARDS : NUM_CARDS + NUM_SUITS].any()
        chooser = (state.chooser - seat) % NUM_PLAYERS
        assert np.flatnonzero(v[NUM_CARDS + NUM_SUITS : SEAT_START - 1]).tolist() == [chooser]
        assert not v[SEAT_START - 1 :].any()


def test_encode_observation_places_a_card_by_relative_seat_and_trick():
    state = new_hand(deal(np.random.default_rng(0)), 1)
    trump, cricca = legal_trump_choices(state)[0]
    state = choose_trump(state, trump, cricca)
    card = legal_plays(state)[0]
    state = play(state, card)
    v = encode_observation(observation(state, 0))
    # Seat 1 led: it is the next player (relative seat 1) for seat 0; trick index 0.
    assert np.flatnonzero(v[SEAT_START:TRICK_START]).tolist() == [NUM_CARDS * 1 + card]
    assert np.flatnonzero(v[TRICK_START:]).tolist() == [card]
    assert np.flatnonzero(v[NUM_CARDS : NUM_CARDS + NUM_SUITS]).tolist() == [trump]


@pytest.mark.parametrize("seed", range(50))
def test_encode_observation_counts_every_played_card_once_per_block(seed):
    for state in random_hand_states(seed):
        played = NUM_CARDS - sum(len(hand) for hand in state.hands)
        for seat in range(NUM_PLAYERS):
            v = encode_observation(observation(state, seat))
            assert v[SEAT_START:TRICK_START].sum() == played
            assert v[TRICK_START:].sum() == played
            per_trick = v[TRICK_START:].reshape(HAND_SIZE, NUM_CARDS).sum(axis=1)
            assert all(per_trick[: played // NUM_PLAYERS] == NUM_PLAYERS)


def test_encode_observation_gives_different_vectors_to_different_observations():
    seen = {}
    for seed in range(100):
        for state in random_hand_states(seed):
            for seat in range(NUM_PLAYERS):
                obs = observation(state, seat)
                assert seen.setdefault(encode_observation(obs).tobytes(), obs) == obs
    assert len(seen) > 10_000


def test_action_indices():
    assert (CANCEL_ACTION, NUM_ACTIONS) == (48, 49)
    actions = [trump_action(s, c) for s in range(NUM_SUITS) for c in (False, True)]
    assert actions == list(range(NUM_CARDS, CANCEL_ACTION))


@pytest.mark.parametrize("seed", range(200))
def test_action_mask_before_trump_is_the_legal_choices_and_cancel_when_allowed(seed):
    state = new_hand(deal(np.random.default_rng(seed)), seed % NUM_PLAYERS)
    mask = action_mask(state)
    assert mask.dtype == np.int8 and mask.shape == (NUM_ACTIONS,)
    expected = [trump_action(s, c) for s, c in legal_trump_choices(state)]
    expected += [CANCEL_ACTION] if can_cancel(state) else []
    assert np.flatnonzero(mask).tolist() == expected


@pytest.mark.parametrize("seed", range(50))
def test_action_mask_after_trump_is_the_legal_cards(seed):
    for state in random_hand_states(seed)[1:-1]:
        assert np.flatnonzero(action_mask(state)).tolist() == legal_plays(state)


def test_action_mask_offers_the_cricca_and_cancel_only_when_legal():
    hand = cards(["Asso", "2", "3"], "spade") + cards(["4", "5", "6", "7"], "coppe")
    hand += cards(["4", "5", "6"], "bastoni")
    rest = [c for c in range(NUM_CARDS) if c not in hand]
    mask = action_mask(new_hand([hand, rest[:10], rest[10:20], rest[20:]], 0))
    assert mask[trump_action(suit(card("3", "spade")), True)] == 1
    assert mask[trump_action(suit(card("3", "coppe")), True)] == 0
    assert mask[CANCEL_ACTION] == 0


def test_trionfo_env_passes_the_pettingzoo_api_test():
    api_test(TrionfoEnv(), num_cycles=1000, verbose_progress=False)


def run_env(env, agents):
    # Play one hand: each agent decides from the engine Observation in its info only.
    rewards = {}
    for name in env.agent_iter():
        _, reward, termination, truncation, info = env.last()
        if termination or truncation:
            rewards[name] = reward
            env.step(None)
            continue
        obs, mask = info["observation"], env.observe(name)["action_mask"]
        agent = agents[env.possible_agents.index(name)]
        if obs.trump is not None:
            env.step(agent.play_card(obs, np.flatnonzero(mask).tolist()))
        elif mask[CANCEL_ACTION] and agent.cancel_hand(obs.hand):
            env.step(CANCEL_ACTION)
        else:
            legal = [
                divmod(a - NUM_CARDS, 2) for a in np.flatnonzero(mask[NUM_CARDS:CANCEL_ACTION])
            ]
            legal = [(s, bool(c)) for s, c in legal]
            env.step(trump_action(*agent.choose_trump(obs.hand, legal)))
    return rewards


@pytest.mark.parametrize("seed", range(100))
def test_trionfo_env_plays_like_play_hand_and_rewards_the_point_margin(seed):
    agents = [CancelRuleAgent(HeuristicAgent())] * NUM_PLAYERS
    env = TrionfoEnv()
    env.reset(seed=seed, options={"chooser": seed % NUM_PLAYERS})
    hands = [list(hand) for hand in env.state.hands]
    rewards = run_env(env, agents)
    assert env.state == play_hand(hands, seed % NUM_PLAYERS, agents)
    points = hand_points(env.state)
    margin = points[0] - points[1]
    assert rewards == {
        "player_0": margin,
        "player_1": -margin,
        "player_2": margin,
        "player_3": -margin,
    }
    assert not env.agents


def test_trionfo_env_gives_zero_to_everyone_for_a_cancelled_hand():
    agents = [CancelRuleAgent(HeuristicAgent())] * NUM_PLAYERS
    env = TrionfoEnv()
    for seed in range(1000):
        env.reset(seed=seed)
        if can_cancel(env.state) and fixed_cancel(env.state.hands[env.state.chooser]):
            break
    assert run_env(env, agents) == {name: 0.0 for name in env.possible_agents}
    assert env.state.cancelled


@pytest.mark.parametrize("seed", range(20))
def test_trionfo_env_reset_deals_by_seed_and_the_holder_of_the_4_of_denari_chooses(seed):
    env = TrionfoEnv()
    env.reset(seed=seed)
    first = env.state
    env.reset(seed=seed)
    assert env.state == first
    assert env.state == new_hand(deal(np.random.default_rng(seed)), first.chooser)
    assert env.agent_selection == f"player_{first_chooser([list(h) for h in first.hands])}"


def test_trionfo_env_rejects_an_illegal_action_and_shows_the_mask_only_to_the_agent_to_act():
    env = TrionfoEnv()
    env.reset(seed=0)
    for name in env.possible_agents:
        assert env.observe(name)["action_mask"].any() == (name == env.agent_selection)
    with pytest.raises(ValueError):
        env.step(0)

"""Tests for the self-play loop."""

import numpy as np
import pytest

from trionfo.agents import QAgent, fixed_trump_choice, ranked_trump_suits
from trionfo.cards import (
    HAND_SIZE,
    NUM_CARDS,
    NUM_PLAYERS,
    NUM_STRENGTHS,
    NUM_SUITS,
    deal,
    deal_around,
)
from trionfo.encoding import PAIR_SIZE, TOTAL_THIRDS, TRUMP_CHOICE_SIZE, encode_trump_choice
from trionfo.game import (
    CRICCA_POINTS,
    chooser_margin,
    cricca_suits,
    hand_points,
    legal_trump_choices,
    new_hand,
    team_thirds,
)
from trionfo.linear import LinearQ
from trionfo.play import play_hand
from trionfo.selfplay import (
    fit,
    play_all_trumps,
    play_batch,
    redeal_margins,
    train,
    trump_dataset,
)


def seat_agents(rng, model=None):
    model = LinearQ(PAIR_SIZE) if model is None else model
    return [QAgent(model, 0.1, rng) for _ in range(NUM_PLAYERS)]


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_play_batch_pairs_each_row_with_the_return_of_its_team(seed, rounded):
    n_hands = 3
    rng = np.random.default_rng(seed)
    agents = seat_agents(rng)
    x, g, _, _ = play_batch(agents, n_hands, rng, rounded)
    assert x.shape == (NUM_CARDS * n_hands, PAIR_SIZE)
    assert x.dtype == g.dtype == np.float32
    assert all(agent.chosen == [] for agent in agents)
    # Replay the same hands from the same seed and check the block of each seat.
    rng = np.random.default_rng(seed)
    agents = seat_agents(rng)
    for i in range(n_hands):
        state = play_hand(deal(rng), i % NUM_PLAYERS, agents)
        thirds = team_thirds(state)
        # Rounded returns: the points of the score without the cricca, 11 in all.
        points = list(hand_points(state))
        if state.cricca:
            points[state.chooser % 2] -= CRICCA_POINTS
        assert sum(points) == 11
        for seat, agent in enumerate(agents):
            block = slice(i * NUM_CARDS + seat * HAND_SIZE, i * NUM_CARDS + (seat + 1) * HAND_SIZE)
            np.testing.assert_array_equal(x[block], agent.chosen)
            expected = points[seat % 2] / 11 if rounded else thirds[seat % 2] / TOTAL_THIRDS
            assert np.all(g[block] == np.float32(expected))
            agent.chosen.clear()


def test_play_batch_rejects_one_agent_on_several_seats():
    rng = np.random.default_rng(0)
    agent = QAgent(LinearQ(PAIR_SIZE), 0.1, rng)
    with pytest.raises(ValueError, match="its own QAgent"):
        play_batch([agent] * NUM_PLAYERS, 1, rng)


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("seed", range(2))
def test_train_matches_batches_played_with_the_updated_model(seed, rounded):
    n_batches, hands_per_batch, lr = 3, 2, 0.02
    model = LinearQ(PAIR_SIZE)
    rng = np.random.default_rng(seed)
    losses = train(model, n_batches, hands_per_batch, lr, 0.1, rng, rounded)
    assert losses.shape == (n_batches,)
    # Same steps written out: each batch is played with the weights left by the previous one.
    rng = np.random.default_rng(seed)
    expected = LinearQ(PAIR_SIZE)
    agents = seat_agents(rng, expected)
    for k in range(n_batches):
        x, g, _, _ = play_batch(agents, hands_per_batch, rng, rounded)
        assert losses[k] == pytest.approx(expected.update(x, g, lr))
    np.testing.assert_array_equal(model.w, expected.w)
    assert model.b == expected.b


def test_train_with_zero_step_leaves_the_model_unchanged():
    model = LinearQ(PAIR_SIZE)
    losses = train(model, 2, 2, 0.0, 0.1, np.random.default_rng(0))
    assert not model.w.any() and model.b == 0.0
    # With Q = 0 the loss is mean(G^2) / 2, and G is in [0, 1].
    assert np.all((losses > 0) & (losses <= 0.5))


def trump_agents(rng):
    card_model, trump_model = LinearQ(PAIR_SIZE), LinearQ(TRUMP_CHOICE_SIZE)
    return [
        QAgent(card_model, 0.1, rng, trump_model=trump_model, trump_epsilon=0.5)
        for _ in range(NUM_PLAYERS)
    ]


@pytest.mark.parametrize("seed", range(3))
def test_play_batch_pairs_each_trump_choice_with_the_chooser_margin(seed):
    n_hands = 5
    rng = np.random.default_rng(seed)
    agents = trump_agents(rng)
    _, _, x, g = play_batch(agents, n_hands, rng)
    assert x.shape == (n_hands, TRUMP_CHOICE_SIZE)
    assert x.dtype == g.dtype == np.float32
    assert all(agent.trump_row is None for agent in agents)
    # Replay the same hands from the same seed and check each chooser's row and margin.
    rng = np.random.default_rng(seed)
    agents = trump_agents(rng)
    for i in range(n_hands):
        state = play_hand(deal(rng), i % NUM_PLAYERS, agents)
        np.testing.assert_array_equal(x[i], agents[i % NUM_PLAYERS].trump_row)
        assert g[i] == np.float32(chooser_margin(state) / TOTAL_THIRDS)
        for agent in agents:
            agent.chosen.clear()
            agent.trump_row = None


def test_play_batch_without_trump_model_gives_no_trump_rows():
    rng = np.random.default_rng(0)
    _, _, x, g = play_batch(seat_agents(rng), 2, rng)
    assert x.shape == (0, TRUMP_CHOICE_SIZE)
    assert g.shape == (0,)


class ChooserRecorder(QAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.choices = []

    def play_card(self, obs, legal):
        if obs.chooser == 0 and len(obs.hand) == HAND_SIZE:
            self.choices.append((obs.hand, obs.trump))
        return super().play_card(obs, legal)


def chooser_records(n_hands, seed, second_share):
    rng = np.random.default_rng(seed)
    model = LinearQ(PAIR_SIZE)
    agents = [ChooserRecorder(model, 0.1, rng) for _ in range(NUM_PLAYERS)]
    play_batch(agents, n_hands, rng, second_share=second_share)
    return [choice for agent in agents for choice in agent.choices]


@pytest.mark.parametrize("second_share", [0.0, 1.0])
@pytest.mark.parametrize("seed", range(3))
def test_play_batch_with_share_zero_or_one_plays_the_rule_or_its_second_choice(seed, second_share):
    records = chooser_records(40, seed, second_share)
    assert len(records) == 40
    for hand, trump in records:
        if second_share and not cricca_suits(hand):
            assert trump == ranked_trump_suits(hand)[1]
        else:
            assert trump == fixed_trump_choice(hand)[0]


def test_play_batch_imposes_the_second_choice_on_about_the_given_share():
    records = chooser_records(100, 0, 0.5)
    second = [
        trump == ranked_trump_suits(hand)[1] for hand, trump in records if not cricca_suits(hand)
    ]
    assert np.mean(second) == pytest.approx(0.5, abs=0.2)


SUIT_DEAL = [list(range(NUM_STRENGTHS * s, NUM_STRENGTHS * (s + 1))) for s in range(NUM_SUITS)]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dealt", ["random", "one suit each"])
def test_play_all_trumps_replays_the_deal_with_each_legal_choice(seed, dealt):
    rng = np.random.default_rng(seed)
    hands = deal(rng) if dealt == "random" else SUIT_DEAL
    chooser = seed % NUM_PLAYERS
    x, g, fixed = play_all_trumps(hands, chooser, seat_agents(rng))
    start = new_hand(hands, chooser)
    legal = legal_trump_choices(start)
    assert x.shape == (len(legal), TRUMP_CHOICE_SIZE)
    assert g.dtype == np.float32
    assert legal[np.flatnonzero(fixed).item()] == fixed_trump_choice(start.hands[chooser])
    # Replay each choice from the same generator state and check its row and margin.
    rng = np.random.default_rng(seed)
    hands = deal(rng) if dealt == "random" else SUIT_DEAL
    agents = seat_agents(rng)
    for i, choice in enumerate(legal):
        state = play_hand(hands, chooser, agents, trump=choice)
        assert (state.trump, state.cricca) == choice
        np.testing.assert_array_equal(x[i], encode_trump_choice(start.hands[chooser], *choice))
        assert g[i] == np.float32(chooser_margin(state) / TOTAL_THIRDS)


@pytest.mark.parametrize("seed", range(3))
def test_redeal_margins_stack_play_all_trumps_over_redeals_of_the_other_cards(seed):
    n_redeals = 5
    chooser = seed % NUM_PLAYERS
    hand = deal(np.random.default_rng(seed))[chooser]
    agents = seat_agents(np.random.default_rng(seed + 10))
    x, g, fixed = redeal_margins(hand, chooser, agents, n_redeals, np.random.default_rng(seed))
    assert g.shape == (n_redeals, len(x))
    assert g.dtype == np.float32
    # Replay the same redeals with the same generators and check each row of margins.
    rng = np.random.default_rng(seed)
    agents = seat_agents(np.random.default_rng(seed + 10))
    for i in range(n_redeals):
        x_i, g_i, fixed_i = play_all_trumps(deal_around(hand, chooser, rng), chooser, agents)
        np.testing.assert_array_equal(x, x_i)
        np.testing.assert_array_equal(g[i], g_i)
        np.testing.assert_array_equal(fixed, fixed_i)


def test_redeal_margins_rejects_zero_redeals():
    hand = deal(np.random.default_rng(0))[0]
    with pytest.raises(ValueError, match="at least one redeal"):
        redeal_margins(hand, 0, seat_agents(np.random.default_rng(0)), 0, np.random.default_rng(0))


@pytest.mark.parametrize("seed", range(3))
def test_trump_dataset_stacks_play_all_trumps_over_the_deals(seed):
    n_deals = 6
    rng = np.random.default_rng(seed)
    x, g, deals, fixed = trump_dataset(seat_agents(rng), n_deals, rng)
    assert x.dtype == g.dtype == np.float32
    assert fixed.dtype == bool
    assert np.array_equal(np.unique(deals), np.arange(n_deals))
    assert np.all(np.diff(deals) >= 0)
    assert np.bincount(deals[fixed]).tolist() == [1] * n_deals
    # Replay the same deals from the same seed and check the block of each deal.
    rng = np.random.default_rng(seed)
    agents = seat_agents(rng)
    for i in range(n_deals):
        block = deals == i
        x_i, g_i, fixed_i = play_all_trumps(deal(rng), i % NUM_PLAYERS, agents)
        np.testing.assert_array_equal(x[block], x_i)
        np.testing.assert_array_equal(g[block], g_i)
        np.testing.assert_array_equal(fixed[block], fixed_i)


def regression_data(rng, n, size=5):
    x = rng.random((n, size), dtype=np.float32)
    g = (x @ np.arange(size, dtype=np.float32) + rng.normal(0, 0.1, n)).astype(np.float32)
    return x, g


@pytest.mark.parametrize("seed", range(3))
def test_fit_returns_the_epoch_with_the_lowest_validation_error(seed):
    rng = np.random.default_rng(seed)
    train_data, val_data = regression_data(rng, 50), regression_data(rng, 20)
    model = LinearQ(5)
    best, history = fit(model, train_data, val_data, 0.05, 8, 16, np.random.default_rng(seed))
    assert history.shape == (8, 2)
    # Replay the epochs from the same seed and check each error and the copy kept.
    shuffle_rng = np.random.default_rng(seed)
    replay = LinearQ(5)
    for epoch in range(8):
        order = shuffle_rng.permutation(50)
        for start in range(0, 50, 16):
            batch = order[start : start + 16]
            replay.update(train_data[0][batch], train_data[1][batch], 0.05)
        for column, (x, g) in enumerate((train_data, val_data)):
            assert history[epoch, column] == pytest.approx(np.mean((replay.predict(x) - g) ** 2))
        if epoch == np.argmin(history[:, 1]):
            np.testing.assert_array_equal(best.w, replay.w)
            assert best.b == replay.b
    np.testing.assert_array_equal(model.w, replay.w)
    assert best is not model


def test_fit_keeps_the_untrained_model_if_no_epoch_improves_on_it():
    rng = np.random.default_rng(0)
    train_data = regression_data(rng, 50)
    val_data = (train_data[0][:20], np.zeros(20, dtype=np.float32))
    model = LinearQ(5)
    best, _ = fit(model, train_data, val_data, 0.05, 3, 16, rng)
    assert not best.w.any() and best.b == 0.0
    assert model.w.any()


@pytest.mark.parametrize("seed", range(2))
def test_train_against_an_opponent_learns_only_from_seats_0_and_2(seed):
    n_batches, hands_per_batch, lr = 3, 2, 0.02
    opponent = LinearQ(PAIR_SIZE)
    opponent.w = np.random.default_rng(99).normal(size=PAIR_SIZE).astype(np.float32)
    frozen_w, frozen_b = opponent.w.copy(), opponent.b
    model = LinearQ(PAIR_SIZE)
    rng = np.random.default_rng(seed)
    losses = train(model, n_batches, hands_per_batch, lr, 0.1, rng, opponent=opponent)
    np.testing.assert_array_equal(opponent.w, frozen_w)
    assert opponent.b == frozen_b
    # Same steps written out: greedy opponent without rows on seats 1 and 3.
    rng = np.random.default_rng(seed)
    expected = LinearQ(PAIR_SIZE)
    agents = [
        QAgent(expected, 0.1, rng),
        QAgent(opponent, 0.0, rng, keep_rows=False),
        QAgent(expected, 0.1, rng),
        QAgent(opponent, 0.0, rng, keep_rows=False),
    ]
    for k in range(n_batches):
        x, g, _, _ = play_batch(agents, hands_per_batch, rng)
        assert x.shape == (2 * HAND_SIZE * hands_per_batch, PAIR_SIZE)
        assert losses[k] == pytest.approx(expected.update(x, g, lr))
    np.testing.assert_array_equal(model.w, expected.w)
    assert model.b == expected.b


def test_train_rejects_the_model_as_its_own_opponent():
    model = LinearQ(PAIR_SIZE)
    with pytest.raises(ValueError, match="separate frozen copy"):
        train(model, 1, 1, 0.02, 0.1, np.random.default_rng(0), opponent=model)

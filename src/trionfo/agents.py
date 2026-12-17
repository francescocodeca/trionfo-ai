"""Agent interface and fixed policies: reference opponents and defaults for unlearned decisions."""

from typing import Protocol

import numpy as np

from trionfo.cards import CARD_POINTS, NUM_PLAYERS, NUM_STRENGTHS, NUM_SUITS, strength, suit
from trionfo.encoding import encode_pairs, encode_trump_choice
from trionfo.game import ACE_STRENGTH, Observation, cricca_suits
from trionfo.knowledge import current_winner, is_master, known_voids, unseen_counts
from trionfo.rules import trick_winner

# Strength of the 3, the highest card of every suit; the 2 is just below it.
THREE_STRENGTH = 9
# Relative seats of the partner and of the next player, who plays last when the partner leads.
PARTNER = 2
NEXT = 1
# Unseen cards of the lead suit from which the next player is assumed to hold one, so that a
# master card of the partner is safe from a cut; the risk is roughly (2/3)^k.
MIN_UNSEEN_TO_LOAD = 4
# Most cards of the fixed rule's trump suit with which the cancel rule cancels a cancellable hand:
# with 3 the chooser's mean margin was -0.53 points, with 4 it was +1.01 (notebook 12).
CANCEL_MAX_TRUMPS = 3


class Agent(Protocol):
    """Interface of a player: whether to cancel, one decision for trump and one for each card.

    An agent keeps no memory of the hand in progress: each decision depends only on what it
    receives, and the observation already holds the whole history of play. It may keep state
    across hands, such as a random generator or a network.
    """

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return whether the chooser cancels the hand instead of choosing trump.

        It is asked only when cancelling is legal, before the trump choice.

        Args:
            hand: Cards held by the chooser.

        Returns:
            True to cancel the hand, False to play it.
        """
        ...

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the trump choice of the chooser.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        ...

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return the card to play.

        Args:
            obs: What the seat to move can see of the hand.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        ...


class ValueModel(Protocol):
    """Interface of a value model on encode_pairs rows, such as LinearQ or TorchQ."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the estimated return of each row.

        Args:
            x: Input rows, shape (n, PAIR_SIZE), float32.

        Returns:
            An array of shape (n,).
        """
        ...

    def update(self, x: np.ndarray, g: np.ndarray, lr: float) -> float:
        """Take one gradient step on the mean squared error over a batch.

        Args:
            x: Input rows, shape (n, PAIR_SIZE), float32.
            g: Observed returns, shape (n,), float32.
            lr: Step size.

        Returns:
            The loss on the batch before the step.
        """
        ...


class RandomAgent:
    """Agent that picks uniformly at random among the legal actions, in both phases.

    It is the weakest reference opponent: any agent that has learned something must beat it.

    Attributes:
        rng: Random generator used for every decision; it advances across hands.
    """

    def __init__(self, rng: np.random.Generator) -> None:
        """Initialize the agent.

        Args:
            rng: Random generator, created by the caller with ``np.random.default_rng(seed)``.
        """
        self.rng = rng

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return False: this agent never cancels a hand.

        Args:
            hand: Cards held by the chooser; not used.

        Returns:
            False.
        """
        return False

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return a legal trump choice picked uniformly at random.

        Args:
            hand: Cards held by the chooser; not used.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        return legal[self.rng.integers(len(legal))]

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return a legal card picked uniformly at random.

        Args:
            obs: What the seat to move can see of the hand; not used.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        return legal[self.rng.integers(len(legal))]


class FixedTrumpAgent:
    """Agent that chooses trump with the fixed rule and leaves card play to another agent.

    Giving every agent the same trump rule makes an evaluation measure card play alone.

    Attributes:
        agent: Agent that plays the cards; its own trump choice is never used.
    """

    def __init__(self, agent: Agent) -> None:
        """Initialize the wrapper.

        Args:
            agent: Agent that plays the cards.
        """
        self.agent = agent

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return False: this agent never cancels a hand.

        Args:
            hand: Cards held by the chooser; not used.

        Returns:
            False.
        """
        return False

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the trump choice of the fixed rule.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs; not used, the fixed rule always gives one.

        Returns:
            One of the pairs in ``legal``.
        """
        return fixed_trump_choice(hand)

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return the card chosen by the wrapped agent.

        Args:
            obs: What the agent can see of the hand.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        return self.agent.play_card(obs, legal)


class CancelRuleAgent:
    """Agent that cancels with the cancel rule and leaves trump and cards to another agent.

    Wrapping an agent adds cancelling to it without changing any of its other decisions, so the
    same agent can be compared with and without the cancel rule.

    Attributes:
        agent: Agent that chooses trump and plays the cards; its own cancel decision is never used.
    """

    def __init__(self, agent: Agent) -> None:
        """Initialize the wrapper.

        Args:
            agent: Agent that chooses trump and plays the cards.
        """
        self.agent = agent

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return the decision of the cancel rule.

        Args:
            hand: Cards held by the chooser.

        Returns:
            True to cancel the hand, False to play it.
        """
        return fixed_cancel(hand)

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the trump choice of the wrapped agent.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        return self.agent.choose_trump(hand, legal)

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return the card chosen by the wrapped agent.

        Args:
            obs: What the agent can see of the hand.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        return self.agent.play_card(obs, legal)


class CancelModelAgent:
    """Agent that cancels with a trump head and leaves trump and cards to another agent.

    The twin of CancelRuleAgent: swapping one wrapper for the other changes only the cancel
    decision, so the two can be compared on the same hands.

    Attributes:
        agent: Agent that chooses trump and plays the cards; its own cancel decision is never used.
        model: Value model giving the estimated margin of each encode_trump_choice row.
    """

    def __init__(self, agent: Agent, model: ValueModel) -> None:
        """Initialize the wrapper.

        Args:
            agent: Agent that chooses trump and plays the cards.
            model: Value model giving the estimated margin of each encode_trump_choice row.
        """
        self.agent = agent
        self.model = model

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return the decision of the trump head, as given by model_cancel.

        Args:
            hand: Cards held by the chooser.

        Returns:
            True to cancel the hand, False to play it.
        """
        return model_cancel(self.model, hand)

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the trump choice of the wrapped agent.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        return self.agent.choose_trump(hand, legal)

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return the card chosen by the wrapped agent.

        Args:
            obs: What the agent can see of the hand.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        return self.agent.play_card(obs, legal)


def ranked_trump_suits(hand: tuple[int, ...]) -> list[int]:
    """Return the four suits in the fixed rule's order of preference as trump, best first.

    The order ignores the cricca: more cards, then a higher sum of strengths, then the lower suit
    index. Without a cricca the first suit is the fixed rule's choice.

    Args:
        hand: Cards held by the chooser.

    Returns:
        The suit indices 0..3, from the most to the least preferred.
    """

    def preference(s: int) -> tuple[int, int, int]:
        cards = [c for c in hand if suit(c) == s]
        return len(cards), sum(strength(c) for c in cards), -s

    return sorted(range(NUM_SUITS), key=preference, reverse=True)


def fixed_trump_choice(hand: tuple[int, ...]) -> tuple[int, bool]:
    """Return the trump choice of the fixed rule, which sees only the chooser's own cards.

    With a cricca the chooser always declares it. Among the candidate suits (those with a cricca,
    or all four without one) it prefers more cards, then a higher sum of strengths, then the lower
    suit index, in the order of ``ranked_trump_suits``. It never cancels the hand.

    Args:
        hand: Cards held by the chooser.

    Returns:
        The (trump, cricca) pair, one of the legal trump choices for this hand.
    """
    ranked = ranked_trump_suits(hand)
    cricche = cricca_suits(hand)
    if cricche:
        return next(s for s in ranked if s in cricche), True
    return ranked[0], False


def fixed_cancel(hand: tuple[int, ...]) -> bool:
    """Return whether the cancel rule cancels a hand that may be cancelled.

    The rule cancels when the fixed rule's trump suit has at most CANCEL_MAX_TRUMPS cards: with
    so few trumps the chooser cannot control the tricks, and its mean margin is below 0. It sees
    only the chooser's own cards and is meant to be asked only when can_cancel allows it.

    Args:
        hand: Cards held by the chooser.

    Returns:
        True to cancel the hand, False to play it.
    """
    trump, _ = fixed_trump_choice(hand)
    return sum(suit(c) == trump for c in hand) <= CANCEL_MAX_TRUMPS


def model_cancel(model: ValueModel, hand: tuple[int, ...]) -> bool:
    """Return whether a trump head cancels a hand that may be cancelled.

    The value of playing is the head's estimate for the fixed rule's trump choice, the one the
    chooser plays; cancelling is worth 0. The highest estimate over all choices is not used: the
    maximum of noisy estimates is biased upward and would cancel too rarely. It sees only the
    chooser's own cards and is meant to be asked only when can_cancel allows it.

    Args:
        model: Value model giving the estimated margin of each encode_trump_choice row.
        hand: Cards held by the chooser.

    Returns:
        True to cancel the hand, False to play it.
    """
    row = encode_trump_choice(hand, *fixed_trump_choice(hand))
    return bool(model.predict(row[np.newaxis])[0] < 0)


def heuristic_lead(obs: Observation, legal: list[int]) -> int:
    """Return the card the heuristic agent leads when it opens a trick.

    Rules in order: lead a master Ace outside trump; with the 3 and the 2 of a suit outside trump,
    lead the 3; lead the lowest card of the shortest suit outside trump that has at most two cards
    and no points, to void it; otherwise lead the cheapest card, outside trump if possible.

    Args:
        obs: What the agent can see of the hand, with an empty current trick.
        legal: The playable cards, as returned by ``legal_plays``.

    Returns:
        One of the cards in ``legal``.
    """
    held = set(legal)
    side = [c for c in legal if suit(c) != obs.trump]
    for c in side:
        if strength(c) == ACE_STRENGTH and is_master(c, obs):
            return c
    for c in side:
        if strength(c) == THREE_STRENGTH and c - 1 in held:
            return c
    by_suit: dict[int, list[int]] = {}
    for c in side:
        by_suit.setdefault(suit(c), []).append(c)
    short = [
        cards
        for cards in by_suit.values()
        if len(cards) <= 2 and all(_points(c) == 0 for c in cards)
    ]
    if short:
        return min(short, key=len)[0]
    return min(legal, key=lambda c: _cost(c, obs.trump))


def _points(card: int) -> int:
    """Return the points of a card, in thirds of a point.

    Args:
        card: Card index in 0..39.

    Returns:
        3 for an Ace, 1 for a 3, 2 or face card, 0 otherwise.
    """
    return CARD_POINTS[strength(card)]


def _cost(card: int, trump: int) -> tuple[bool, int, int]:
    """Return a sort key from the cheapest card to give away to the most valuable one.

    Args:
        card: Card index in 0..39.
        trump: Trump suit of the hand.

    Returns:
        (is trump, points, strength): cards outside trump first, then fewer points, then lower
        strength.
    """
    return suit(card) == trump, _points(card), strength(card)


def heuristic_follow(obs: Observation, legal: list[int]) -> int:
    """Return the card the heuristic agent plays when the trick is already open.

    Rules in order: if the partner is winning, give the card with the most points when the trick
    is safe (the agent plays last, or the partner's card is master and the next player is unlikely
    to cut), the cheapest card otherwise; second to play with the Ace and the 2 or 3 of the lead
    suit, play the Ace if it wins now; win with the lowest winning card, cutting with trump only if
    the trick holds points; otherwise give the cheapest card.

    Args:
        obs: What the agent can see of the hand, with at least one card on the current trick.
        legal: The playable cards, as returned by ``legal_plays``.

    Returns:
        One of the cards in ``legal``.
    """
    trump = obs.trump
    led = suit(obs.trick[0])
    position = len(obs.trick)
    winner, winning_card = current_winner(obs)
    if winner == PARTNER:
        last = position == NUM_PLAYERS - 1
        no_cut = led == trump or (
            led not in known_voids(obs)[NEXT] and unseen_counts(obs)[led] >= MIN_UNSEEN_TO_LOAD
        )
        if last or (is_master(winning_card, obs) and no_cut):
            return max(legal, key=lambda c: (suit(c) != trump, _points(c), -strength(c)))
        return min(legal, key=lambda c: _cost(c, trump))
    ace = NUM_STRENGTHS * led + ACE_STRENGTH
    ace_second = position == 1 and led != trump and strength(obs.trick[0]) < ACE_STRENGTH
    if ace_second and ace in legal and (ace + 1 in legal or ace + 2 in legal):
        return ace
    winners = [c for c in legal if trick_winner([*obs.trick, c], trump) == position]
    in_suit = [c for c in winners if suit(c) == led]
    if in_suit:
        return min(in_suit, key=strength)
    if winners and any(_points(c) for c in obs.trick):
        return min(winners, key=strength)
    return min(legal, key=lambda c: _cost(c, trump))


class HeuristicAgent:
    """Agent that plays fixed rules written by hand: a reference opponent stronger than random.

    It chooses trump with the fixed rule, and plays cards with the lead and follow rules. It is
    deterministic and keeps no state.
    """

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return False: this agent never cancels a hand.

        Args:
            hand: Cards held by the chooser; not used.

        Returns:
            False.
        """
        return False

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the trump choice of the fixed rule.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs; not used, the fixed rule always gives one.

        Returns:
            One of the pairs in ``legal``.
        """
        return fixed_trump_choice(hand)

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return the card given by the lead rules on an empty trick, the follow rules otherwise.

        Args:
            obs: What the agent can see of the hand.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        if not obs.trick:
            return heuristic_lead(obs, legal)
        return heuristic_follow(obs, legal)


class QAgent:
    """Agent that plays the card with the highest estimated return, exploring with epsilon-greedy.

    Trump is chosen by ``trump_model`` when given, with its own exploration probability, and by
    the fixed rule otherwise. The row of every card played is kept in ``chosen``, in play order,
    and the row of the last trump choice in ``trump_row``, so that a training loop can pair them
    with the return of the hand without encoding them again; decisions never read them. In
    evaluation ``keep_rows`` is False, so the list does not grow over thousands of hands.

    Attributes:
        model: Value model giving the estimated return of each encode_pairs row.
        epsilon: Probability of playing a legal card picked uniformly at random.
        rng: Random generator for exploration and for breaking ties.
        keep_rows: Whether the rows of the cards played and of the trump choice are kept.
        trump_model: Value model giving the estimated margin of each encode_trump_choice row, or
            None for the fixed rule.
        trump_epsilon: Probability of a legal trump choice picked uniformly at random.
        chosen: Rows of the cards played so far, to be emptied by the caller.
        trump_row: Row of the last trump choice made with trump_model, None before the first.
    """

    def __init__(
        self,
        model: ValueModel,
        epsilon: float,
        rng: np.random.Generator,
        keep_rows: bool = True,
        trump_model: ValueModel | None = None,
        trump_epsilon: float = 0.0,
    ) -> None:
        """Initialize the agent.

        Args:
            model: Value model, shared with the training loop that updates it.
            epsilon: Exploration probability of card play in [0, 1]; 0 for evaluation.
            rng: Random generator, created by the caller with ``np.random.default_rng(seed)``.
            keep_rows: Whether to keep the rows of the decisions; False for evaluation.
            trump_model: Value model of the trump choices; None for the fixed rule.
            trump_epsilon: Exploration probability of the trump choice in [0, 1]; used only with
                a trump_model.
        """
        self.model = model
        self.epsilon = epsilon
        self.rng = rng
        self.keep_rows = keep_rows
        self.trump_model = trump_model
        self.trump_epsilon = trump_epsilon
        self.chosen: list[np.ndarray] = []
        self.trump_row: np.ndarray | None = None

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return False: this agent never cancels a hand.

        Args:
            hand: Cards held by the chooser; not used.

        Returns:
            False.
        """
        return False

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the fixed rule's choice, or with a trump_model an epsilon-greedy choice.

        Ties between choices with the same value are broken at random.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        if self.trump_model is None:
            return fixed_trump_choice(hand)
        x = np.stack([encode_trump_choice(hand, trump, cricca) for trump, cricca in legal])
        if self.rng.random() < self.trump_epsilon:
            i = self.rng.integers(len(legal))
        else:
            q = self.trump_model.predict(x)
            i = self.rng.choice(np.flatnonzero(q == q.max()))
        if self.keep_rows:
            self.trump_row = x[i].copy()
        return legal[i]

    def play_card(self, obs: Observation, legal: list[int]) -> int:
        """Return a random legal card with probability epsilon, else one with the highest value.

        Ties between cards with the same value are broken at random.

        Args:
            obs: What the seat to move can see of the hand, with trump chosen.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        x = encode_pairs(obs, legal)
        if self.rng.random() < self.epsilon:
            i = self.rng.integers(len(legal))
        else:
            q = self.model.predict(x)
            i = self.rng.choice(np.flatnonzero(q == q.max()))
        if self.keep_rows:
            self.chosen.append(x[i].copy())
        return legal[i]

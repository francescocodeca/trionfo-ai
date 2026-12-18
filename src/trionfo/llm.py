"""A language-model agent: text rendering of a player's observation and the calls to the model."""

import re
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from trionfo.agents import Agent
from trionfo.cards import NUM_CARDS, NUM_PLAYERS, RANK_NAMES, SUIT_NAMES, card_name
from trionfo.game import THIRDS_PER_POINT, Observation
from trionfo.knowledge import (
    current_winner,
    is_master,
    known_cards,
    known_voids,
    points_taken,
    unseen_counts,
)
from trionfo.rules import trick_winner

SEAT_NAMES = ("You", "Next opponent", "Partner", "Previous opponent")

RULES = """\
You are playing Trionfo, an Italian trick-taking card game, as one of four players.

Players and cards
- Two teams of two. Partners sit opposite each other and may not communicate.
- 40 Italian cards in four suits: denari, coppe, spade, bastoni. Each player holds 10 cards.
- Order within each suit, highest first: 3, 2, Asso, Re, Cavallo, Fante, 7, 6, 5, 4.

Trump
- Before the first trick one player (the chooser) chose a trump suit.
- If the chooser held Asso, 2 and 3 of one suit, they could declare a cricca: their team gets 3
  extra points, that suit is trump and the chooser leads the Asso to the first trick.

Play
- The chooser leads the first trick; the winner of each trick leads the next one.
- Play goes in this order: You, Next opponent, Partner, Previous opponent, then You again.
- You must play a card of the suit led if you have one. If you have none, you may play any card,
  trump included; playing a trump is never compulsory.
- The highest trump wins the trick; if no trump was played, the highest card of the suit led wins.

Points
- Asso 1 point; 3, 2, Re, Cavallo, Fante 1/3 point each; 7, 6, 5, 4 nothing.
- The team that wins the last trick gets 1 extra point.
- At the end of the hand each team's points are rounded down.
- Your goal: as many points as possible for your team in this hand, and as few as possible for
  the opponents.

Each turn you see the hand so far and the cards you may legally play. Reply with exactly one of
the legal cards, written exactly as in the list (for example: Asso di denari), and nothing else.
"""


def observation_text(obs: Observation, legal: Sequence[int]) -> str:
    """Describe in English what a player sees, for a language model choosing a card.

    Uses only the observation, so no other player's cards can appear. Seats are named relative to
    the observer, in play order: "Next opponent" plays right after "You".

    Args:
        obs: The player's observation, after trump has been chosen.
        legal: Cards the player may play now.

    Returns:
        Lines with trump and chooser, the completed tricks with each winner marked by ``*``, the
        current trick, the player's hand and the legal cards.

    Raises:
        ValueError: If trump has not been chosen yet.
    """
    if obs.trump is None:
        raise ValueError("observation_text needs an observation after trump is chosen")
    cricca = "cricca declared" if obs.cricca else "no cricca"
    chooser = SEAT_NAMES[obs.chooser]
    lines = [f"Trump: {SUIT_NAMES[obs.trump]}. Chosen by: {chooser} ({cricca}).", ""]
    if obs.past_tricks:
        lines.append("Completed tricks (in play order, winner marked with *):")
        for number, (leader, cards) in enumerate(obs.past_tricks, start=1):
            winner = trick_winner(list(cards), obs.trump)
            plays = [
                f"{SEAT_NAMES[(leader + k) % NUM_PLAYERS]}: {card_name(card)}"
                + ("*" if k == winner else "")
                for k, card in enumerate(cards)
            ]
            lines.append(f"{number}. " + " | ".join(plays))
    else:
        lines.append("Completed tricks: none.")
    lines.append("")
    if obs.trick:
        lines.append("Current trick (in play order):")
        for k, card in enumerate(obs.trick):
            lines.append(f"- {SEAT_NAMES[(obs.leader + k) % NUM_PLAYERS]}: {card_name(card)}")
    else:
        lines.append("Current trick: you lead.")
    lines.append("")
    lines.append("Your hand: " + ", ".join(card_name(card) for card in obs.hand))
    lines.append("Legal cards: " + ", ".join(card_name(card) for card in legal))
    return "\n".join(lines)


def points_text(thirds: int) -> str:
    """Write a score kept in thirds of a point as a whole number and a fraction.

    Args:
        thirds: Score in thirds of a point, at least 0.

    Returns:
        For example "0", "2/3", "4" or "3 1/3".
    """
    whole, rest = divmod(thirds, THIRDS_PER_POINT)
    if rest == 0:
        return str(whole)
    fraction = f"{rest}/{THIRDS_PER_POINT}"
    return fraction if whole == 0 else f"{whole} {fraction}"


def facts_text(obs: Observation) -> str:
    """List facts the player can deduce for certain from its observation, in English.

    Saves the language model from keeping count of the cards: points taken, who is winning the
    current trick, suits a seat has shown it lacks, cards known to be in a seat's hand (from a
    declared cricca), the player's master cards and how many cards of each suit are unseen. No
    guess about the other hands is included.

    Args:
        obs: The player's observation, after trump has been chosen.

    Returns:
        One line per fact, each starting with "- ".

    Raises:
        ValueError: If trump has not been chosen yet.
    """
    if obs.trump is None:
        raise ValueError("facts_text needs an observation after trump is chosen")
    ours, theirs = points_taken(obs)
    lines = [
        f"- Points taken so far: your team {points_text(ours)}, opponents {points_text(theirs)}."
    ]
    if obs.trick:
        seat, card = current_winner(obs)
        lines.append(f"- Winning the current trick: {SEAT_NAMES[seat]}, with {card_name(card)}.")
    voids = [
        f"{SEAT_NAMES[seat]} has no {SUIT_NAMES[s]}"
        for seat, suits in enumerate(known_voids(obs))
        if seat != 0
        for s in sorted(suits)
    ]
    lines.append("- Known missing suits: " + ("; ".join(voids) if voids else "none") + ".")
    for seat, cards in enumerate(known_cards(obs)):
        if cards:
            names = ", ".join(card_name(c) for c in sorted(cards))
            lines.append(f"- {SEAT_NAMES[seat]} still holds (shown by the cricca): {names}.")
    masters = [card_name(c) for c in obs.hand if is_master(c, obs)]
    lines.append(
        "- Your cards that no other player can beat within their suit: "
        + (", ".join(masters) if masters else "none")
        + "."
    )
    counts = ", ".join(f"{SUIT_NAMES[s]} {n}" for s, n in enumerate(unseen_counts(obs)))
    lines.append(f"- Cards not yet seen, held by the other three players: {counts}.")
    return "\n".join(lines)


def move_prompt(obs: Observation, legal: Sequence[int], facts: bool = True) -> str:
    """Build the per-move message for the language model; the rules go separately in RULES.

    Args:
        obs: The player's observation, after trump has been chosen.
        legal: Cards the player may play now.
        facts: Whether to add the certain facts of ``facts_text``.

    Returns:
        The text of ``observation_text``, followed by the facts if requested.
    """
    text = observation_text(obs, legal)
    if facts:
        text += "\n\nCertain facts:\n" + facts_text(obs)
    return text


CARD_PATTERN = re.compile(
    rf"\b({'|'.join(RANK_NAMES)}) di ({'|'.join(SUIT_NAMES)})\b", re.IGNORECASE
)
CARD_BY_NAME = {card_name(card).lower(): card for card in range(NUM_CARDS)}


def parse_card(reply: str, legal: Sequence[int]) -> int | None:
    """Read the card named in a model's reply, if it is a single legal card.

    Case and surrounding words are ignored, so "I play asso di denari." is read as Asso di denari.

    Args:
        reply: Text returned by the model.
        legal: Cards the player may play now.

    Returns:
        The card, if the reply names exactly one card and that card is legal; otherwise None.
    """
    named = {CARD_BY_NAME[match.group(0).lower()] for match in CARD_PATTERN.finditer(reply)}
    if len(named) != 1:
        return None
    card = named.pop()
    return card if card in legal else None


class LLMAgent:
    """Agent that plays the cards with a language model and leaves the rest to another agent.

    The model sees RULES and ``move_prompt`` of its own observation only. A move with a single
    legal card is played without calling the model. If the reply is not a single legal card, the
    model is asked once more; if it fails again, a random legal card is played. Every call is
    logged in ``calls``.

    Attributes:
        agent: Agent that decides whether to cancel and chooses trump.
        client: An ``openai.OpenAI`` client, or any object with the same
            ``responses.with_raw_response.create``.
        model: Model name, such as "gpt-6-luna".
        effort: Reasoning effort passed to the model, such as "none" or "low".
        facts: Whether the prompt includes the certain facts of ``facts_text``.
        rng: Generator for the random legal card after two failed replies.
        min_interval: Least number of seconds between the starts of two calls, to stay within
            the provider's limit of requests per minute.
        calls: One record per model call: move number, attempt, messages, reply, card read (or
            None), tokens, seconds and the provider's x-ratelimit headers (requests and tokens
            left in the current window).
        fallbacks: Number of moves played at random after two failed replies.
    """

    def __init__(
        self,
        agent: Agent,
        client: Any,
        model: str,
        effort: str,
        rng: np.random.Generator,
        facts: bool = True,
        min_interval: float = 0.0,
    ) -> None:
        """Initialize the agent.

        Args:
            agent: Agent that decides whether to cancel and chooses trump.
            client: An ``openai.OpenAI`` client, or any object with the same
            ``responses.with_raw_response.create``.
            model: Model name, such as "gpt-6-luna".
            effort: Reasoning effort passed to the model, such as "none" or "low".
            rng: Generator for the random legal card after two failed replies.
            facts: Whether the prompt includes the certain facts of ``facts_text``.
            min_interval: Least number of seconds between the starts of two calls.
        """
        self.agent = agent
        self.client = client
        self.model = model
        self.effort = effort
        self.rng = rng
        self.facts = facts
        self.min_interval = min_interval
        self.calls: list[dict[str, Any]] = []
        self.fallbacks = 0
        self._moves = 0
        self._last_start = -float("inf")

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return the cancel decision of the wrapped agent.

        Args:
            hand: Cards held by the chooser.

        Returns:
            True to cancel the hand, False to play it.
        """
        return self.agent.cancel_hand(hand)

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
        """Return the card chosen by the model, asking twice at most.

        Args:
            obs: What the seat to move can see of the hand.
            legal: The playable cards, as returned by ``legal_plays``.

        Returns:
            One of the cards in ``legal``.
        """
        if len(legal) == 1:
            return legal[0]
        self._moves += 1
        messages = [{"role": "user", "content": move_prompt(obs, legal, self.facts)}]
        for attempt in (1, 2):
            reply = self._call(messages, attempt)
            card = parse_card(reply, legal)
            if card is not None:
                return card
            names = ", ".join(card_name(c) for c in legal)
            retry = f"That is not one of your legal cards. Reply with exactly one of: {names}."
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": retry},
            ]
        self.fallbacks += 1
        return legal[int(self.rng.integers(len(legal)))]

    def _call(self, messages: list[dict[str, str]], attempt: int) -> str:
        """Send the messages to the model, log the call and return the reply text.

        Args:
            messages: The conversation of this move so far.
            attempt: 1 for the first request of the move, 2 for the retry.

        Returns:
            The text of the reply.
        """
        wait = self._last_start + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_start = time.monotonic()
        start = time.perf_counter()
        raw = self.client.responses.with_raw_response.create(
            model=self.model,
            instructions=RULES,
            input=messages,
            reasoning={"effort": self.effort},
        )
        seconds = time.perf_counter() - start
        response = raw.parse()
        usage = response.usage
        reply = response.output_text
        self.calls.append(
            {
                "move": self._moves,
                "attempt": attempt,
                "messages": [dict(m) for m in messages],
                "reply": reply,
                "card": parse_card(reply, CARD_BY_NAME.values()),
                "input_tokens": usage.input_tokens,
                "cached_tokens": usage.input_tokens_details.cached_tokens,
                "output_tokens": usage.output_tokens,
                "reasoning_tokens": usage.output_tokens_details.reasoning_tokens,
                "seconds": seconds,
                "rate_limits": {
                    name: value
                    for name, value in raw.headers.items()
                    if name.lower().startswith("x-ratelimit")
                },
            }
        )
        return reply

"""A language-model agent: text rendering of a player's observation and the calls to the model."""

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from trionfo.agents import Agent
from trionfo.cards import (
    CARD_POINTS,
    NUM_CARDS,
    NUM_PLAYERS,
    NUM_SUITS,
    RANK_NAMES,
    SUIT_NAMES,
    card_name,
    strength,
    suit,
)
from trionfo.game import (
    CANCEL_MAX_THIRDS,
    LAST_TRICK_THIRDS,
    THIRDS_PER_POINT,
    HandState,
    Observation,
    hand_points,
    legal_plays,
    play,
    to_move,
)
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
# Names of seats 0-3 in a finished hand, read by no player in particular.
TABLE_SEATS = ("North", "East", "South", "West")
TABLE_TEAMS = ("North/South", "East/West")

# Parts of the rules shared by the card play (RULES), the choice of trump (CHOICE_RULES) and the
# review of finished hands (REVIEW_RULES).
_INTRO_AND_CARDS = """\
You are playing Trionfo, an Italian trick-taking card game, as one of four players.

Players and cards
- Two teams of two. Partners sit opposite each other and may not communicate.
- 40 Italian cards in four suits: denari, coppe, spade, bastoni. Each player holds 10 cards.
- Order within each suit, highest first: 3, 2, Asso, Re, Cavallo, Fante, 7, 6, 5, 4.

"""

_PLAY_AND_POINTS = """\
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

"""

_TRUMP = """\
Trump
- Before the first trick one player (the chooser) chose a trump suit.
- If the chooser held Asso, 2 and 3 of one suit, they could declare a cricca: their team gets 3
  extra points, that suit is trump and the chooser leads the Asso to the first trick.

"""

RULES = (
    _INTRO_AND_CARDS
    + _TRUMP
    + _PLAY_AND_POINTS
    + """\
Each turn you see the hand so far and the cards you may legally play. Reply with exactly one of
the legal cards, written exactly as in the list (for example: Asso di denari), and nothing else.
"""
)


def _plays_text(leader: int, cards: Sequence[int], trump: int, names: Sequence[str]) -> str:
    """Write a complete trick on one line, in play order, with the winner marked by ``*``.

    Args:
        leader: Seat that led the trick.
        cards: The four cards, in play order.
        trump: The trump suit.
        names: Names of the four seats.

    Returns:
        For example "West: 3 di coppe* | North: 4 di coppe | ...".
    """
    winner = trick_winner(list(cards), trump)
    return " | ".join(
        f"{names[(leader + k) % NUM_PLAYERS]}: {card_name(card)}" + ("*" if k == winner else "")
        for k, card in enumerate(cards)
    )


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
            lines.append(f"{number}. " + _plays_text(leader, cards, obs.trump, SEAT_NAMES))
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


def finished_hand_text(state: HandState, choices: bool = False) -> str:
    """Describe a finished hand with all the cards face up, for a model reviewing it.

    Shows every player's cards, so it is only for hands already over: a player still in the hand
    must get ``observation_text`` instead. Seats have fixed names (North and South against East
    and West) because the reader is none of the players.

    Args:
        state: State at the end of the hand, with all ten tricks played.
        choices: Whether to write each card on its own line, with the other cards that seat could
            legally play, instead of a trick per line.

    Returns:
        Lines with trump and chooser, the four starting hands, the ten tricks with the winner
        marked by ``*`` and the points each one gave, and the final points of each team.

    Raises:
        ValueError: If the hand is not over, or was cancelled.
    """
    if len(state.past_tricks) < NUM_CARDS // NUM_PLAYERS:
        raise ValueError("finished_hand_text needs a hand with all ten tricks played")
    cricca = "cricca declared" if state.cricca else "no cricca"
    lines = [
        f"Trump: {SUIT_NAMES[state.trump]}. Chosen by: {TABLE_SEATS[state.chooser]} ({cricca}).",
        "",
        "Starting hands:",
    ]
    hands: list[list[int]] = [[] for _ in range(NUM_PLAYERS)]
    for leader, cards in state.past_tricks:
        for k, card in enumerate(cards):
            hands[(leader + k) % NUM_PLAYERS].append(card)
    for name, hand in zip(TABLE_SEATS, hands, strict=True):
        lines.append(f"- {name}: " + ", ".join(card_name(c) for c in sorted(hand, reverse=True)))
    lines += ["", "Tricks (in play order, winner marked with *):"]
    turns = states_to_move(state) if choices else []
    for number, (leader, cards) in enumerate(state.past_tricks, start=1):
        winner = (leader + trick_winner(list(cards), state.trump)) % NUM_PLAYERS
        thirds = sum(CARD_POINTS[strength(c)] for c in cards)
        last = number == len(state.past_tricks)
        if last:
            thirds += LAST_TRICK_THIRDS
        gain = f"{TABLE_TEAMS[winner % 2]} +{points_text(thirds)}"
        gain += " (last trick included)" if last else ""
        if not choices:
            plays = _plays_text(leader, cards, state.trump, TABLE_SEATS)
            lines.append(f"{number}. {plays} -> {gain}")
            continue
        lines.append(f"Trick {number} -> {gain}")
        for turn, card in zip(turns[4 * number - 4 : 4 * number], cards, strict=True):
            seat = to_move(turn)
            others = ", ".join(card_name(c) for c in legal_plays(turn) if c != card)
            lines.append(
                f"- {TABLE_SEATS[seat]}: {card_name(card)}{'*' if seat == winner else ''} "
                + (f"(could play: {others})" if others else "(no other legal card)")
            )
    points = hand_points(state)
    result = ", ".join(f"{t} {p}" for t, p in zip(TABLE_TEAMS, points, strict=True))
    bonus = ", cricca included" if state.cricca else ""
    lines += ["", f"Final points (rounded down{bonus}): {result}."]
    return "\n".join(lines)


_CHOOSING = f"""\
Choosing trump
- You are the chooser of this hand. You have seen your own 10 cards and nothing else.
- You choose the trump suit, then you lead the first trick.
- If you hold Asso, 2 and 3 of one suit, you may declare a cricca: your team gets 3 extra points,
  that suit is trump and you must lead its Asso to the first trick. Declaring is optional.
- If your 10 cards are worth {points_text(CANCEL_MAX_THIRDS)} points or less, you may cancel the
  hand instead of choosing trump: the cards are dealt again and the cancelled hand is worth 0
  points to both teams.

"""

CHOICE_RULES = (
    _INTRO_AND_CARDS
    + _CHOOSING
    + _PLAY_AND_POINTS
    + """\
You will be asked one question about this hand. Reply exactly as the question asks, and nothing
else.
"""
)


# The lessons are sent again with every card to play, so their length is paid thousands of times.
MAX_LESSONS, MAX_LESSON_WORDS = 10, 40

# No strategic hint or example lesson here: the lessons must come from the hands alone.
REVIEW_RULES = (
    _INTRO_AND_CARDS
    + _TRUMP
    + _PLAY_AND_POINTS
    + f"""\
Reviewing finished hands
- You are not playing now. You will read finished hands with all the cards face up. You played
  all four seats, and at each turn you saw only that seat's cards and the cards already played.
- Look for card choices that cost or gained points, and write lessons to play the cards better in
  future hands with different cards. Trump is chosen by someone else: do not write about it.
- The result of one hand depends a lot on luck. Prefer what you see in several hands, and judge a
  choice by what the player could know at that moment, not by the hidden cards.
- A lesson must be usable by a player who sees only their own cards and the cards already played.
  Call the players you, partner and opponents, and do not mention single hands or seats.
- Each lesson is one sentence of at most {MAX_LESSON_WORDS} words that says in which situation it
  applies and what to do.
- If you already have lessons, check them against the new hands: keep, correct, merge or remove
  them, and add new ones.

Reply with the complete new list, at most {MAX_LESSONS} lessons, the most useful first, one per
line, numbered 1., 2., 3. and so on, and nothing else.
"""
)


# Sent in place of the hands to the control.
NO_HANDS = "There are no hands to read: write the lessons from the rules alone."


def review_prompt(states: Sequence[HandState], lessons: Sequence[str] = ()) -> str:
    """Build the request to write lessons from finished hands; the rules go in REVIEW_RULES.

    Args:
        states: Finished hands, none cancelled. Without any, the model is asked to write lessons
            from the rules alone: the control that shows what it knew before reading hands.
        lessons: The lessons written so far, in order; empty the first time.

    Returns:
        The current lessons, numbered, followed by the text of each hand.

    Raises:
        ValueError: If one of the hands is not over or was cancelled.
    """
    lines = [f"{k}. {lesson}" for k, lesson in enumerate(lessons, start=1)] or ["none"]
    parts = ["Your current lessons:\n" + "\n".join(lines)]
    if not states:
        parts.append(NO_HANDS)
    for number, state in enumerate(states, start=1):
        parts.append(f"=== Hand {number} of {len(states)} ===\n{finished_hand_text(state)}")
    return "\n\n".join(parts)


LESSON_PATTERN = re.compile(r"(\d+)\.\s+(\S.*)")
# A lesson about one seat or one hand is of no use in another hand.
SPECIFIC_PATTERN = re.compile(rf"\b(?:{'|'.join(TABLE_SEATS)}|[Hh]ands? \d+)\b")


def parse_lessons(reply: str) -> list[str]:
    """Read the numbered lessons in a model's reply, refusing the whole reply if one is wrong.

    Args:
        reply: Text returned by the model for ``review_prompt``.

    Returns:
        The lessons in order, without their numbers.

    Raises:
        ValueError: If the reply is not a list numbered from 1 with one lesson per line, has no
            lessons or more than MAX_LESSONS, or a lesson is longer than MAX_LESSON_WORDS words
            or names a seat or a single hand. The message says what is wrong, so that it can be
            sent back to the model.
    """
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    if not 1 <= len(lines) <= MAX_LESSONS:
        raise ValueError(f"write from 1 to {MAX_LESSONS} lessons, one per line; got {len(lines)}")
    lessons = []
    for number, line in enumerate(lines, start=1):
        match = LESSON_PATTERN.fullmatch(line)
        if match is None or int(match.group(1)) != number:
            raise ValueError(f'line {number} must be a lesson starting with "{number}. "')
        lesson = match.group(2)
        words = len(lesson.split())
        if words > MAX_LESSON_WORDS:
            raise ValueError(f"lesson {number} has {words} words, the limit is {MAX_LESSON_WORDS}")
        if found := SPECIFIC_PATTERN.search(lesson):
            raise ValueError(
                f'lesson {number} mentions "{found.group(0)}": do not name seats or single hands'
            )
        lessons.append(lesson)
    return lessons


MAX_MISTAKES = 3

MISTAKE_FORM = "Trick NUMBER | Seat | CARD PLAYED | BETTER CARD | reason"

MISTAKE_RULES = (
    _INTRO_AND_CARDS
    + _TRUMP
    + _PLAY_AND_POINTS
    + f"""\
Reviewing one finished hand
- You are not playing now. You will read one finished hand with all the cards face up. You played
  all four seats, and at each turn you saw only that seat's cards and the cards already played.
- Go through the hand trick by trick and find the card choices that were mistakes: another legal
  card was better given what that seat could know at that moment. A choice that was reasonable but
  went badly because of the hidden cards is not a mistake.
- Write the {MAX_MISTAKES} mistakes that mattered most, or fewer if there are fewer, one per line:
{MISTAKE_FORM}
- Next to each card you find the other legal cards: the better card must be one of them, and a
  play with no other legal card cannot be a mistake.
- The reason is one sentence of at most {MAX_LESSON_WORDS} words: what the seat knew, and why the
  other card was better.

Reply with these lines only, or with the single word none if you find no mistake.
"""
)

# The words played and better may be there or not: the order of the columns implies them.
MISTAKE_PATTERN = re.compile(
    rf"Trick (\d+) \| ({'|'.join(TABLE_SEATS)}) \| "
    r"(?:played )?([^|]+) \| (?:better )?([^|]+) \| (\S.*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Mistake:
    """A card choice of a finished hand that the model judges wrong.

    Attributes:
        trick: Number of the trick, from 1 to 10.
        seat: Seat that played, 0..3.
        played: The card it played.
        better: The legal card it should have played.
        reason: Why, in the model's words.
    """

    trick: int
    seat: int
    played: int
    better: int
    reason: str


def states_to_move(state: HandState) -> list[HandState]:
    """Replay a finished hand and return the state before each of its 40 cards.

    Args:
        state: State at the end of the hand, with all ten tricks played.

    Returns:
        The states in play order; the seat to move in each is ``to_move``.
    """
    hands: list[list[int]] = [[] for _ in range(NUM_PLAYERS)]
    cards = []
    for leader, trick in state.past_tricks:
        for k, card in enumerate(trick):
            hands[(leader + k) % NUM_PLAYERS].append(card)
            cards.append(card)
    current = HandState(
        hands=tuple(tuple(sorted(hand)) for hand in hands),
        chooser=state.chooser,
        trump=state.trump,
        cricca=state.cricca,
        leader=state.chooser,
        trick=(),
        past_tricks=(),
        cancelled=False,
    )
    states = []
    for card in cards:
        states.append(current)
        current = play(current, card)
    return states


def parse_mistakes(reply: str, state: HandState) -> list[Mistake]:
    """Read the mistakes in a model's reply and check them against the hand.

    Args:
        reply: Text returned by the model for MISTAKE_RULES and the text of the hand.
        state: The finished hand it read.

    Returns:
        The mistakes in the order written; empty if the reply is "none".

    Raises:
        ValueError: If a line has the wrong form or a reason longer than MAX_LESSON_WORDS words,
            if there are more than MAX_MISTAKES, or if the seat did not play that card in that
            trick or could not legally play the other one. The message says what is wrong.
    """
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    if [line.lower().rstrip(".") for line in lines] == ["none"]:
        return []
    if not 1 <= len(lines) <= MAX_MISTAKES:
        raise ValueError(f"write at most {MAX_MISTAKES} lines, or none; got {len(lines)}")
    turns = {(len(s.past_tricks) + 1, to_move(s)): s for s in states_to_move(state)}
    mistakes = []
    for number, line in enumerate(lines, start=1):
        match = MISTAKE_PATTERN.fullmatch(line)
        if match is None:
            raise ValueError(f"line {number} must be: {MISTAKE_FORM}")
        trick, seat = int(match.group(1)), TABLE_SEATS.index(match.group(2).capitalize())
        if (trick, seat) not in turns:
            raise ValueError(f"line {number}: there is no trick {trick}")
        turn = turns[trick, seat]
        leader, cards = state.past_tricks[trick - 1]
        played = cards[(seat - leader) % NUM_PLAYERS]
        if CARD_BY_NAME.get(match.group(3).lower()) != played:
            raise ValueError(
                f"line {number}: in trick {trick} {TABLE_SEATS[seat]} played {card_name(played)}"
            )
        others = [card for card in legal_plays(turn) if card != played]
        better = CARD_BY_NAME.get(match.group(4).lower())
        if better not in others:
            names = ", ".join(card_name(card) for card in others) or "none"
            raise ValueError(
                f"line {number}: the other legal cards of {TABLE_SEATS[seat]} in trick {trick} "
                f"were: {names}"
            )
        reason = match.group(5)
        if len(reason.split()) > MAX_LESSON_WORDS:
            raise ValueError(f"line {number}: the reason has more than {MAX_LESSON_WORDS} words")
        mistakes.append(Mistake(trick, seat, played, better, reason))
    return mistakes


# As in REVIEW_RULES, no strategic hint: only how to go from the list to the lessons.
MISTAKES_REVIEW_RULES = (
    _INTRO_AND_CARDS
    + _TRUMP
    + _PLAY_AND_POINTS
    + f"""\
From mistakes to lessons
- You are not playing now. You played some hands, then read each one again and listed the card
  choices you judged wrong. You will read that list: what was on the table when you had to play,
  the card you played, the card you now think was better, and why.
- Some of these judgements may be wrong. Look for mistakes of the same kind made in several
  hands: they are the ones to correct.
- Write lessons that would have avoided them, for future hands with different cards. Every lesson
  must come from the list: leave out general advice that the list does not support.
- Describe the situation precisely enough to recognise it at the table, seeing only your own
  cards and the cards already played, and say what to do in it.
- Call the players you, partner and opponents, and do not mention single hands or seats.
- Each lesson is one sentence of at most {MAX_LESSON_WORDS} words.
- If you already have lessons, check them against the list: keep, correct, merge or remove them,
  and add new ones.

Reply with the complete new list, at most {MAX_LESSONS} lessons, the most useful first, one per
line, numbered 1., 2., 3. and so on, and nothing else.
"""
)


def mistake_text(state: HandState, mistake: Mistake) -> str:
    """Describe one mistake with what was on the table, from the side of who made it.

    Args:
        state: The finished hand.
        mistake: One of its mistakes, from ``parse_mistakes``.

    Returns:
        One line with trump, trick number, the cards already on the table, the card played, the
        better one and the reason.
    """
    leader, cards = state.past_tricks[mistake.trick - 1]
    before = [
        f"{SEAT_NAMES[(leader + k - mistake.seat) % NUM_PLAYERS]}: {card_name(card)}"
        for k, card in enumerate(cards[: (mistake.seat - leader) % NUM_PLAYERS])
    ]
    table = f"On the table: {', '.join(before)}." if before else "You led."
    return (
        f"Trump {SUIT_NAMES[state.trump]}, trick {mistake.trick}. {table} "
        f"You played {card_name(mistake.played)}, better {card_name(mistake.better)}. "
        f"{mistake.reason}"
    )


def mistakes_review_prompt(
    reviews: Sequence[tuple[HandState, Sequence[Mistake]]], lessons: Sequence[str] = ()
) -> str:
    """Build the request to write lessons from the mistakes of several hands.

    The rules go separately in MISTAKES_REVIEW_RULES.

    Args:
        reviews: Each finished hand with its mistakes; a hand may have none.
        lessons: The lessons written so far, in order; empty the first time.

    Returns:
        The current lessons, numbered, followed by the mistakes grouped by hand.

    Raises:
        ValueError: If no hand has a mistake.
    """
    if not any(mistakes for _, mistakes in reviews):
        raise ValueError("mistakes_review_prompt needs at least one mistake")
    lines = [f"{k}. {lesson}" for k, lesson in enumerate(lessons, start=1)] or ["none"]
    parts = ["Your current lessons:\n" + "\n".join(lines), "Your mistakes:"]
    for number, (state, mistakes) in enumerate(reviews, start=1):
        if mistakes:
            texts = [f"- {mistake_text(state, mistake)}" for mistake in mistakes]
            parts.append(f"Hand {number}\n" + "\n".join(texts))
    return "\n\n".join(parts)


def rules_with_lessons(rules: str, lessons: Sequence[str] = ()) -> str:
    """Build the instructions sent with every question of one kind: the rules, then the lessons.

    The text is the same for every question of a run, and what changes (the hand) goes in the
    message after it, so the provider can serve the common part from its cache.

    Args:
        rules: RULES for the cards, CHOICE_RULES for cancelling and trump.
        lessons: Lessons from ``parse_lessons``, in order.

    Returns:
        The rules, followed by the numbered lessons if there are any.
    """
    if not lessons:
        return rules
    lines = "\n".join(f"{k}. {lesson}" for k, lesson in enumerate(lessons, start=1))
    return (
        rules
        + "\nLessons you wrote after reviewing hands you played (use them when they apply):\n"
        + lines
        + "\n"
    )


def hand_text(hand: Sequence[int]) -> str:
    """Describe the chooser's ten cards by suit, for a language model choosing trump.

    Args:
        hand: The chooser's cards.

    Returns:
        One line per suit with the number of cards and their ranks, highest first, then the
        points of the cards.
    """
    lines = ["Your hand, by suit (highest first):"]
    for s in range(NUM_SUITS):
        ranks = [RANK_NAMES[strength(c)] for c in sorted(hand, reverse=True) if suit(c) == s]
        lines.append(f"- {SUIT_NAMES[s]} ({len(ranks)}): " + (", ".join(ranks) or "none"))
    thirds = sum(CARD_POINTS[strength(c)] for c in hand)
    lines.append(f"Points in your cards: {points_text(thirds)}.")
    return "\n".join(lines)


def choice_name(choice: tuple[int, bool]) -> str:
    """Name a trump choice as the language model must write it.

    Args:
        choice: A (trump, cricca) pair, as in ``legal_trump_choices``.

    Returns:
        The suit name, followed by " with cricca" if the cricca is declared.
    """
    trump, cricca = choice
    return SUIT_NAMES[trump] + (" with cricca" if cricca else "")


def trump_prompt(hand: Sequence[int], legal: Sequence[tuple[int, bool]]) -> str:
    """Build the question on the trump choice; the rules go separately in CHOICE_RULES.

    Args:
        hand: The chooser's cards.
        legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

    Returns:
        The text of ``hand_text`` followed by the legal choices and how to reply.
    """
    choices = ", ".join(choice_name(choice) for choice in legal)
    return (
        hand_text(hand)
        + f"\n\nChoose the trump suit. Choices: {choices}.\n"
        + "Reply with exactly one of the choices, written as in the list, and nothing else."
    )


def two_trumps_prompt(hand: Sequence[int], legal: Sequence[tuple[int, bool]]) -> str:
    """Build the question on the two best trump choices, to compare them later.

    Args:
        hand: The chooser's cards.
        legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

    Returns:
        The text of ``hand_text`` followed by the legal choices and how to reply.
    """
    choices = ", ".join(choice_name(choice) for choice in legal)
    return (
        hand_text(hand)
        + f"\n\nWhich two choices of trump are the best? Choices: {choices}.\n"
        + "Reply with two choices of different suits, the best first, written as in the list and "
        + "separated by a comma, and nothing else."
    )


def cancel_prompt(hand: Sequence[int]) -> str:
    """Build the question on cancelling a hand; the rules go separately in CHOICE_RULES.

    Args:
        hand: The chooser's cards, worth at most CANCEL_MAX_THIRDS thirds of a point.

    Returns:
        The text of ``hand_text`` followed by the question and how to reply.
    """
    return (
        hand_text(hand)
        + "\n\nYou may cancel this hand, worth 0 points to both teams, or play it and then "
        + "choose trump.\nReply with exactly one word, cancel or play, and nothing else."
    )


# As in REVIEW_RULES, no hint on which hands to cancel: not even on what to look at in the cards.
CANCEL_REVIEW_RULES = (
    _INTRO_AND_CARDS
    + _CHOOSING
    + _PLAY_AND_POINTS
    + f"""\
Learning when to cancel
- You are not playing now. You will read hands that you, as the chooser, could have cancelled. You
  were asked whether to cancel, but every hand was then played whatever you answered, with you in
  all four seats and trump chosen by someone else.
- For each hand you see the chooser's 10 cards, your answer, the trump played and the result: the
  points of the chooser's team minus those of the other team, before rounding down.
- Write lessons to decide, in future hands with different cards, whether to cancel or to play. A
  hand is worth playing if on average its result would be above 0, the value of cancelling.
- The result of one hand depends a lot on luck: compare groups of similar hands, not single ones.
  Your answers may have been wrong: judge them by the results.
- A lesson must be usable by a chooser who sees only their own 10 cards, before trump is chosen.
  Do not write about how to choose trump or play the cards, and do not mention single hands.
- Each lesson is one sentence of at most {MAX_LESSON_WORDS} words that says which hands it is about
  and whether to cancel or play them.

Reply with at most {MAX_LESSONS} lessons, the most useful first, one per line, numbered 1., 2., 3.
and so on, and nothing else.
"""
)


@dataclass(frozen=True)
class CancellableHand:
    """A hand its chooser could have cancelled, played anyway to see how it went.

    Attributes:
        hand: The chooser's ten cards.
        would_cancel: Whether the model, asked before the play, wanted to cancel.
        trump: The suit played as trump.
        margin: Points of the chooser's team minus the other team's, in thirds of a point.
    """

    hand: tuple[int, ...]
    would_cancel: bool
    trump: int
    margin: int


def cancel_experience_text(played: Sequence[CancellableHand]) -> str:
    """Describe hands that could be cancelled, for a language model learning when to cancel.

    Each hand shows only what the chooser knew, then the trump played and the result: no card of
    the other players. The averages are computed here because language models are poor at sums,
    and only by the model's own answer: any other grouping would be a hint.

    Args:
        played: The hands. Without any, the model is asked to write lessons from the rules alone:
            the control that shows what it knew before reading hands.

    Returns:
        The average results, then one block per hand.
    """
    if not played:
        return NO_HANDS
    groups = (
        ("all hands", played),
        ("hands you wanted to cancel", [h for h in played if h.would_cancel]),
        ("hands you wanted to play", [h for h in played if not h.would_cancel]),
    )
    parts = ["Average result (cancelling is worth 0):"]
    for label, group in groups:
        if group:
            mean = sum(h.margin for h in group) / len(group) / THIRDS_PER_POINT
            parts[0] += f"\n- {label} ({len(group)}): {mean:+.2f}"
    for number, h in enumerate(played, start=1):
        parts.append(
            f"=== Hand {number} of {len(played)} ===\n{hand_text(h.hand)}\n"
            f"Your answer: {'cancel' if h.would_cancel else 'play'}. "
            f"Trump played: {SUIT_NAMES[h.trump]}. "
            f"Result: {h.margin / THIRDS_PER_POINT:+.2f}."
        )
    return "\n\n".join(parts)


# As in CANCEL_REVIEW_RULES, no hint on what to look at in the cards. The same text is sent with
# and without results, so that the results are the only difference between the two.
TRUMP_REVIEW_RULES = (
    _INTRO_AND_CARDS
    + _CHOOSING
    + _PLAY_AND_POINTS
    + f"""\
Learning to choose trump
- You are not playing now. You will read hands in which you were the chooser and were asked for
  your two best choices of trump, the best first.
- For each hand you see the chooser's 10 cards and your two choices. If the hand was played, you
  also see a result for each choice: the same deal was played once with each, with you in all four
  seats. The result is the points of the chooser's team minus those of the other team, before
  rounding down, with the points of a declared cricca included.
- Write lessons to choose, in future hands with different cards, the trump that gives the chooser's
  team the best result on average.
- If there are results, remember that one result depends a lot on luck: compare groups of similar
  hands, not single ones. Your first choice may have been the wrong one.
- A lesson must be usable by a chooser who sees only their own 10 cards. Do not write about whether
  to cancel or how to play the cards, and do not mention single hands.
- Each lesson is one sentence of at most {MAX_LESSON_WORDS} words that says in which hands it
  applies and which suit to choose.

Reply with at most {MAX_LESSONS} lessons, the most useful first, one per line, numbered 1., 2., 3.
and so on, and nothing else.
"""
)


@dataclass(frozen=True)
class TwoTrumpsHand:
    """A chooser's hand with the model's two best trump choices, and how each one went.

    Attributes:
        hand: The chooser's ten cards.
        choices: The first and second (trump, cricca) choice of ``LLMAgent.best_two_trumps``.
        margins: Points of the chooser's team minus the other team's when the same deal is played
            with the first and with the second choice, in thirds of a point and with the cricca
            included; None if the hand was not played.
    """

    hand: tuple[int, ...]
    choices: tuple[tuple[int, bool], tuple[int, bool]]
    margins: tuple[int, int] | None = None


def trump_experience_text(seen: Sequence[TwoTrumpsHand]) -> str:
    """Describe hands with two trump choices, for a language model learning to choose trump.

    Each hand shows only what the chooser knew, its two choices and, if the hand was played, the
    two results: no card of the other players. The averages are only by first and second choice:
    any other grouping, such as by length of the suit, would be a hint.

    Args:
        seen: The hands, all with results or all without. Without results it is the control: the
            same hands and choices, but nothing to learn from how they went.

    Returns:
        The average results, if there are any, then one block per hand.

    Raises:
        ValueError: If there are no hands, or only some of them have results.
    """
    margins = [h.margins for h in seen if h.margins is not None]
    if not seen or len(margins) not in (0, len(seen)):
        raise ValueError("trump_experience_text needs hands all with results or all without")
    parts = []
    if margins:
        first, second = (sum(m) / len(m) / THIRDS_PER_POINT for m in zip(*margins, strict=True))
        parts.append(
            f"Average result over {len(seen)} hands:\n"
            f"- your first choice: {first:+.2f}\n- your second choice: {second:+.2f}"
        )
    for number, h in enumerate(seen, start=1):
        lines = [f"=== Hand {number} of {len(seen)} ===", hand_text(h.hand)]
        for k, label in enumerate(("first", "second")):
            line = f"Your {label} choice: {choice_name(h.choices[k])}."
            if h.margins is not None:
                line += f" Result: {h.margins[k] / THIRDS_PER_POINT:+.2f}."
            lines.append(line)
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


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


CHOICE_PATTERN = re.compile(rf"\b({'|'.join(SUIT_NAMES)})( with cricca)?\b", re.IGNORECASE)
CANCEL_PATTERN = re.compile(r"\b(cancel|play)\b", re.IGNORECASE)


def parse_choice(reply: str, legal: Sequence[tuple[int, bool]]) -> tuple[int, bool] | None:
    """Read the trump choice named in a model's reply, if it is a single legal choice.

    Case and surrounding words are ignored, as in ``parse_card``: "Spade with cricca." is read as
    (spade, cricca declared).

    Args:
        reply: Text returned by the model.
        legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

    Returns:
        The (trump, cricca) pair, if the reply names exactly one choice and it is legal;
        otherwise None.
    """
    named = {
        (SUIT_NAMES.index(match.group(1).lower()), match.group(2) is not None)
        for match in CHOICE_PATTERN.finditer(reply)
    }
    if len(named) != 1:
        return None
    choice = named.pop()
    return choice if choice in legal else None


def parse_two_choices(
    reply: str, legal: Sequence[tuple[int, bool]]
) -> tuple[tuple[int, bool], tuple[int, bool]] | None:
    """Read the two trump choices named in a model's reply, in order.

    Args:
        reply: Text returned by the model for ``two_trumps_prompt``.
        legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

    Returns:
        The first and second choice, if the reply names exactly two, both legal and of different
        suits; otherwise None.
    """
    named = [
        (SUIT_NAMES.index(match.group(1).lower()), match.group(2) is not None)
        for match in CHOICE_PATTERN.finditer(reply)
    ]
    if len(named) != 2 or named[0][0] == named[1][0] or not set(named) <= set(legal):
        return None
    return named[0], named[1]


def parse_cancel(reply: str) -> bool | None:
    """Read a model's answer to the cancel question.

    Args:
        reply: Text returned by the model.

    Returns:
        True for "cancel", False for "play", None if the reply contains neither word or both.
    """
    named = {match.group(1).lower() for match in CANCEL_PATTERN.finditer(reply)}
    if len(named) != 1:
        return None
    return named.pop() == "cancel"


class LLMAgent:
    """Agent that plays the cards with a language model, and optionally chooses trump with it.

    For the cards the model sees RULES, its lessons if any, and ``move_prompt`` of its own
    observation only; for trump and cancelling, CHOICE_RULES and its own ten cards only, with its
    lessons on that decision, if any. A move with a single legal
    card is played without calling the model. If a reply is not a single legal option, the model
    is asked once more; if it fails again, a random legal option is taken.
    Every call is logged in ``calls``.

    Attributes:
        agent: Agent that decides whether to cancel and chooses trump, or None to let the model
            decide.
        client: An ``openai.OpenAI`` client, or any object with the same
            ``responses.with_raw_response.create``.
        model: Model name, such as "gpt-6-luna".
        effort: Reasoning effort passed to the model, such as "none" or "low".
        facts: Whether the prompt includes the certain facts of ``facts_text``.
        rng: Generator for the random legal option after two failed replies.
        min_interval: Least number of seconds between the starts of two calls, to stay within
            the provider's limit of requests per minute.
        lessons: Lessons added to the rules when playing a card, not when choosing trump.
        cancel_lessons: Lessons added to the rules only when deciding whether to cancel.
        trump_lessons: Lessons added to the rules only when choosing trump, not when naming the two
            best choices.
        calls: One record per model call: decision number, kind ("card", "trump", "two trumps",
            "cancel", "lessons" or "mistakes"), attempt, messages, reply, option read (None if
            not legal; missing for lessons and mistakes), card named for a card call (even if
            illegal), tokens, seconds and the provider's x-ratelimit headers (requests and
            tokens left in the current window).
        fallbacks: Number of decisions taken at random after two failed replies.
    """

    def __init__(
        self,
        agent: Agent | None,
        client: Any,
        model: str,
        effort: str,
        rng: np.random.Generator,
        facts: bool = True,
        min_interval: float = 0.0,
        lessons: Sequence[str] = (),
        cancel_lessons: Sequence[str] = (),
        trump_lessons: Sequence[str] = (),
    ) -> None:
        """Initialize the agent.

        Args:
            agent: Agent that decides whether to cancel and chooses trump, or None to let the
                model decide.
            client: An ``openai.OpenAI`` client, or any object with the same
                ``responses.with_raw_response.create``.
            model: Model name, such as "gpt-6-luna".
            effort: Reasoning effort passed to the model, such as "none" or "low".
            rng: Generator for the random legal option after two failed replies.
            facts: Whether the prompt includes the certain facts of ``facts_text``.
            min_interval: Least number of seconds between the starts of two calls.
            lessons: Lessons added to the rules when playing a card.
            cancel_lessons: Lessons added to the rules when deciding whether to cancel.
            trump_lessons: Lessons added to the rules when choosing trump.

        Raises:
            ValueError: If there are lessons on cancelling or trump but ``agent`` decides.
        """
        if agent is not None and cancel_lessons:
            raise ValueError("cancel_lessons would be ignored: the wrapped agent decides")
        if agent is not None and trump_lessons:
            raise ValueError("trump_lessons would be ignored: the wrapped agent decides")
        self.agent = agent
        self.client = client
        self.model = model
        self.effort = effort
        self.rng = rng
        self.facts = facts
        self.min_interval = min_interval
        self.lessons = tuple(lessons)
        self.cancel_lessons = tuple(cancel_lessons)
        self.trump_lessons = tuple(trump_lessons)
        self.calls: list[dict[str, Any]] = []
        self.fallbacks = 0
        self._moves = 0
        self._last_start = -float("inf")

    def cancel_hand(self, hand: tuple[int, ...]) -> bool:
        """Return whether to cancel the hand, from the wrapped agent or the model.

        Args:
            hand: Cards held by the chooser, who may cancel.

        Returns:
            True to cancel the hand, False to play it.
        """
        if self.agent is not None:
            return self.agent.cancel_hand(hand)
        retry = "That is not a valid answer. Reply with exactly one word: cancel or play."
        return self._decide(
            "cancel",
            rules_with_lessons(CHOICE_RULES, self.cancel_lessons),
            cancel_prompt(hand),
            parse_cancel,
            retry,
            [False, True],
        )

    def choose_trump(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[int, bool]:
        """Return the trump choice of the wrapped agent or the model.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            One of the pairs in ``legal``.
        """
        if self.agent is not None:
            return self.agent.choose_trump(hand, legal)
        names = ", ".join(choice_name(choice) for choice in legal)
        retry = f"That is not one of the choices. Reply with exactly one of: {names}."
        return self._decide(
            "trump",
            rules_with_lessons(CHOICE_RULES, self.trump_lessons),
            trump_prompt(hand, legal),
            lambda reply: parse_choice(reply, legal),
            retry,
            legal,
        )

    def best_two_trumps(
        self, hand: tuple[int, ...], legal: list[tuple[int, bool]]
    ) -> tuple[tuple[int, bool], tuple[int, bool]]:
        """Ask the model for its two best trump choices, whoever chooses trump in the hand.

        Args:
            hand: Cards held by the chooser.
            legal: The legal (trump, cricca) pairs, as returned by ``legal_trump_choices``.

        Returns:
            The first and the second choice, of different suits.
        """
        names = ", ".join(choice_name(choice) for choice in legal)
        retry = (
            "That is not a valid answer. Reply with exactly two choices of different suits, the "
            f"best first, separated by a comma: {names}."
        )
        return self._decide(
            "two trumps",
            CHOICE_RULES,
            two_trumps_prompt(hand, legal),
            lambda reply: parse_two_choices(reply, legal),
            retry,
            [(a, b) for a in legal for b in legal if a[0] != b[0]],
        )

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
        names = ", ".join(card_name(c) for c in legal)
        retry = f"That is not one of your legal cards. Reply with exactly one of: {names}."
        return self._decide(
            "card",
            rules_with_lessons(RULES, self.lessons),
            move_prompt(obs, legal, self.facts),
            lambda reply: parse_card(reply, legal),
            retry,
            legal,
        )

    def write_lessons(self, states: Sequence[HandState]) -> list[str]:
        """Ask the model for its new lessons after reading finished hands, twice at most.

        The model starts from ``lessons``, which is not changed: the new list is for new agents.

        Args:
            states: Finished hands, none cancelled.

        Returns:
            The complete new list of lessons, in order.

        Raises:
            ValueError: If both replies are refused by ``parse_lessons``.
        """
        prompt = review_prompt(states, self.lessons)
        return self._ask_list(prompt, REVIEW_RULES, "lessons", parse_lessons)

    def write_lessons_from_mistakes(
        self, reviews: Sequence[tuple[HandState, Sequence[Mistake]]]
    ) -> list[str]:
        """Ask the model for its new lessons after reading its mistakes, twice at most.

        As in ``write_lessons``, the model starts from ``lessons``, which is not changed.

        Args:
            reviews: Each finished hand with the mistakes from ``find_mistakes``.

        Returns:
            The complete new list of lessons, in order.

        Raises:
            ValueError: If no hand has a mistake, or both replies are refused.
        """
        prompt = mistakes_review_prompt(reviews, self.lessons)
        return self._ask_list(prompt, MISTAKES_REVIEW_RULES, "lessons", parse_lessons)

    def write_cancel_lessons(self, played: Sequence[CancellableHand]) -> list[str]:
        """Ask the model for lessons on when to cancel, twice at most.

        The list is written from nothing: ``cancel_lessons`` is neither shown nor changed.

        Args:
            played: Hands that could be cancelled, with their results; without any, the lessons
                come from the rules alone (the control).

        Returns:
            The lessons, in order.

        Raises:
            ValueError: If both replies are refused by ``parse_lessons``.
        """
        prompt = cancel_experience_text(played)
        return self._ask_list(prompt, CANCEL_REVIEW_RULES, "lessons", parse_lessons)

    def write_trump_lessons(self, seen: Sequence[TwoTrumpsHand]) -> list[str]:
        """Ask the model for lessons on choosing trump, twice at most.

        Args:
            seen: Hands with the model's two best choices, all with results or all without (the
                control).

        Returns:
            The lessons, in order.

        Raises:
            ValueError: If ``seen`` is refused by ``trump_experience_text``, or both replies by
                ``parse_lessons``.
        """
        prompt = trump_experience_text(seen)
        return self._ask_list(prompt, TRUMP_REVIEW_RULES, "lessons", parse_lessons)

    def find_mistakes(self, state: HandState) -> list[Mistake]:
        """Ask the model which card choices of one finished hand were wrong, twice at most.

        Args:
            state: State at the end of the hand, with all ten tricks played.

        Returns:
            The mistakes, each checked against the hand; empty if the model finds none.

        Raises:
            ValueError: If both replies are refused by ``parse_mistakes``.
        """
        return self._ask_list(
            finished_hand_text(state, choices=True),
            MISTAKE_RULES,
            "mistakes",
            lambda reply: parse_mistakes(reply, state),
        )

    def _ask_list(
        self, prompt: str, instructions: str, kind: str, parse: Callable[[str], list[Any]]
    ) -> list[Any]:
        """Ask the model for a list, once more with the reason if the first reply is refused.

        Args:
            prompt: The request.
            instructions: The rules sent with it.
            kind: "lessons" or "mistakes", for the log.
            parse: Function reading the reply, which raises ValueError to refuse it.

        Returns:
            What ``parse`` returns.

        Raises:
            ValueError: If the second reply is refused too.
        """
        messages = [{"role": "user", "content": prompt}]
        reply = self._call(messages, instructions, kind, 1)
        try:
            return parse(reply)
        except ValueError as error:
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"Not valid: {error}. Send the complete list again."},
            ]
        return parse(self._call(messages, instructions, kind, 2))

    def _decide(
        self,
        kind: str,
        instructions: str,
        prompt: str,
        parse: Callable[[str], Any],
        retry: str,
        options: Sequence[Any],
    ) -> Any:
        """Ask the model for one decision, once more after an invalid reply, then at random.

        Args:
            kind: "card", "trump", "two trumps" or "cancel", for the log.
            instructions: The rules sent with the question.
            prompt: The question.
            parse: Function of the reply giving the legal option it names, or None.
            retry: Message sent after an invalid reply.
            options: The legal options, for the random fallback.

        Returns:
            The option read from the reply, or a random one after two invalid replies.
        """
        self._moves += 1
        messages = [{"role": "user", "content": prompt}]
        for attempt in (1, 2):
            reply = self._call(messages, instructions, kind, attempt)
            value = parse(reply)
            self.calls[-1]["read"] = value
            if value is not None:
                return value
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": retry},
            ]
        self.fallbacks += 1
        return options[int(self.rng.integers(len(options)))]

    def _call(
        self, messages: list[dict[str, str]], instructions: str, kind: str, attempt: int
    ) -> str:
        """Send the messages to the model, log the call and return the reply text.

        Args:
            messages: The conversation of this decision so far.
            instructions: The rules sent with the question.
            kind: What is asked, as listed in ``calls``.
            attempt: 1 for the first request of the decision, 2 for the retry.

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
            instructions=instructions,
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
                "kind": kind,
                "attempt": attempt,
                "messages": [dict(m) for m in messages],
                "reply": reply,
                "card": parse_card(reply, CARD_BY_NAME.values()) if kind == "card" else None,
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

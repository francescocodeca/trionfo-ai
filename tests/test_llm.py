"""Tests for the language-model agent: text of an observation, prompt and model calls."""

import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

from trionfo.agents import HeuristicAgent
from trionfo.cards import (
    CARD_POINTS,
    NUM_PLAYERS,
    RANK_NAMES,
    SUIT_NAMES,
    card_name,
    deal,
    strength,
    suit,
)
from trionfo.cards import card_from_names as card
from trionfo.game import (
    CANCEL_MAX_THIRDS,
    can_cancel,
    cancel,
    choose_trump,
    hand_points,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    team_thirds,
    to_move,
)
from trionfo.llm import (
    CANCEL_REVIEW_RULES,
    CHOICE_RULES,
    MAX_LESSON_WORDS,
    MAX_LESSONS,
    MAX_MISTAKES,
    MISTAKE_RULES,
    MISTAKES_REVIEW_RULES,
    REVIEW_RULES,
    RULES,
    SEAT_NAMES,
    TABLE_SEATS,
    TABLE_TEAMS,
    TRUMP_REVIEW_RULES,
    CancellableHand,
    LLMAgent,
    Mistake,
    TwoTrumpsHand,
    cancel_experience_text,
    cancel_prompt,
    choice_name,
    facts_text,
    finished_hand_text,
    hand_text,
    mistake_text,
    mistakes_review_prompt,
    move_prompt,
    observation_text,
    parse_cancel,
    parse_card,
    parse_choice,
    parse_lessons,
    parse_mistakes,
    parse_two_choices,
    points_text,
    review_prompt,
    rules_with_lessons,
    states_to_move,
    trump_experience_text,
    trump_prompt,
    two_trumps_prompt,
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


def cards_in_hand_text(text):
    """Read back the cards listed by hand_text, checking each suit's count."""
    cards = []
    for line in text.splitlines()[1:5]:
        match = re.fullmatch(r"- (\w+) \((\d+)\): (.+)", line)
        suit_name, count, ranks = match.groups()
        named = [] if ranks == "none" else ranks.split(", ")
        assert len(named) == int(count)
        cards += [card(rank, suit_name) for rank in named]
    return cards


@pytest.mark.parametrize("seed", range(30))
def test_hand_text_lists_exactly_the_choosers_cards_highest_first(seed):
    hands = deal(np.random.default_rng(seed))
    chooser = seed % NUM_PLAYERS
    cards = cards_in_hand_text(hand_text(hands[chooser]))
    assert sorted(cards) == sorted(hands[chooser])
    for s in range(4):
        in_suit = [c for c in cards if suit(c) == s]
        assert in_suit == sorted(in_suit, reverse=True)


@pytest.mark.parametrize("seed", range(30))
def test_hand_text_points_match_the_engine_cancel_threshold(seed):
    hands = deal(np.random.default_rng(seed))
    line = hand_text(hands[0]).splitlines()[-1]
    thirds = sum(CARD_POINTS[strength(c)] for c in hands[0])
    assert line == f"Points in your cards: {points_text(thirds)}."
    assert (thirds <= CANCEL_MAX_THIRDS) == can_cancel(new_hand(hands, 0))


def test_choice_rules_state_the_engine_cancel_threshold():
    assert f"worth {points_text(CANCEL_MAX_THIRDS)} points or less" in CHOICE_RULES


@pytest.mark.parametrize("seed", range(200))
def test_trump_prompt_lists_exactly_the_legal_choices(seed):
    hands = deal(np.random.default_rng(seed))
    legal = legal_trump_choices(new_hand(hands, 0))
    prompt = trump_prompt(hands[0], legal)
    assert prompt.startswith(hand_text(hands[0]))
    line = next(x for x in prompt.splitlines() if x.startswith("Choose the trump suit."))
    listed = line.removeprefix("Choose the trump suit. Choices: ").removesuffix(".")
    assert listed.split(", ") == [choice_name(choice) for choice in legal]


def test_choice_name_marks_the_cricca():
    assert choice_name((2, False)) == "spade"
    assert choice_name((2, True)) == "spade with cricca"


def test_cancel_prompt_shows_the_hand_and_asks_cancel_or_play():
    hand = deal(np.random.default_rng(0))[0]
    prompt = cancel_prompt(hand)
    assert prompt.startswith(hand_text(hand))
    assert prompt.endswith("Reply with exactly one word, cancel or play, and nothing else.")


def test_cancel_experience_text_shows_only_the_choosers_cards_and_the_result():
    hands = [tuple(deal(np.random.default_rng(seed))[0]) for seed in range(3)]
    played = [
        CancellableHand(hands[0], True, 0, -5),
        CancellableHand(hands[1], True, 1, 2),
        CancellableHand(hands[2], False, 3, 6),
    ]
    text = cancel_experience_text(played)
    header, *blocks = re.split(r"\n\n=== Hand \d of 3 ===\n", text)
    assert header.splitlines()[1:] == [
        "- all hands (3): +0.33",
        "- hands you wanted to cancel (2): -0.50",
        "- hands you wanted to play (1): +2.00",
    ]
    ends = [
        "Your answer: cancel. Trump played: denari. Result: -1.67.",
        "Your answer: cancel. Trump played: coppe. Result: +0.67.",
        "Your answer: play. Trump played: bastoni. Result: +2.00.",
    ]
    # Equality, so nothing else (such as another player's card) can be in the text.
    assert blocks == [f"{hand_text(h)}\n{end}" for h, end in zip(hands, ends, strict=True)]


def test_cancel_experience_text_skips_empty_groups_and_says_when_there_are_no_hands():
    hand = tuple(deal(np.random.default_rng(0))[0])
    text = cancel_experience_text([CancellableHand(hand, True, 0, 3)])
    assert "wanted to play" not in text
    control = cancel_experience_text([])
    assert "no hands to read" in control
    assert mentioned_cards(control) == []


def test_trump_review_rules_share_the_choice_rules_and_give_no_hint():
    shared = CHOICE_RULES[: CHOICE_RULES.index("You will be asked one question")]
    assert TRUMP_REVIEW_RULES.startswith(shared)
    task = TRUMP_REVIEW_RULES[len(shared) :]
    assert f"at most {MAX_LESSONS} lessons" in task
    assert f"at most {MAX_LESSON_WORDS} words" in task
    # The lessons must come from the hands: nothing on what makes a suit a good trump.
    assert not re.search(r"\b(long|short|length|high|low|strong|weak|many|few)", task)
    assert not re.search(r"\b(Asso|Re|Cavallo|Fante)\b", task)


def test_trump_experience_text_shows_only_the_choosers_cards_choices_and_results():
    hands = [tuple(deal(np.random.default_rng(seed))[0]) for seed in range(2)]
    choices = [((0, False), (2, False)), ((3, True), (1, False))]
    margins = [(-5, 2), (9, 6)]
    seen = [TwoTrumpsHand(*h) for h in zip(hands, choices, margins, strict=True)]
    header, *blocks = re.split(r"\n\n=== Hand \d of 2 ===\n", trump_experience_text(seen))
    assert header.splitlines() == [
        "Average result over 2 hands:",
        "- your first choice: +0.67",
        "- your second choice: +1.33",
    ]
    ends = [
        "Your first choice: denari. Result: -1.67.\nYour second choice: spade. Result: +0.67.",
        "Your first choice: bastoni with cricca. Result: +3.00.\n"
        "Your second choice: coppe. Result: +2.00.",
    ]
    # Equality, so nothing else (such as another player's card) can be in the text.
    assert blocks == [f"{hand_text(h)}\n{end}" for h, end in zip(hands, ends, strict=True)]


def test_trump_experience_text_without_results_differs_only_by_the_results():
    hands = [tuple(deal(np.random.default_rng(seed))[0]) for seed in range(2)]
    choices = ((0, False), (2, False))
    control = trump_experience_text([TwoTrumpsHand(h, choices) for h in hands])
    played = trump_experience_text([TwoTrumpsHand(h, choices, (3, -3)) for h in hands])
    cards_and_choices = played[played.index("=== Hand 1") :]
    assert control == re.sub(r" Result: [+-]\d+\.\d\d\.", "", cards_and_choices)


def test_trump_experience_text_refuses_no_hands_and_missing_results():
    hand = tuple(deal(np.random.default_rng(0))[0])
    choices = ((0, False), (2, False))
    mixed = [TwoTrumpsHand(hand, choices), TwoTrumpsHand(hand, choices, (3, -3))]
    for seen in ([], mixed):
        with pytest.raises(ValueError, match="all with results or all without"):
            trump_experience_text(seen)


def test_cancel_review_rules_share_the_choice_rules_but_not_the_reply_format():
    shared = CHOICE_RULES[: CHOICE_RULES.index("You will be asked one question")]
    assert CANCEL_REVIEW_RULES.startswith(shared)
    assert "one question" not in CANCEL_REVIEW_RULES
    assert f"at most {MAX_LESSONS} lessons" in CANCEL_REVIEW_RULES
    assert f"at most {MAX_LESSON_WORDS} words" in CANCEL_REVIEW_RULES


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


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("spade", (2, False)),
        ("Spade with cricca.", (2, True)),
        ("  I choose COPPE\n", (1, False)),
        ("spade or coppe", None),  # two choices
        ("spade with cricca, not spade", None),  # two choices
        ("denari with cricca", None),  # not legal
        ("hearts", None),
        ("", None),
    ],
)
def test_parse_choice(reply, expected):
    legal = [(0, False), (1, False), (2, False), (2, True), (3, False)]
    assert parse_choice(reply, legal) == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("spade, coppe", ((2, False), (1, False))),
        ("Spade with cricca, denari.", ((2, True), (0, False))),
        ("coppe with cricca, denari", None),  # no cricca in coppe
        ("spade with cricca, spade", None),  # same suit
        ("spade", None),
        ("spade, coppe, denari", None),
        ("", None),
    ],
)
def test_parse_two_choices(reply, expected):
    legal = [(0, False), (1, False), (2, False), (2, True), (3, False)]
    assert parse_two_choices(reply, legal) == expected


@pytest.mark.parametrize("seed", range(200))
def test_every_legal_choice_is_read_back_from_its_name(seed):
    legal = legal_trump_choices(new_hand(deal(np.random.default_rng(seed)), 0))
    for choice in legal:
        assert parse_choice(choice_name(choice), legal) == choice


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("cancel", True),
        ("Play.", False),
        ("I would CANCEL this hand", True),
        ("cancel or play", None),
        ("pass", None),
        ("", None),
    ],
)
def test_parse_cancel(reply, expected):
    assert parse_cancel(reply) == expected


def finished_hand(seed):
    last = play_states(seed)[-1]
    return play(last, legal_plays(last)[0])


@pytest.mark.parametrize("seed", range(30))
def test_finished_hand_text_shows_the_dealt_hands_and_every_play(seed):
    text = finished_hand_text(finished_hand(seed))
    dealt = deal(np.random.default_rng(seed))
    for seat, name in enumerate(TABLE_SEATS):
        [line] = re.findall(rf"^- {name}: (.*)$", text, re.MULTILINE)
        assert sorted(mentioned_cards(line)) == sorted(dealt[seat])
        plays = re.findall(rf"{name}: {CARD_PATTERN}(?:\*| \||$| ->)", text.split("Tricks")[1])
        assert sorted(card(*names) for names in plays) == sorted(dealt[seat])


@pytest.mark.parametrize("seed", range(30))
def test_finished_hand_text_points_match_the_engine(seed):
    state = finished_hand(seed)
    text = finished_hand_text(state)
    thirds = dict.fromkeys(TABLE_TEAMS, 0)
    tricks = re.findall(r"^\d+\. .* -> (\S+) \+(?:(\d+)(?!/))? ?(?:(\d)/3)?", text, re.MULTILINE)
    assert len(tricks) == 10
    for team, whole, rest in tricks:
        thirds[team] += 3 * int(whole or 0) + int(rest or 0)
    assert tuple(thirds.values()) == team_thirds(state)
    ours, theirs = hand_points(state)
    assert text.endswith(f": {TABLE_TEAMS[0]} {ours}, {TABLE_TEAMS[1]} {theirs}.")
    assert ("cricca included" in text) == state.cricca


@pytest.mark.parametrize("seed", range(30))
def test_finished_hand_text_with_choices_lists_the_other_legal_cards(seed):
    state = finished_hand(seed)
    text = finished_hand_text(state, choices=True)
    lines = re.findall(
        r"^- (\w+): (.*?)(\*?) \((could play: .*|no other legal card)\)$", text, re.M
    )
    assert len(lines) == 40
    cards = [c for _, trick in state.past_tricks for c in trick]
    for turn, played, (name, card_text, _, others) in zip(
        play_states(seed), cards, lines, strict=True
    ):
        assert name == TABLE_SEATS[to_move(turn)]
        assert mentioned_cards(card_text) == [played]
        assert sorted([played, *mentioned_cards(others)]) == sorted(legal_plays(turn))
    assert sum(star == "*" for _, _, star, _ in lines) == 10
    short = finished_hand_text(state)
    assert re.findall(r"-> (.*)$", text, re.M) == re.findall(r"-> (.*)$", short, re.M)


def test_finished_hand_text_refuses_hands_not_played_to_the_end():
    with pytest.raises(ValueError):
        finished_hand_text(play_states(0)[-1])
    with pytest.raises(ValueError):
        finished_hand_text(cancel(new_hand(deal(np.random.default_rng(0)), 0)))


def test_review_prompt_lists_the_lessons_and_every_hand_in_order():
    states = [finished_hand(seed) for seed in range(3)]
    text = review_prompt(states, ["first lesson", "second lesson"])
    assert text.startswith("Your current lessons:\n1. first lesson\n2. second lesson\n\n")
    blocks = re.split(r"=== Hand \d of 3 ===\n", text)[1:]
    assert [block.strip() for block in blocks] == [finished_hand_text(s) for s in states]


def test_review_prompt_says_when_there_are_no_lessons_or_no_hands():
    assert review_prompt([finished_hand(0)]).startswith("Your current lessons:\nnone\n\n")
    assert "no hands to read" not in review_prompt([finished_hand(0)])
    control = review_prompt([])
    assert "no hands to read" in control
    assert mentioned_cards(control) == []


def test_review_rules_share_the_game_rules_but_not_the_reply_format():
    shared = RULES[: RULES.index("Each turn you see")]
    assert REVIEW_RULES.startswith(shared)
    assert "exactly one of" not in REVIEW_RULES
    assert f"at most {MAX_LESSONS} lessons" in REVIEW_RULES
    assert f"at most {MAX_LESSON_WORDS} words" in REVIEW_RULES


def test_parse_lessons_reads_a_numbered_list():
    longest = " ".join(["word"] * MAX_LESSON_WORDS)
    lessons = ["If A, do B.", "With 3 cards in hand, do C.", longest]
    reply = "\n\n".join(f"  {k}. {lesson} " for k, lesson in enumerate(lessons, start=1))
    assert parse_lessons(reply) == lessons
    full = [f"lesson {k}" for k in range(MAX_LESSONS)]
    assert parse_lessons("\n".join(f"{k}. {x}" for k, x in enumerate(full, start=1))) == full


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("", "got 0"),
        ("\n".join(f"{k}. a" for k in range(1, MAX_LESSONS + 2)), f"got {MAX_LESSONS + 1}"),
        ("Here are the lessons:\n1. If A, do B.", "line 1 must"),
        ("1. If A, do B.\n3. If C, do D.", "line 2 must"),
        ("- If A, do B.", "line 1 must"),
        ("1. " + "word " * (MAX_LESSON_WORDS + 1), f"has {MAX_LESSON_WORDS + 1} words"),
        ("1. If A, do B.\n2. When West leads, do C.", '"West"'),
        ("1. As in Hand 12, do B.", '"Hand 12"'),
    ],
)
def test_parse_lessons_refuses_a_wrong_reply_and_says_why(reply, reason):
    with pytest.raises(ValueError, match=reason):
        parse_lessons(reply)


class FakeClient:
    """Stands in for openai.OpenAI: replies from a list, or if None the first legal card, the
    first trump choice or "play"."""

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
            lines = request["input"][0]["content"].splitlines()
            reply = "play"
            for prefix in ("Legal cards: ", "Choose the trump suit. Choices: "):
                for line in lines:
                    if line.startswith(prefix):
                        reply = line.removeprefix(prefix).removesuffix(".").split(", ")[0]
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


def test_lessons_follow_the_rules_of_every_card_and_nothing_else_changes():
    lessons = ["If A, do B.", "If C, do D."]
    obs, legal = first_move()
    requests = []
    for given in ((), lessons):
        client = FakeClient()
        rng = np.random.default_rng(0)
        LLMAgent(HeuristicAgent(), client, "m", "low", rng, lessons=given).play_card(obs, legal)
        requests += client.requests
    without, with_lessons = requests
    assert without["instructions"] == RULES == rules_with_lessons(RULES)
    assert with_lessons["instructions"].startswith(RULES)
    assert with_lessons["instructions"].endswith("\n1. If A, do B.\n2. If C, do D.\n")
    assert with_lessons | {"instructions": RULES} == without


def test_lessons_are_not_sent_with_the_trump_and_cancel_questions():
    client = FakeClient()
    agent = LLMAgent(None, client, "m", "low", np.random.default_rng(0), lessons=["If A, do B."])
    state = new_hand(deal(np.random.default_rng(0)), 0)
    agent.choose_trump(state.hands[0], legal_trump_choices(state))
    agent.cancel_hand(state.hands[0])
    assert [request["instructions"] for request in client.requests] == [CHOICE_RULES] * 2


def test_cancel_lessons_are_sent_only_when_asking_whether_to_cancel():
    client = FakeClient()
    rng = np.random.default_rng(0)
    agent = LLMAgent(None, client, "m", "low", rng, cancel_lessons=["If A, cancel."])
    state = new_hand(cancellable_deal(), 0)
    agent.choose_trump(state.hands[0], legal_trump_choices(state))
    agent.play_card(*first_move())
    agent.cancel_hand(state.hands[0])
    trump, play_card, cancelling = [request["instructions"] for request in client.requests]
    assert (trump, play_card) == (CHOICE_RULES, RULES)
    assert cancelling.startswith(CHOICE_RULES)
    assert cancelling.endswith("\n1. If A, cancel.\n")


def test_trump_lessons_are_sent_only_when_choosing_trump():
    client = FakeClient()
    rng = np.random.default_rng(0)
    agent = LLMAgent(None, client, "m", "low", rng, trump_lessons=["If A, choose B."])
    state = new_hand(cancellable_deal(), 0)
    legal = legal_trump_choices(state)
    agent.choose_trump(state.hands[0], legal)
    agent.cancel_hand(state.hands[0])
    agent.play_card(*first_move())
    agent.best_two_trumps(state.hands[0], legal)
    trump, *others = [request["instructions"] for request in client.requests]
    assert trump == rules_with_lessons(CHOICE_RULES, ["If A, choose B."])
    assert not any("If A, choose B." in instructions for instructions in others)


@pytest.mark.parametrize("kind", ["cancel_lessons", "trump_lessons"])
def test_choice_lessons_are_refused_when_another_agent_decides(kind):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=kind):
        LLMAgent(HeuristicAgent(), None, "m", "low", rng, **{kind: ["If A, do B."]})


@pytest.mark.parametrize("hands", [0, 1])
def test_write_cancel_lessons_sends_the_hands_or_the_control(hands):
    played = [CancellableHand(tuple(cancellable_deal()[0]), True, 0, 3)] * hands
    client = FakeClient(["1. If A, cancel."])
    agent = choosing_agent(client)
    assert agent.write_cancel_lessons(played) == ["If A, cancel."]
    [request] = client.requests
    assert request["instructions"] == CANCEL_REVIEW_RULES
    assert request["input"] == [{"role": "user", "content": cancel_experience_text(played)}]
    assert agent.cancel_lessons == ()


@pytest.mark.parametrize("margins", [None, (3, -3)])
def test_write_trump_lessons_sends_the_hands_with_or_without_results(margins):
    hand = tuple(deal(np.random.default_rng(0))[0])
    seen = [TwoTrumpsHand(hand, ((0, False), (2, False)), margins)]
    client = FakeClient(["If A, choose B.", "1. If A, choose B."])
    agent = choosing_agent(client)
    assert agent.write_trump_lessons(seen) == ["If A, choose B."]
    first, second = client.requests
    assert first["instructions"] == second["instructions"] == TRUMP_REVIEW_RULES
    assert first["input"][0] == {"role": "user", "content": trump_experience_text(seen)}
    assert "line 1 must be a lesson" in second["input"][-1]["content"]
    assert [call["kind"] for call in agent.calls] == ["lessons"] * 2


def test_write_lessons_asks_again_with_the_reason_of_the_refusal():
    states = [finished_hand(0), finished_hand(1)]
    client = FakeClient(["If A, do B.", "1. If A, do B."])
    agent = LLMAgent(None, client, "m", "low", np.random.default_rng(0), lessons=["old lesson"])
    assert agent.write_lessons(states) == ["If A, do B."]
    first, second = client.requests
    assert first["instructions"] == second["instructions"] == REVIEW_RULES
    assert first["input"][0]["content"] == review_prompt(states, ["old lesson"])
    assert "line 1 must be a lesson" in second["input"][-1]["content"]
    assert [call["kind"] for call in agent.calls] == ["lessons"] * 2
    assert agent.lessons == ("old lesson",)


@pytest.mark.parametrize("seed", range(30))
def test_states_to_move_replays_the_hand_as_it_was_played(seed):
    assert states_to_move(finished_hand(seed)) == play_states(seed)


def mistake_line(turn, better=None, name=None):
    seat = to_move(turn)
    leader, cards = finished_hand(0).past_tricks[len(turn.past_tricks)]
    played = cards[(seat - leader) % NUM_PLAYERS]
    others = [c for c in legal_plays(turn) if c != played]
    better = others[0] if better is None else better
    line = f"Trick {len(turn.past_tricks) + 1} | {TABLE_SEATS[seat]} | played "
    line += f"{name or card_name(played)} | better {card_name(better)} | It was cheaper."
    return line, (len(turn.past_tricks) + 1, seat, played, better, "It was cheaper.")


def test_parse_mistakes_reads_true_and_legal_choices():
    state = finished_hand(0)
    turns = [t for t in play_states(0) if len(legal_plays(t)) > 1][:MAX_MISTAKES]
    lines, expected = zip(*(mistake_line(t) for t in turns), strict=True)
    found = parse_mistakes("\n".join(lines), state)
    assert [(m.trick, m.seat, m.played, m.better, m.reason) for m in found] == list(expected)
    without_words = [line.replace("played ", "").replace("better ", "") for line in lines]
    assert parse_mistakes("\n".join(without_words), state) == found
    assert parse_mistakes("None.", state) == []


def test_parse_mistakes_refuses_what_did_not_happen():
    state = finished_hand(0)
    turn = next(t for t in play_states(0) if len(legal_plays(t)) > 1)
    line, (_, seat, played, better, _) = mistake_line(turn)
    not_held = next(c for c in range(40) if c not in turn.hands[seat])
    for wrong, reason in [
        ("no list", "line 1 must be"),
        ("\n".join([line] * (MAX_MISTAKES + 1)), "at most"),
        (line.replace("Trick 1 ", "Trick 11 "), "no trick 11"),
        (mistake_line(turn, name=card_name(better))[0], f"played {card_name(played)}"),
        (mistake_line(turn, better=not_held)[0], "other legal cards"),
        (mistake_line(turn, better=played)[0], "other legal cards"),
        (line + " word" * MAX_LESSON_WORDS, "more than"),
    ]:
        with pytest.raises(ValueError, match=reason):
            parse_mistakes(wrong, state)


@pytest.mark.parametrize("seed", range(10))
def test_mistake_text_shows_only_what_was_on_the_table(seed):
    state = finished_hand(seed)
    for turn in play_states(seed):
        seat, trick = to_move(turn), len(turn.past_tricks) + 1
        text = mistake_text(state, Mistake(trick, seat, 0, 1, "Because."))
        table = text.split("You played")[0]
        assert mentioned_cards(table) == list(turn.trick)
        assert ("You led." in table) == (turn.trick == ())
        for k, name in enumerate(re.findall(rf"({'|'.join(SEAT_NAMES)}): ", table)):
            assert (seat + SEAT_NAMES.index(name)) % 4 == (turn.leader + k) % 4
        assert text.endswith("You played 4 di denari, better 5 di denari. Because.")


def test_lessons_from_mistakes_read_every_mistake_and_skip_clean_hands():
    a, b = Mistake(1, 0, 0, 1, "Because."), Mistake(2, 3, 5, 6, "For this.")
    states = [finished_hand(seed) for seed in range(3)]
    reviews = [(states[0], [a]), (states[1], []), (states[2], [b, a])]
    client = FakeClient(["1. If A, do B."])
    agent = LLMAgent(None, client, "m", "low", np.random.default_rng(0), lessons=["old lesson"])
    assert agent.write_lessons_from_mistakes(reviews) == ["If A, do B."]
    [request] = client.requests
    assert request["instructions"] == MISTAKES_REVIEW_RULES
    text = request["input"][0]["content"]
    assert text == mistakes_review_prompt(reviews, ["old lesson"])
    assert "1. old lesson" in text and "Hand 2" not in text
    assert [line[2:] for line in text.splitlines() if line.startswith("- ")] == [
        mistake_text(states[0], a),
        mistake_text(states[2], b),
        mistake_text(states[2], a),
    ]
    with pytest.raises(ValueError):
        mistakes_review_prompt([(states[1], [])])


def test_find_mistakes_sends_one_hand_and_asks_again_after_a_refusal():
    client = FakeClient(["no list", "none"])
    agent = llm_agent(client)
    assert agent.find_mistakes(finished_hand(0)) == []
    assert client.requests[0]["instructions"] == MISTAKE_RULES
    text = finished_hand_text(finished_hand(0), choices=True)
    assert client.requests[0]["input"][0]["content"] == text
    assert "line 1 must be" in client.requests[1]["input"][-1]["content"]


def test_write_lessons_fails_after_two_refused_replies():
    client = FakeClient(["no list", "no list"])
    with pytest.raises(ValueError, match="line 1 must"):
        llm_agent(client).write_lessons([finished_hand(0)])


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


def choosing_agent(client):
    return LLMAgent(None, client, "test-model", "none", np.random.default_rng(0))


def cancellable_deal():
    seed = next(s for s in range(1000) if can_cancel(new_hand(deal(np.random.default_rng(s)), 0)))
    return deal(np.random.default_rng(seed))


def test_the_model_chooses_trump_from_its_own_hand_only():
    hands = deal(np.random.default_rng(0))
    legal = legal_trump_choices(new_hand(hands, 0))
    client = FakeClient([choice_name(legal[2])])
    agent = choosing_agent(client)
    assert agent.choose_trump(tuple(hands[0]), legal) == legal[2]
    [request] = client.requests
    assert request["instructions"] == CHOICE_RULES
    assert request["input"] == [{"role": "user", "content": trump_prompt(hands[0], legal)}]
    [call] = agent.calls
    assert (call["move"], call["kind"], call["read"], call["card"]) == (1, "trump", legal[2], None)


@pytest.mark.parametrize(("reply", "expected"), [("cancel", True), ("Play.", False)])
def test_the_model_decides_whether_to_cancel(reply, expected):
    hand = tuple(cancellable_deal()[0])
    client = FakeClient([reply])
    agent = choosing_agent(client)
    assert agent.cancel_hand(hand) is expected
    [request] = client.requests
    assert request["instructions"] == CHOICE_RULES
    assert request["input"] == [{"role": "user", "content": cancel_prompt(hand)}]
    assert (agent.calls[0]["kind"], agent.calls[0]["read"]) == ("cancel", expected)


def test_the_model_names_its_two_best_trumps_from_its_own_hand_only():
    hands = deal(np.random.default_rng(0))
    legal = legal_trump_choices(new_hand(hands, 0))
    client = FakeClient(["hearts", f"{choice_name(legal[2])}, {choice_name(legal[0])}"])
    agent = llm_agent(client)  # asked even when another agent chooses trump
    assert agent.best_two_trumps(tuple(hands[0]), legal) == (legal[2], legal[0])
    prompt = {"role": "user", "content": two_trumps_prompt(hands[0], legal)}
    assert client.requests[0]["input"][0] == prompt
    assert client.requests[0]["instructions"] == CHOICE_RULES
    assert [call["kind"] for call in agent.calls] == ["two trumps"] * 2
    agent = choosing_agent(FakeClient(["hearts", "clubs"]))
    first, second = agent.best_two_trumps(tuple(hands[0]), legal)
    assert {first, second} <= set(legal) and first[0] != second[0] and agent.fallbacks == 1


def test_an_invalid_trump_reply_is_retried_with_the_choices_then_taken_at_random():
    hands = deal(np.random.default_rng(0))
    legal = legal_trump_choices(new_hand(hands, 0))
    client = FakeClient(["hearts", "clubs"])
    agent = choosing_agent(client)
    assert agent.choose_trump(tuple(hands[0]), legal) in legal
    retry = client.requests[1]["input"][2]["content"]
    assert retry.endswith(", ".join(choice_name(choice) for choice in legal) + ".")
    assert [c["read"] for c in agent.calls] == [None, None] and agent.fallbacks == 1


def test_an_invalid_cancel_reply_is_retried():
    client = FakeClient(["maybe", "cancel"])
    agent = choosing_agent(client)
    assert agent.cancel_hand(tuple(cancellable_deal()[0])) is True
    assert [c["attempt"] for c in agent.calls] == [1, 2] and agent.fallbacks == 0


def test_a_cancel_reply_cancels_the_hand_in_the_engine():
    client = FakeClient(["cancel"])
    state = play_hand(cancellable_deal(), 0, [choosing_agent(client)] * NUM_PLAYERS)
    assert state.cancelled and len(client.requests) == 1


@pytest.mark.parametrize("seed", range(5))
def test_a_whole_hand_can_be_played_by_llm_agents_that_choose_trump(seed):
    client = FakeClient()
    agent = choosing_agent(client)
    hands = deal(np.random.default_rng(seed))
    chooser = seed % NUM_PLAYERS
    state = play_hand(hands, chooser, [agent] * NUM_PLAYERS)
    legal = legal_trump_choices(new_hand(hands, chooser))
    assert len(state.past_tricks) == 10 and (state.trump, state.cricca) == legal[0]
    kinds = [c["kind"] for c in agent.calls]
    assert kinds[0] in ("cancel", "trump") and set(kinds[kinds.index("trump") + 1 :]) == {"card"}
    assert agent.fallbacks == 0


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

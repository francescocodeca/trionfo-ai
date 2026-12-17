"""PettingZoo AEC environment for one hand of Trionfo, built on the engine's functions."""

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from trionfo.cards import HAND_SIZE, NUM_CARDS, NUM_PLAYERS, NUM_SUITS, deal
from trionfo.game import (
    HandState,
    Observation,
    can_cancel,
    cancel,
    choose_trump,
    first_chooser,
    hand_points,
    legal_plays,
    legal_trump_choices,
    new_hand,
    observation,
    play,
    to_move,
)

# Raw observation: own hand, trump, relative chooser, cricca, then for every card the relative
# seat that played it and the trick it was played in.
OBSERVATION_SIZE = NUM_CARDS + NUM_SUITS + NUM_PLAYERS + 1 + NUM_CARDS * (NUM_PLAYERS + HAND_SIZE)


# Actions: cards 0..39, then trump choices (suit, cricca) at NUM_CARDS + 2 * suit + cricca, then
# cancelling the hand.
CANCEL_ACTION = NUM_CARDS + 2 * NUM_SUITS
NUM_ACTIONS = CANCEL_ACTION + 1


def trump_action(trump: int, cricca: bool) -> int:
    """Return the action index of a trump choice.

    Args:
        trump: Trump suit in 0..3.
        cricca: Whether the cricca is declared.

    Returns:
        The index in NUM_CARDS..CANCEL_ACTION - 1.
    """
    return NUM_CARDS + 2 * trump + int(cricca)


def action_mask(state: HandState) -> np.ndarray:
    """Return which actions are legal for the seat that must act.

    Before trump is chosen the chooser acts: it may name any legal trump choice, which also means
    playing the hand, or cancel the hand when can_cancel allows it. After that, the seat to move
    may play its legal cards.

    Args:
        state: State of a hand that is neither finished nor cancelled.

    Returns:
        An int8 array of length NUM_ACTIONS with 1 for each legal action, 0 elsewhere.
    """
    mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
    if state.trump is None:
        mask[[trump_action(trump, cricca) for trump, cricca in legal_trump_choices(state)]] = 1
        mask[CANCEL_ACTION] = can_cancel(state)
    else:
        mask[legal_plays(state)] = 1
    return mask


def encode_observation(obs: Observation) -> np.ndarray:
    """Return the raw observation vector of a player, with no derived quantity.

    Blocks in order: own hand (40); trump suit (4, all 0 before it is chosen); relative seat of
    the chooser (4); cricca declared (1); relative seat that played each card (4 blocks of 40);
    trick in which each card was played (10 blocks of 40). Suits keep their usual order. The
    vector loses nothing of the observation: the order of the cards in a trick follows from the
    seats and the leader, and each leader from the rules.

    Args:
        obs: What the player can see of the hand.

    Returns:
        An int8 array of length OBSERVATION_SIZE with entries 0 or 1.
    """
    v = np.zeros(OBSERVATION_SIZE, dtype=np.int8)
    v[list(obs.hand)] = 1
    if obs.trump is not None:
        v[NUM_CARDS + obs.trump] = 1
    v[NUM_CARDS + NUM_SUITS + obs.chooser] = 1
    v[NUM_CARDS + NUM_SUITS + NUM_PLAYERS] = int(obs.cricca)
    seat_start = NUM_CARDS + NUM_SUITS + NUM_PLAYERS + 1
    trick_start = seat_start + NUM_PLAYERS * NUM_CARDS
    tricks = [*obs.past_tricks, (obs.leader, obs.trick)]
    for t, (leader, cards) in enumerate(tricks):
        for i, card in enumerate(cards):
            v[seat_start + NUM_CARDS * ((leader + i) % NUM_PLAYERS) + card] = 1
            v[trick_start + NUM_CARDS * t + card] = 1
    return v


class TrionfoEnv(AECEnv):
    """One hand of Trionfo as a PettingZoo AEC environment, for four agents in two teams.

    Agent "player_i" sits at seat i; seats 0 and 2 play against seats 1 and 3. The chooser is the
    holder of the 4 of denari, as in the first hand of a game, unless reset gets another one. The
    chooser first names trump or cancels the hand (one action), then the seats play their cards.
    Each observation is a dict with the raw vector of encode_observation and the action mask,
    all 0 for an agent that is not to act. The info of each agent holds its engine Observation.
    At the end every agent gets its team's points minus the other team's, 0 for a cancelled hand.

    Attributes:
        state: Complete state of the hand; never shown to the agents.
        rng: Random generator for the deals, seeded by reset.
    """

    metadata = {"render_modes": [], "name": "trionfo_v0", "is_parallelizable": False}

    def __init__(self) -> None:
        """Initialize the environment; reset must be called before the first step."""
        super().__init__()
        self.possible_agents = [f"player_{seat}" for seat in range(NUM_PLAYERS)]
        self.rng = np.random.default_rng()
        # Built once: PettingZoo requires the same space object at every call.
        self.observation_spaces = {
            agent: spaces.Dict(
                {
                    "observation": spaces.Box(0, 1, (OBSERVATION_SIZE,), dtype=np.int8),
                    "action_mask": spaces.Box(0, 1, (NUM_ACTIONS,), dtype=np.int8),
                }
            )
            for agent in self.possible_agents
        }
        self.action_spaces = {agent: spaces.Discrete(NUM_ACTIONS) for agent in self.possible_agents}

    def observation_space(self, agent: str) -> spaces.Dict:
        """Return the space of the observations of an agent, the same for every agent.

        Args:
            agent: Name of the agent.

        Returns:
            A Dict space with the observation vector and the action mask, both of 0/1 int8.
        """
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Discrete:
        """Return the space of the actions of an agent, the same for every agent.

        Args:
            agent: Name of the agent.

        Returns:
            A Discrete space of NUM_ACTIONS actions.
        """
        return self.action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        """Deal a new hand and give the first decision to the chooser.

        Args:
            seed: Seed of the random generator for this deal and the next ones; None keeps the
                current generator.
            options: Optional {"chooser": seat} to choose the seat that names trump.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        hands = deal(self.rng)
        chooser = (options or {}).get("chooser", first_chooser(hands))
        self.state = new_hand(hands, chooser)
        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.agent_selection = self.possible_agents[chooser]
        self._update_infos()

    def observe(self, agent: str) -> dict[str, np.ndarray]:
        """Return what an agent sees, with the legal actions if it is the one to act.

        Args:
            agent: Name of the agent.

        Returns:
            The dict described by observation_space.
        """
        seat = self.possible_agents.index(agent)
        to_act = agent == self.agent_selection and not self.terminations[agent]
        mask = action_mask(self.state) if to_act else np.zeros(NUM_ACTIONS, dtype=np.int8)
        return {
            "observation": encode_observation(observation(self.state, seat)),
            "action_mask": mask,
        }

    def step(self, action: int | None) -> None:
        """Apply the action of the selected agent and select the next one.

        Args:
            action: Index of a legal action, or None for an agent whose hand is over.

        Raises:
            ValueError: If the action is not legal for the selected agent.
        """
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        if action is None or not action_mask(self.state)[action]:
            raise ValueError(f"{agent} chose illegal action {action}")
        self._cumulative_rewards[agent] = 0.0
        if action == CANCEL_ACTION:
            self.state = cancel(self.state)
        elif action >= NUM_CARDS:
            self.state = choose_trump(self.state, *divmod(action - NUM_CARDS, 2))
        else:
            self.state = play(self.state, action)
        if self.state.cancelled or len(self.state.past_tricks) == HAND_SIZE:
            points = hand_points(self.state)
            for seat, name in enumerate(self.possible_agents):
                margin = points[seat % 2] - points[1 - seat % 2]
                self.rewards[name] = float(margin)
                self.terminations[name] = True
        else:
            self.agent_selection = self.possible_agents[to_move(self.state)]
        self._update_infos()
        self._accumulate_rewards()

    def _update_infos(self) -> None:
        """Store the engine Observation of each agent in its info."""
        self.infos = {
            agent: {"observation": observation(self.state, seat)}
            for seat, agent in enumerate(self.possible_agents)
        }

    def render(self) -> None:
        """Do nothing: the environment has no render mode."""

    def close(self) -> None:
        """Do nothing: the environment holds no resource."""

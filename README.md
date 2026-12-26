# trionfo-ai

A reinforcement learning agent that learns to play **Trionfo**, a four-player trick-taking card
game from Ferrara (Italy), through self-play, without any human game data.

The agent learns a value function $Q(s, a)$ with Deep Monte Carlo, the method of
[DouZero](#references), on top of a game engine written and tested from scratch. After 200,000
hands of self-play, the agent chooses trump, decides whether to cancel a hand and plays its cards
with what it has learned. A team of two agents beats a team of two hand-written heuristic
players by **+0.68 ± 0.03 points per hand** (95% confidence interval over 10,000 deals in
duplicate format; 11 points are at stake in each hand). The repository also provides the game
as a PettingZoo environment, and tests
[a language model](#a-language-model-at-the-table) as a player.

**[Play against it in the browser](https://trionfo-ma7u.onrender.com)**, alone or with friends. The
free server sleeps when nobody is playing, so the first visit may take about a minute.

![The table in the browser, with the cards of a deck of 1850](docs/table.webp)

## The game in brief

Trionfo is played by four players in two teams; partners sit opposite each other and may not
communicate. It is close to Marafon (Beccaccino) from Romagna, without its signals.

- **Deck.** The 40-card Italian deck: four suits (*denari*, *coppe*, *spade*, *bastoni*), ten
  cards each. All cards are dealt, ten per player.
- **Card order.** In every suit, from highest to lowest: 3, 2, Ace, King, Knight, Jack, 7, 6, 5, 4.
- **Trump.** In each hand one player, the *chooser*, picks the trump suit and leads the first
  trick. The role rotates in playing order; in the first hand it goes to the holder of the 4 of
  *denari*. The winner of a trick leads the next one.
- **Tricks.** Players must follow the suit led if they can; otherwise they may play any card, and
  trumping is not compulsory. The highest trump wins the trick; with no trump, the highest card of
  the suit led.
- **Points.** Ace 1 point; 3, 2, King, Knight and Jack 1/3 each; 7 to 4 nothing; the last trick
  1 point. A hand is worth 11 2/3 points and each team rounds down its own total, so 11 points
  are scored in every hand.
- **Cricca.** If the chooser holds the 3, 2 and Ace of a suit, they may declare it: their team
  scores 3 extra points, that suit becomes trump and they lead its Ace.
- **Cancelling a hand.** If the chooser's ten cards are worth 1 1/3 points or less, they may
  cancel the hand instead of choosing trump: nobody scores, and the next player chooses in a new
  deal.
- **Match.** Points are added up after each hand; once a team has 41 or more, the team with more
  points wins (a tie means one more hand). The agent in this repository plays single hands and
  maximises its team's points in the hand, without looking at the score of the match.

## Why it is an interesting problem

- **Hidden information.** A player sees only their own ten cards and the cards played so far.
  At the start of a hand the other 30 cards can be split among the three other players in about
  $5.6 \times 10^{12}$ ways, so the agent cannot search the game tree as in chess: it must act on
  what it has observed. The engine enforces this, and the agent never sees other players' hands.
- **Cooperation without communication.** Each player has a partner but no way to signal. Good
  play means inferring the partner's cards from what they play, and playing so that the partner
  can do the same.
- **Two kinds of decision.** Once per hand the chooser picks the trump suit, or cancels the hand;
  then every player plays ten cards. The first decision is made on the whole hand with nothing
  else known, the second inside the tricks, with more information at each card.
- **A noisy reward.** The only reward is the team's points at the end of the hand, and they depend
  heavily on the deal. Telling a better agent from a luckier one takes many hands, played in
  duplicate format, and a confidence interval on every comparison.
- **Little prior work.** We found no AI for Trionfo and no paper on Marafon. An
  [open project in progress](#references) trains agents for Marafon, and no Italian card game is in
  OpenSpiel, RLCard or PettingZoo, so the engine, the baselines and the evaluation are all built
  here.

## The game engine

The engine is written from scratch in plain Python, both because no framework has the game and
to keep full control over two things a learning agent can silently break: which moves are legal,
and what each player is allowed to see.

- **Cards and points as integers.** A card is a number from 0 to 39 (`10 * suit + strength`, with
  strength in trick-taking order), so comparing cards is comparing numbers. Points are counted in
  thirds as integers, so scoring is exact and every hand adds up to 35 thirds.
- **Immutable state, pure functions.** The state of a hand (`HandState`) is a frozen dataclass,
  and `choose_trump`, `cancel` and `play` return a new state instead of changing the old one.
  The same deal can then be replayed with different decisions, which the evaluation and the
  training rely on, and no function can change the game behind another's back.
- **Hidden information by construction.** Only the engine sees `HandState`. An agent receives an
  `Observation`: its own cards, the cards played so far and the seats relative to itself. The
  game loop (`play_hand`) checks every action against the legal ones and raises an error on an
  illegal move.
- **Exact deductions.** `knowledge.py` computes what a player can know for certain from its
  observation: suits a player has run out of, cards that are sure to win a trick, and the exact
  range of cards of each suit every other player can hold (with a max-flow min-cut argument).
  The hand-written heuristic opponent is built on these.
- **Tests.** Over 3,400 pytest tests: hand-built examples for every rule, and properties checked on
  random deals (every card is played exactly once, a hand without cricca scores 11 points, an
  observation does not change when other players' cards do). Ruff and pytest run on GitHub
  Actions at every push.

## The method

### Deep Monte Carlo

The card play is learned with Deep Monte Carlo, the method of DouZero. A model
$Q_\theta(s, a)$ estimates the return $G$ of playing card $a$ in state $s$, where $G$ is the share
of the hand's points that the player's team takes (its thirds divided by 35). At each decision
the agent plays the legal card with the highest $Q_\theta(s, a)$, or a random legal card with
probability $\varepsilon = 0.1$ during training.

After a hand, every decision $(s, a)$ of every player is paired with the return $G$ its team
actually got, and the model is fitted by minimising

$$
L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \left( Q_\theta(s_i, a_i) - G_i \right)^2 .
$$

The target is the real outcome of the hand, not a bootstrapped estimate as in Q-learning: it is
unbiased but noisy, and with only ten cards per player the noise stays manageable. As in
DouZero, the card is an input of the model, so one forward pass scores every legal card.

### Self-play

The four seats are played by the same model. Observations are written relative to the player
(me, next, partner, previous), so a single model serves every seat and each hand yields 40
training rows. Hands are played in batches of 8, with one gradient step per batch.

### Encoding

A row of the model's input has 573 entries, all in $[0, 1]$, with suits reordered so that trump
comes first:

- **State $\phi(s)$, 520 entries:** own hand; cards played by each seat in completed tricks;
  cards on the current trick; and what can be deduced for certain (the cards each other player
  may still hold, the exact range of cards of each suit they hold, own cards sure to win, who is
  winning the trick and whether it is safe, points taken so far).
- **Card $\psi(a)$, 40 entries:** one-hot.
- **State-card features $\chi(s, a)$, 13 entries:** whether the card would win the trick now,
  whether it would win it for sure, whether it overtakes the partner, the points it would take,
  and similar. A linear model on $\phi(s)$ and $\psi(a)$ alone would rank the cards in the same
  order in every state; with $\chi$ the ranking depends on the state. In a controlled comparison
  over 10,000 hands, the network with $\chi$ beats the same network without it by
  **+1.69 ± 0.08** points per hand.

### Models

- **Linear $Q$ in numpy**, with the gradient of the squared loss written by hand: the baseline,
  and a check of the method before using a deep learning library.
- **Neural network in PyTorch** with the same interface: one hidden layer of 512 ReLU units,
  Adam with learning rate 0.001. A test checks that the PyTorch code with a linear layer takes
  exactly the same gradient steps as the numpy model; width and learning rate were chosen with a
  small grid.

The reference network was trained on 200,000 hands of self-play (about half an hour on a laptop
CPU, which was faster than the Apple GPU for networks this small), with fixed seeds.

### Choosing trump and cancelling

The decision made before the cards are played uses a second, small network (16 hidden units),
$Q_\phi(h, t)$, which estimates the chooser's margin over the opponents from the chooser's hand
$h$ and a trump choice $t$. It is trained by supervised learning on deals replayed with every
possible trump. The agent uses it for both decisions, each compared with a fixed rule:

- **Trump choice:** the agent picks the trump with the highest $Q_\phi(h, t)$. It chooses as well
  as the simple rule "the longest suit" (+0.009 ± 0.041 points of margin) and agrees with it in
  over 90% of hands, but does not beat it (see [What did not work](#what-did-not-work)).
- **Cancelling:** the agent cancels when $Q_\phi(h, t_\text{rule}) \lt 0$, the estimate for the
  rule's trump. On new hands where cancelling is allowed, this beats a fixed rule
  tuned on earlier data ("cancel if the trump suit has only 3 cards") by **+0.21 ± 0.03** points
  per hand.

## Evaluation

The cards decide much of a hand, so a single hand says almost nothing about who plays better.
Every comparison in this repository is built to remove as much luck as possible and is reported
with a confidence interval.

- **Reference opponents.** A random player (a random legal card), and a hand-written heuristic
  player built on the engine's exact deductions: it leads Aces that are sure to win, gives
  points to the partner when the trick is safe, wins tricks with the lowest card that does it,
  trumps only when there are points on the table, and throws away its cheapest card otherwise.
- **Duplicate format.** Each deal is played twice with the teams swapped: the cards team A held
  in the first play go to team B in the second. The score of a deal is team A's points minus
  team B's, averaged over the two plays, so a deal with good cards for one side counts for both
  teams. With the heuristic against the random player, this cuts the standard deviation per deal
  from 3.02 to 2.48 points: about 1.5 times fewer deals for the same interval.
- **Statistics.** The deal is the statistical unit: the per-deal differences are independent,
  and the 95% interval is $\bar{x} \pm 1.96 \frac{s}{\sqrt{n}}$ over a few thousand deals. Agents
  play greedily ($\varepsilon = 0$) when evaluated.
- **One thing at a time.** To measure the card play alone, every agent chooses trump with the
  same fixed rule; when two training variants are compared, both play the same deals against the
  same opponent, and the comparison is on the paired differences.
- **Separating a hand from its luck.** To judge a decision taken on one's own hand only (trump,
  cancelling), the chooser's hand is kept and the other 30 cards are dealt again many times, for
  example 1,000 hands × 100 deals. The average over the deals is the value of the hand itself.
  Thresholds and rules are chosen on some hands and measured on others, so that the result is
  not just luck in the choice.
- **Criteria fixed in advance.** In the later experiments, the result needed to adopt a change
  was written down before running it, so the decision does not depend on what the numbers look
  like afterwards.

## Results

All numbers are points per hand for the first team, in duplicate format with 95% confidence
intervals. Except for the complete agent, trump is chosen by the same fixed rule for every agent,
to measure the card play alone. Each comparison uses 2,000 deals (4,000 hands) unless noted.

### Against the reference opponents

| Team A | Team B | Self-play hands | A − B |
|---|---|---:|---:|
| Heuristic | Random | – | +2.57 ± 0.05 (5,000 deals) |
| Linear $Q$ | Random | 10,000 | +1.87 ± 0.09 |
| Linear $Q$ | Heuristic | 10,000 | −1.39 ± 0.08 |
| Network without $\chi$ | Heuristic | 10,000 | −1.93 ± 0.09 |
| Network with $\chi$ | Heuristic | 10,000 | −0.10 ± 0.07 |
| Network with $\chi$ | Heuristic | 100,000 | +0.60 ± 0.08 |
| Network with $\chi$ | Heuristic | 200,000 | +0.68 ± 0.03 (10,000 deals) |

The linear model learns to beat the random player but not the heuristic. The network without the
state-card features $\chi$ is worse than the linear model, although its training loss is lower;
with them it reaches the heuristic after 10,000 hands and beats it with more training.

### The complete agent

The complete agent makes all its own decisions: its trump head chooses trump and decides whether
to cancel, and the 200,000-hand network plays the cards. The heuristic chooses trump with the
fixed rule and never cancels. Over 10,000 deals:

| Agent | Against the heuristic |
|---|---:|
| Complete agent: learned trump, learned cancelling | **+0.68 ± 0.03** |
| Same card network, trump by the rule for every player | +0.68 ± 0.03 |
| Difference, paired on the same deals | +0.00 ± 0.01 |

The two learned decisions before the cards change the result by less than 0.01 points per hand,
as expected from their separate measurements: almost all of the advantage comes from the card
play. The card network was trained with the rule's trump only, so with the head it sometimes
plays a trump it has never trained with; this costs nothing measurable. The head was trained on
the outcomes of a second card network, trained with the rule's second-choice trump forced in half
of the hands; with that network the complete agent gives the same picture (+0.64 ± 0.03, and
+0.01 ± 0.01 over the rule).

### Learning curve and repeatability

The network against the heuristic, for three training seeds:

| Self-play hands | Seed 1 | Seed 2 | Seed 3 |
|---:|---:|---:|---:|
| 10,000 | −0.10 | −0.21 | −0.14 |
| 25,000 | +0.07 | +0.00 | +0.20 |
| 50,000 | +0.37 | +0.40 | +0.29 |
| 100,000 | +0.60 | +0.63 | +0.62 |
| 200,000 | +0.72 | | |

All values are on the same 2,000 deals, each with an interval of about ± 0.08; over 10,000 deals
the 200,000-hand network gives +0.68 ± 0.03. The three seeds end up within 0.03 of each other at
100,000 hands: all three clearly beat the heuristic, but three runs are too few to say how much
the strength varies from one run to another (measured below). Seed 1 continued to 200,000 hands
beats its own 100,000-hand checkpoint by +0.16 ± 0.07.

### How much does one training run vary?

An interval over the deals says how well one trained network has been measured, not how different
it would be if trained again. To measure this, ten identical branches continued self-play for
25,000 hands from the 200,000-hand network, with only the seed changed, and played the same
10,000 deals against the heuristic. They scored from +0.63 to +0.86:

| Standard deviation between the branches | Points per hand |
|---|---:|
| Observed | 0.077 |
| Expected from the evaluation alone | 0.014 |
| Due to the training | **0.075** (95% interval 0.051 to 0.139) |

So a comparison between two variants trained once each has an interval of about ± 0.21, whatever
the number of deals; reaching ± 0.05 would take about 18 runs per variant. This was measured
after the experiments below, which trained each variant once: differences of that size are
reported as not shown. The ± 0.21 is an estimate for branches of this length, applied to the
others as an approximation. Results about one given network, such as +0.68 ± 0.03, are not
affected.

### Other checks

- **Partners from different training runs.** Two agents learning together in self-play could
  rely on private conventions. A team made of a seed-1 and a seed-2 agent does as well against
  the heuristic as two agents from the same run: +0.001 ± 0.020 (10,000 deals).
- **Exploitability.** A copy of the network trained for 100,000 more hands only against the
  frozen network found no weakness to exploit: its difference from a control trained in
  self-play is −0.04 ± 0.04 over 10,000 deals, about ± 0.21 with the noise of training, so only
  a large weakness is ruled out.
- **Cancelling.** The learned cancel decision beats the fixed rule by +0.21 ± 0.03 points per
  hand where cancelling is allowed (1,000 new hands × 100 deals). Cancelling is allowed in a
  small share of hands, so this is worth about +0.01 per hand overall: too small to measure on
  the whole agent, which is why it is measured on the hands where it applies.

## What did not work

### Learning to choose trump

The longest attempt of the project was a learned trump choice. The fixed rule is simple: the
suit with the most cards, ties broken by the stronger cards (with a cricca, its suit). It turned
out to be very hard to beat.

1. **A head on a frozen card network.** Every deal of a fixed dataset (20,000 deals) was played
   with each legal trump, and models were fitted to predict the outcome from the chooser's hand
   and the trump. Linear models, networks from 16 to 256 hidden units and a centred target all
   matched the rule and none beat it: 0 ± 0.04 points of margin. Yet choosing with hindsight,
   knowing how each trump went, would have gained +1.75.
2. **Was the card network the problem?** It had only ever played the trump chosen by the rule.
   Forcing the rule's second choice cost it −0.29 ± 0.05 of its lead over the heuristic, while
   the heuristic did not suffer, so the card network was weak with unusual trumps. A network
   trained from scratch with the second choice forced in half of the hands did better there by
   +0.12 ± 0.04, short of the +0.15 set in advance. With one training run each, that gain is not
   distinguishable from the noise of training. A new trump head on it still matched the rule
   (+0.003 ± 0.038).
3. **How much is there to gain at all?** Keeping the chooser's hand and dealing the other 30
   cards 100 times, for 1,000 hands, measures the value of each trump for the hand itself. The
   best possible choice from one's own hand beats the rule by at most +0.04 ± 0.01, and by
   nothing when the choice is made on some deals and measured on others (−0.02 ± 0.02).

The +1.75 of hindsight came from the other players' cards, which the chooser cannot see. From
the hand alone, the simple rule is already almost optimal, so a learned choice can match it but
has little room to beat it. The lesson is to measure the ceiling of a decision, with the
information actually available, before trying to learn it.

The agent still chooses trump with its learned head, retrained with the cancellable hands: it
does as well as the rule (+0.009 ± 0.041), with no hand-written rule in the decision. The same
head also does a job where the differences are large: deciding whether a hand is worth playing
at all (see [Choosing trump and cancelling](#choosing-trump-and-cancelling)).

### Smaller changes

Neither change showed an improvement, so the original settings stayed. Each variant was trained
once: the first interval covers the deals only, the second adds the
[noise of training](#how-much-does-one-training-run-vary).

- **Training on rounded points.** The game scores whole points, but the network learns from
  thirds, a finer signal. Training on whole points, which is the real objective, gave
  −0.05 ± 0.03 over the deals, about ± 0.21 in all: no difference is shown.
- **Less exploration.** Lowering $\varepsilon$ from 0.1 to 0.01 for 25,000 hands gave
  −0.17 ± 0.07 against the same training with $\varepsilon = 0.1$, about ± 0.22 in all: it may be
  worse, but this is not shown either.

## A language model at the table

How well does a general language model play Trionfo, and can it improve by writing lessons to
itself? `llm.py` turns a player's observation into text and asks a model for its move. All the
numbers here are for one small, cheap model, `gpt-6-luna` by OpenAI, playing with low reasoning
effort; about 11 USD were spent on all the experiments.

The model gets the rules, what its seat can see and the certain deductions of `knowledge.py`,
never the other players' cards. An answer that is not a legal move is asked again once, then
replaced by a random legal one. The model is never trained: the only thing that changes is a
list of at most 10 lessons added to its prompt.

### Results

Against the heuristic, on the same deals (duplicate format, points per hand):

| The model decides | Lessons in the prompt | Deals | LLM − heuristic |
|---|---|---:|---:|
| Cards | none | 200 | −1.76 ± 0.29 |
| Cards | on the cards, from 20 of its own hands | 200 | −1.57 ± 0.28 |
| Cards | on the cards, from the rules alone | 200 | −1.32 ± 0.29 |
| **Everything** | on the cards (rules alone) and on cancelling | 150 | **−1.47 ± 0.33** |

In the first three rows the trump head chooses trump and cancels for the model. In every row it
also cancels for the heuristic, which chooses trump with the fixed rule. On its own, the model is
clearly weaker than a few hand-written rules, which the self-play network beats by 0.68 points.
Taking away the help of the head changed the result by −0.27 ± 0.40 on the same 150 deals: too
little to measure.

### Does it learn from experience?

Better play after reading its own hands does not show that the hands taught it anything: writing
down advice may be enough. So lessons are also written without the experience, as a control.

- **Playing the cards.** Lessons written from the rules alone improve on no lessons by
  +0.44 ± 0.35 points. Those written after reviewing 20 hands do not do better than them.
- **Cancelling.** Lessons from the results of 150 hands, used on 150 other hands and vice versa,
  are worth +0.24 ± 0.21 points per hand where cancelling is allowed (corrected for the luck of
  the deal), which passed the criterion set in advance. Against lessons from the rules alone the
  gain is +0.10 ± 0.12: that the experience matters is not shown.
- **Choosing trump.** The model tends to prefer a few high cards to a long suit, and loses
  0.19 ± 0.04 points per hand to the fixed rule. Lessons written by rereading 300 of its own
  choices, without results, made it slightly worse (−0.05 ± 0.03): they put its mistake in
  writing. Before paying for the version with results, a free simulation with the card network
  showed that 300 hands would make the mistake clearly visible only 40% of the time, against the
  80% required, so the experiment stopped there.

Lessons in the prompt can help, but none of these experiments shows that the model learned from
its own hands. They do not rule it out either: the intervals are wide, and more hands or a
stronger model could give a different answer.

## PettingZoo environment

The game is also available as a [PettingZoo](https://pettingzoo.farama.org/) environment
(`trionfo.env.TrionfoEnv`), the standard multi-agent interface, so other methods can be tried
on it without touching the engine. It is a thin adapter: every rule comes from the engine.

- **Episode.** One hand, four agents `player_0` to `player_3`; `player_0` and `player_2` are
  partners. The chooser acts first, then the players play their cards in turn (AEC API).
- **Actions.** 49 discrete actions: a card (0-39), a trump choice with or without cricca (40-47),
  or cancelling the hand (48). Choosing trump also means playing the hand.
- **Observations.** A dict with a 609-entry 0/1 vector and an action mask. The vector holds the
  agent's own hand, the trump, who chose it, whether a cricca was declared, and for each card who
  played it and in which trick. It loses nothing of what the player has seen and contains
  nothing else. The mask is computed by the engine, and an illegal action raises an error.
- **Reward.** At the end of the hand, each agent gets its team's points minus the other team's,
  0 if the hand was cancelled.
- **Tests.** The environment passes PettingZoo's `api_test`, and played with the heuristic agents
  it reproduces the engine's own game loop card by card on 100 deals.

A hand with random legal actions:

```python
import numpy as np

from trionfo.env import TrionfoEnv

env = TrionfoEnv()
env.reset(seed=0)
rng = np.random.default_rng(0)
for agent in env.agent_iter():
    obs, reward, termination, truncation, info = env.last()
    if termination or truncation:
        print(agent, reward)
        action = None
    else:
        action = rng.choice(np.flatnonzero(obs["action_mask"]))
    env.step(action)
```

It prints the final reward of each agent, for example `player_0 3.0` and `player_1 -3.0`.
PettingZoo is an optional dependency: install it with `pip install -e ".[env]"`.

## Playing in the browser

Opening [the site](https://trionfo-ma7u.onrender.com) gives a table with the agent at the other
three seats. Any of them can be opened to a person, who joins with a link; one to four people can
play, and a seat can pass from a person to the agent and back in the middle of a hand. Hands follow
each other in a match to 41 points, but the agent still maximises the points of the single hand.

- **The server decides, the page draws.** Rules and state stay on the server, which checks every
  message: format, turn and legality. The page knows no rule of the game.
- **Hidden information.** Each page receives only what its player can see. A test deals the other
  players' cards again at every point of a hand and checks that the view does not change.
- **No PyTorch on the server.** The trained networks are exported to numpy arrays and evaluated with
  two matrix products. Over 1,000 deals this version made the same decisions as the PyTorch one. The
  server used 92 MB of memory with 50 hands played at once, which fits a free instance.
- **Connections drop.** A secret kept by the browser gives a player the seat back after a
  reload, and the agents wait for people who are not connected.

To run it on your computer, with the weights described [below](#pretrained-models):

```bash
python scripts/play_server.py
```

`render.yaml` is the configuration of the online version, updated after each commit that passes
the tests.

## Repository structure

```text
src/trionfo/
    cards.py         card encoding, names, points, dealing
    rules.py         legal cards and winner of a trick
    game.py          state of a hand, its transitions, scoring and each player's observation
    knowledge.py     exact deductions from an observation (voids, sure winners, suit ranges)
    agents.py        agent interface, random and heuristic agents, fixed rules, Q-value agent
    encoding.py      state, card and state-card features for the value models
    linear.py        linear Q-value model with hand-written gradient steps (numpy)
    torch_q.py       the same interface in PyTorch, with a one-hidden-layer network
    selfplay.py      self-play data collection, training, datasets for the trump head
    play.py          game loop: plays a hand between four agents, checking every action
    evaluation.py    duplicate-format comparisons and confidence intervals
    env.py           PettingZoo environment
    llm.py           language model agent: prompts, reading of the answers, lessons
    numpy_q.py       the trained networks in numpy, to play without PyTorch
    table.py         match between people and agents, and the view of each player
    server.py        web server: tables with a code, seats, WebSocket connections
    static/          page of the game: HTML, style, script and card images
tests/               one test file per module
notebooks/           experiments, in order
    01_heuristic_vs_random     reference opponents
    02_linear_selfplay         linear Q in self-play
    03_hidden_selfplay         neural network, with and without the state-card features
    04_long_training           200,000 hands, three seeds, branches from a checkpoint
    05_trump_head              trump head on a frozen card network
    06_rounded_return          training on whole points instead of thirds
    07_trump_shift             forcing the second-choice trump, card network trained with it
    08_trump_head_fresh        trump head on that network
    09_cross_play              partners from different training runs
    10_trump_redeal            how much a trump choice from one's own hand can gain
    11_best_response           exploitability of the trained network
    12_cancel_redeal           value of playing a cancellable hand, fixed cancel rule
    13_cancel_head             learned cancel decision
    14_complete_agent          complete agent against the heuristic, 10,000 deals
scripts/             experiments with the language model (`llm_*.py`) and noise of training
                     (`training_noise_*.py`: train, evaluate, measure); `play_server.py` starts the
                     web server, `export_weights.py` writes the numpy weights
docs/                image of this README
render.yaml          configuration of the online server, with `requirements-server.txt`
pyproject.toml       package, optional dependencies, ruff and pytest settings
environment.yml      conda environment (Python 3.12)
```

Trained models (`checkpoints/`) and generated data (`runs/`) are not in the repository; the
notebooks recreate them, except for the data of the language model, which the scripts collect with
paid API calls. The `training_noise_*.py` scripts need the checkpoints and data of notebooks 04, 06,
07 and 11.

## Installation and reproduction

With [conda](https://docs.conda.io/):

```bash
conda env create -f environment.yml
conda activate trionfo
pip install -e ".[dev,env,web]"
pytest
```

`dev` adds pytest, ruff, matplotlib and the notebook kernel; `env` adds PettingZoo; `web` adds
FastAPI and uvicorn. PyTorch runs on the CPU, which for networks this small was faster than the
Apple GPU. The language model needs the extra `llm` and an OpenAI key in `OPENAI_API_KEY`; its
answers are not reproducible, and each script states at the top what it does and how to run it.

Every random choice comes from a seeded numpy generator, passed explicitly to the functions,
and network weights are initialised after `torch.manual_seed`, so rerunning a notebook gives
the same numbers. The notebooks run from the `notebooks/` folder and save models to
`checkpoints/` and data to `runs/`. The models used by the complete agent come from this chain:

1. `04_long_training` trains the card network (`long_with_chi_200000.pt`).
2. `07_trump_shift` trains the second card network, with the second-choice trump forced
   (`second_share_200000.pt`).
3. `08_trump_head_fresh` plays its dataset of deals with every trump.
4. `13_cancel_head` adds the cancellable hands and trains the trump head (`cancel_head.pt`).
5. `14_complete_agent` evaluates the complete agent against the heuristic.

On a laptop CPU, 100,000 hands of self-play take about 16 minutes, and an evaluation over 10,000
deals about 3 minutes.

### Pretrained models

To skip the training, download the models of the complete agent from the
[v0.1.0 release](https://github.com/francescocodeca/trionfo-ai/releases/tag/v0.1.0) and put them
in `checkpoints/`:

| File | Size | Content |
|---|---:|---|
| `long_with_chi_200000.pt` | 3.5 MB | card network, 200,000 hands of self-play |
| `second_share_200000.pt` | 3.5 MB | card network trained with the second-choice trump forced |
| `cancel_head.pt` | 5 KB | trump head: chooses trump and decides whether to cancel |
| `long_with_chi_200000.npz` | 1.2 MB | weights of the card network in numpy, for the web server |
| `cancel_head.npz` | 4 KB | weights of the trump head in numpy, for the web server |

With the `.pt` files, `14_complete_agent` reproduces the results of the complete agent in about 6 minutes.

## References

- **Method.** D. Zha, J. Xie, W. Ma, S. Zhang, X. Lian, X. Hu, J. Liu. *DouZero: Mastering
  DouDizhu with Self-Play Deep Reinforcement Learning.* ICML 2021.
  [arXiv:2106.06135](https://arxiv.org/abs/2106.06135), code at
  [kwai/DouZero](https://github.com/kwai/DouZero). The Deep Monte Carlo training, the card as an
  input of the value network and the self-play setup follow this work; the encoding, the engine
  and the evaluation are written for Trionfo.
- **Environment API.** J. K. Terry et al. *PettingZoo: Gym for Multi-Agent Reinforcement
  Learning.* NeurIPS 2021. [arXiv:2009.14471](https://arxiv.org/abs/2009.14471).
- **Partners from different runs.** H. Hu, A. Lerer, A. Peysakhovich, J. Foerster. *"Other-Play"
  for Zero-Shot Coordination.* ICML 2020. [arXiv:2003.02979](https://arxiv.org/abs/2003.02979).
  The cross-play check in the results comes from the question this paper raises: whether agents
  trained together rely on conventions that other partners do not share.
- **Lessons in the prompt.** Y. Xie et al. *MEMO: Memory-Augmented Model Context Optimization for
  Robust Multi-Turn Multi-Agent LLM Games.* 2026.
  [arXiv:2603.09022](https://arxiv.org/abs/2603.09022). The idea of a language model that
  improves at a game by keeping written insights in its prompt, with fixed weights, comes from
  this work; the experiments here are much smaller and add the controls without experience.
- **Related work on Italian card games.** Two master's theses at the University of Padova apply
  deep reinforcement learning to Briscola, a two-player Italian trick-taking game:
  A. Singh, *Deep Reinforcement Learning Approaches for the Game of Briscola*
  ([record](https://thesis.unipd.it/handle/20.500.12608/45650)), and A. Sinigaglia, *You might
  have a chance to beat your grandparents at Briscola thanks to Deep Reinforcement Learning*
  ([record](https://thesis.unipd.it/handle/20.500.12608/52278)), both 2022/23.

- **Marafon.** F. Fabiani, [alpha-maraffa](https://github.com/federico-fabiani/alpha-maraffa), an
  open project with a web app and experiments in reinforcement learning on Marafon, first with PPO
  and then in the style of AlphaZero (branch `webapp`, seen in December 2026).
- **Cards.** Deck made in Viterbo about 1850,
  [Source gallica.bnf.fr / Bibliothèque nationale de France](https://gallica.bnf.fr/ark:/12148/btv1b10509168k).
  Two missing cards were rebuilt from others of the same deck: see
  [SOURCES.md](src/trionfo/static/cards/SOURCES.md).

## License

[MIT](LICENSE), except the card images, which follow the conditions in
[SOURCES.md](src/trionfo/static/cards/SOURCES.md).

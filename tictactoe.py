from typing import Callable
import random
from collections import defaultdict
import numpy as np

random.seed(42)
np.random.seed(42)

# players and empty
X, O, E = "X", "O", " "

# Immutable state configuration
STATE = tuple[str, ...]


def empty_board() -> STATE:
    return tuple([E] * 9)


WIN_LINES = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),  # rows
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),  # cols
    (0, 4, 8),
    (2, 4, 6),  # diagonals
]


def check_winner(state: STATE) -> str | None:
    """Check for win condition.

    Returns
    -------
        winner: str | None
            "X" if X wins, "O" if O wins, "DRAW" if draw, None if ongoing.
    """
    for a, b, c in WIN_LINES:
        line = (state[a], state[b], state[c])
        if line == (X, X, X):
            return X
        if line == (O, O, O):
            return O
    if E not in state:
        return "DRAW"
    return None


def legal_actions(state: STATE) -> list[int]:
    """Return a list of empty board indices in the given state."""
    return [i for i, v in enumerate(state) if v == E]


def place(state: STATE, idx: int, mark: str) -> STATE:
    """Place a mark at the specified index in the board.

    Args
    ----
        state: STATE
            current board configuration
        idx: int
            index at which to place the mark (0-8)
        mark: str
            The mark to place ("X" or "O")

    Returns
    -------
        new_state: STATE
            New board configuration after placing the mark.
    """
    assert mark in (X, O), "mark must be X or O"
    assert state[idx] == E, "Can only place on empty cell"

    s = list(state)
    s[idx] = mark
    return tuple(s)


def opponent_move(state: STATE) -> STATE:
    """Opponent O plays uniformly random legal move. If terminal, returns state."""
    if check_winner(state):
        return state
    acts = legal_actions(state)
    if not acts:
        return state
    return place(state, random.choice(acts), O)


def step(state: STATE, action: int) -> tuple[STATE, float, bool]:
    """Agent X acts; environment responds with O's random move.

    Returns
    -------
        next_state: STATE
            The state after the action is taken.
        reward: float
            +1 if X wins, -1 if O wins, 0 for draw or ongoing.
        done: bool
            True if the game is over, False otherwise.
    """
    # Agent acts
    assert action in legal_actions(state), "Illegal action"
    s1 = place(state, action, X)
    w = check_winner(s1)
    if w == X:
        return s1, +1.0, True
    if w == O:
        return s1, -1.0, True
    if w == "DRAW":
        return s1, 0.0, True

    # Opponent acts
    s2 = opponent_move(s1)
    w2 = check_winner(s2)
    if w2 == X:
        return s2, +1.0, True
    if w2 == O:
        return s2, -1.0, True
    if w2 == "DRAW":
        return s2, 0.0, True
    return s2, 0.0, False  # ongoing


def random_policy(state: STATE) -> int:
    """A policy that takes a random legal action using a uniform distribution."""
    acts = legal_actions(state)
    return random.choice(acts)


# def generate_policy_function(policy_dict: dict[STATE, int]) -> Callable[[STATE], int]:
#     """Create a policy function that takes the action specified in the given policy dictionary.
#     If the action is not valid, or if the state is not in the dictionary, take a random legal action.
#     """

#     def policy(state: STATE) -> int:
#         acts = legal_actions(state)
#         if state in policy_dict and policy_dict[state] in acts:
#             return policy_dict[state]
#         else:
#             return random.choice(acts)

#     return policy


def generate_e_greedy_policy_function(
    policy_dict: dict[STATE, int], e: float
) -> Callable[[STATE], int]:
    """Generate an epsilon-greedy policy function. With probability (1 - e + e/|A|), take the action specified in the policy dictionary.
    With probability e/|A|, take a random legal action.
    If there is no action specified in the policy dictionary for the given state, take a random legal action.

    Args
    ----
        policy_dict: dict[STATE, int]
            A dictionary that specifies the highest-probability action for each state.
        e: float
            The exploration rate (epsilon).

    Returns
    -------
        policy: Callable[[STATE], int]
            The epsilon-greedy policy function.
    """

    def policy(state: STATE) -> int:
        # Determine legal actions
        acts = legal_actions(state)
        if not acts:
            raise ValueError("No legal actions available.")

        # Determine favored action from policy dictionary
        favored_action = policy_dict.get(state, None)

        # If no favored action, just return a random legal action
        if favored_action is None:
            return random.choice(acts)

        # If favored action is not legal, raise an error
        if favored_action not in acts:
            raise ValueError("Favored action is not legal in the current state.")

        # Select action using e-greedy strategy
        if random.uniform(0, 1) < 1 - e + e / len(acts):
            return favored_action
        else:
            acts.remove(favored_action)
            return random.choice(acts)

    return policy


# ---------- Monte Carlo Policy Evaluation (First-Visit) ----------
def generate_episode(
    policy: Callable[[STATE], int],
) -> list[tuple[float, STATE, int]]:
    """Generate an episode following the given policy.

    Args
    ----
        policy: Callable[[STATE], int]
            The policy to follow (a function that takes a state and returns an action).

    Returns
    -------
        episode: list[tuple[float, STATE, int]]
            A list of (reward, state, action) tuples representing the episode.
    """
    episode: list[tuple[float, STATE, int]] = []
    state = empty_board()
    reward = 0.0  # Initial reward is 0 because no actions have been taken yet
    done = False
    while not done:
        action = policy(state)

        # Add the reward, state, and action for the current timestep to the episode
        episode.append((reward, state, action))

        # Determine the state and reward for the next timestep
        state, reward, done = step(state, action)

    # Add the final state and reward to the episode (no action since it's terminal)
    episode.append((reward, state, -1))  # -1 for no action

    return episode


def mc_first_visit_V(
    policy: Callable[[STATE], int], num_episodes: int
) -> defaultdict[STATE, float]:
    """Estimate the state-value function V for a given policy using the first-visit monte carlo method.
    Note that we don't actually need to track first visits because each state can only be visited once per episode in Tic-Tac-Toe.

    TODO: Don't calculate average every time; just keep a running sum and count.

    Args
    ----
        policy: Callable[[STATE], int]
            the policy to evaluate.
        num_episodes: int
            number of episodes to sample.

    Returns
    -------
        state_value_func: dict[STATE, float]
            The estimated state-value function for the given policy.
    """
    state_value_func: defaultdict[STATE, float] = defaultdict(lambda: 0.0)
    returns: defaultdict[STATE, list] = defaultdict(list)

    for i in range(num_episodes):
        print(f"Episode {i+1}/{num_episodes}", end="\r")
        episode = generate_episode(policy)

        # For each state in the episode
        for idx, step in enumerate(episode):
            state = step[1]

            # Calculate the return following the state
            returns[state].append(sum([x[0] for x in episode[idx + 1 :]]))

            # Average the returns for that state to improve the estimate of the state's value
            state_value_func[state] = np.mean(returns[state])

    return state_value_func


# def mc_exploring_starts(num_episodes: int) -> dict[STATE, int]:
#     """Monte Carlo Control with Exploring Starts to find an optimal policy.
#     Note that the starting state is always the empty board in Tic-Tac-Toe, so we don't need to do anything special for exploring starts.

#     Args
#     ----
#         num_episodes: int
#             number of episodes to sample.

#     Returns
#     -------
#         policy: dict[STATE, int]
#             The optimal policy found.
#     """

#     # Initialization
#     policy: dict[STATE, int] = {}
#     action_value_func: defaultdict[STATE, dict[int, float]] = defaultdict(
#         lambda: defaultdict(float)
#     )
#     returns: defaultdict[STATE, dict[int, list]] = defaultdict(
#         lambda: defaultdict(list)
#     )

#     for i in range(num_episodes):
#         print(f"Episode {i+1}/{num_episodes}", end="\r")
#         episode = generate_episode(generate_policy_function(policy))

#         for idx, step in enumerate(episode):
#             state, _, action = step

#             # Calculate the return following the state
#             returns[state][action].append(sum([x[1] for x in episode[idx + 1 :]]))

#             # Average the returns for that state-action pair to improve the estimate of the action's value
#             action_value_func[state][action] = np.mean(returns[state][action])

#         # Update the policy to be greedy with respect to the current action-value function
#         for step in episode:
#             state = step[0]

#     return policy


def mc_control_e_greedy(num_episodes: int, epsilon: float) -> Callable[[STATE], int]:
    """Monte Carlo Control with Epsilon-Greedy Policy to find an optimal policy."""

    # Initialization
    policy_dict: dict[STATE, int] = {}
    action_value_func: defaultdict[STATE, dict[int, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    returns: defaultdict[STATE, dict[int, list]] = defaultdict(
        lambda: defaultdict(list)
    )

    for i in range(num_episodes):
        print(f"Episode {i+1}/{num_episodes}", end="\r")
        episode = generate_episode(
            generate_e_greedy_policy_function(policy_dict, epsilon)
        )

        for idx, step in enumerate(episode):
            _, state, action = step

            # Calculate the return following the state
            returns[state][action].append(sum([x[0] for x in episode[idx + 1 :]]))

            # Average the returns for that state-action pair to improve the estimate of the action's value
            action_value_func[state][action] = np.mean(returns[state][action])

        # Update the policy to be greedy with respect to the current action-value function
        for step in episode:
            _, state, action = step

            best_action = None
            best_value = None
            for a, v in action_value_func[state].items():
                if best_value is None or v > best_value:
                    best_value = v
                    best_action = a
            assert (
                best_action is not None
            ), "There are no actions in the action-value function for the given state."
            policy_dict[state] = best_action

    return generate_e_greedy_policy_function(policy_dict, epsilon)


# ---------- One-step Improvement using V ----------
def greedy_one_step_with_V(state, V):
    # TODO: This one too if you are a graduate student
    pass


def improved_policy(V):
    def pi(s):
        return greedy_one_step_with_V(s, V)

    return pi


# ---------- Evaluation ----------
def play_many(policy, n=10000):
    wins = draws = losses = 0
    for _ in range(n):
        s = empty_board()
        done = False
        while not done:
            a = policy(s)
            s, r, done = step(s, a)
        if r > 0:
            wins += 1
        elif r < 0:
            losses += 1
        else:
            draws += 1
    return wins / n, draws / n, losses / n


if __name__ == "__main__":
    print("Estimating V under random policy...")
    V = mc_first_visit_V(random_policy, 10000)
    v_empty = V.get(empty_board(), 0.0)
    print("V_random(empty) ≈", round(v_empty, 4))
    print("V:", V.get((X, E, X, E, O, E, E, E, O), 0.0))  # Example state

    print("Evaluating random vs random:")
    w, d, l = play_many(random_policy, 10000)
    print(f"Random policy as X vs random O: win={w:.3f}, draw={d:.3f}, loss={l:.3f}")

    print(
        "Performing Monte Carlo Control to find optimal policy against random opponent..."
    )
    improved_policy = mc_control_e_greedy(10000, 0.1)

    print("Evaluating improved policy vs random:")
    w, d, l = play_many(improved_policy, 10000)
    print(f"Improved policy as X vs random O: win={w:.3f}, draw={d:.3f}, loss={l:.3f}")

    # pi1 = improved_policy(V)
    # print("Evaluating improved policy:")
    # w, d, l = play_many(pi1, 10000)
    # print(f"Improved policy as X vs random O: win={w:.3f}, draw={d:.3f}, loss={l:.3f}")

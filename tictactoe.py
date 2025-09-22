"""Tic-Tac-Toe environment and Monte Carlo RL algorithms."""

from typing import Callable
import random
import pickle
from collections import defaultdict
import numpy as np

random.seed(42)
np.random.seed(42)

# players and empty
X, O, E = "X", "O", " "

# Immutable state configuration
STATE = tuple[str, ...]


def empty_board() -> STATE:
    """Return an empty Tic-Tac-Toe board."""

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


def human_move(state: STATE) -> STATE:
    """Human chooses the move for O. If terminal, returns state."""
    if check_winner(state):
        return state
    acts = legal_actions(state)
    if not acts:
        return state

    # Human chooses a move
    while True:
        try:
            human_choice = int(input("Enter your move (1-9): ")) - 1
            if human_choice not in acts:
                raise ValueError("Invalid move.")
            break
        except ValueError as e:
            print(e)

    return place(state, human_choice, O)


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


def print_board(state: STATE) -> None:
    """Print the board in a human-readable format."""

    for i in range(3):
        print("|".join(state[3 * i : 3 * i + 3]))
        if i < 2:
            print("-----")


def step_with_human_opponent(state: STATE, action: int) -> tuple[STATE, float, bool]:
    """Agent X acts; environment responds with a human's move.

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
    print_board(s1)
    w = check_winner(s1)
    if w == X:
        return s1, +1.0, True
    if w == O:
        return s1, -1.0, True
    if w == "DRAW":
        return s1, 0.0, True

    # Opponent acts
    s2 = human_move(s1)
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


def generate_deterministic_policy_function(
    policy_dict: dict[STATE, int],
) -> Callable[[STATE], int]:
    """Create a policy function that takes the action specified in the given policy dictionary.
    If the policy dictionary is not defined for the given state, take a random legal action.
    """

    def policy(state: STATE) -> int:
        # Determine legal actions
        acts = legal_actions(state)
        if not acts:
            raise ValueError("No legal actions available.")

        # Determine chosen action from policy dictionary
        chosen_action = policy_dict.get(state, None)

        # If no chosen action, just return a random legal action
        if chosen_action is None:
            return random.choice(acts)

        # If chosen action is not legal, raise an error
        if chosen_action not in acts:
            raise ValueError("Chosen action is not legal in the current state.")

        return chosen_action

    return policy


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


# ---------- Monte Carlo Evaluation and Control ----------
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


def mc_first_visit_v(
    policy: Callable[[STATE], int], num_episodes: int
) -> defaultdict[STATE, float]:
    """Estimate the state-value function V for a given policy using the first-visit monte carlo method.
    Note that we don't actually need to track first visits because each state can only be visited once per episode in Tic-Tac-Toe.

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
    # Returns is a mapping from state to (sum of returns, count of returns) for fast average calculation
    returns: defaultdict[STATE, tuple[float, int]] = defaultdict(lambda: (0.0, 0))

    for i in range(num_episodes):
        print(f"Episode {i+1}/{num_episodes}", end="\r")
        episode = generate_episode(policy)

        # For each state in the episode
        for idx, step in enumerate(episode):
            state = step[1]

            # Calculate the return following the state
            prev_sum, prev_count = returns[state]
            returns[state] = (
                prev_sum + sum([x[0] for x in episode[idx + 1 :]]),
                prev_count + 1,
            )

            # Average the returns for that state to improve the estimate of the state's value
            state_value_func[state] = returns[state][0] / returns[state][1]

    return state_value_func


def mc_control_e_greedy(num_episodes: int, epsilon: float) -> dict[STATE, int]:
    """Monte Carlo Control with Epsilon-Greedy Policy to find an optimal policy.

    Args
    ----
        num_episodes: int
            The number of episodes to run.
        epsilon: float
            The exploration rate for the epsilon-greedy policy.

    Returns
    -------
        dict[STATE, int]
            The optimal policy found by the algorithm.
    """
    policy_dict: dict[STATE, int] = {}
    action_value_func: defaultdict[STATE, dict[int, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    # Returns is a mapping from state, action to (sum of returns, count of returns) for fast average calculation
    returns: defaultdict[STATE, dict[int, tuple[float, int]]] = defaultdict(
        lambda: defaultdict(lambda: (0.0, 0))
    )

    for i in range(num_episodes):
        print(f"Episode {i+1}/{num_episodes}", end="\r")
        episode = generate_episode(
            generate_e_greedy_policy_function(policy_dict, epsilon)
        )

        for idx, step in enumerate(episode):
            _, state, action = step

            # Calculate the return following the state
            prev_sum, prev_count = returns[state][action]
            returns[state][action] = (
                prev_sum + sum([x[0] for x in episode[idx + 1 :]]),
                prev_count + 1,
            )

            # Average the returns for that state-action pair to improve the estimate of the action's value
            action_value_func[state][action] = (
                returns[state][action][0] / returns[state][action][1]
            )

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

    return policy_dict


# ---------- Evaluation ----------
def play_many(policy: Callable[[STATE], int], n: int) -> tuple[float, float, float]:
    """Play many games using the given policy for X against a random O.

    Args
    ----
        policy: Callable[[STATE], int]
            The policy to evaluate.
        n: int
            The number of games to play.

    Returns
    -------
        tuple[float, float, float]
            A tuple containing the win rate, draw rate, and loss rate.
    """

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


def play_against_human(policy: Callable[[STATE], int]) -> None:
    """Play a game against a human using the given policy for X."""
    s = empty_board()
    done = False
    while not done:
        a = policy(s)
        s, r, done = step_with_human_opponent(s, a)
    if r > 0:
        print("AI wins!")
    elif r < 0:
        print("You win!")
    else:
        print("It's a draw!")


def demo() -> None:
    """Run a demo of the functionality of this repo."""

    # Test states
    s1 = (E, E, E, E, X, E, E, O, E)
    s2 = (O, E, E, E, X, E, E, O, X)
    s3 = (O, E, X, E, X, E, O, O, X)
    test_states = [empty_board(), s1, s2, s3]

    print("Estimating V under random policy...")
    v_random = mc_first_visit_v(random_policy, 50000)
    print()
    for state in test_states:
        print("\nV_random for ")
        print_board(state)
        print("≈", round(v_random.get(state, 0.0), 4))

    print("\nEvaluating random vs random:")
    w, d, l = play_many(random_policy, 10000)
    print(f"Random policy as X vs random O: win={w:.3f}, draw={d:.3f}, loss={l:.3f}")

    print(
        "\nPerforming Monte Carlo Control to attempt to find an improved policy against random opponent..."
    )
    improved_policy_dict = mc_control_e_greedy(100000, 0.1)
    print("Length of policy dictionary:", len(improved_policy_dict))
    improved_policy = generate_deterministic_policy_function(improved_policy_dict)

    print("\nEstimating V under improved policy...")
    v_improved = mc_first_visit_v(improved_policy, 50000)
    print()
    for state in test_states:
        print("\nV_improved for ")
        print_board(state)
        print("≈", round(v_improved.get(state, 0.0), 4))

    print("\nEvaluating improved policy vs random:")
    w, d, l = play_many(improved_policy, 10000)
    print(f"Improved policy as X vs random O: win={w:.3f}, draw={d:.3f}, loss={l:.3f}")

    print("\nCan you beat the AI?")
    play_against_human(improved_policy)


def generate_policy_and_save(
    num_iterations: int, exploration_rate: float, filename: str
) -> None:
    """Generate a policy using Monte Carlo Control and save it to a file.

    Args
    ----
        num_iterations: int
            The number of episodes to run.
        exploration_rate: float
            The exploration rate for the epsilon-greedy policy.
        filename: str
            The filename to save the policy dictionary to.
    """
    policy_dict = mc_control_e_greedy(num_iterations, exploration_rate)
    with open(filename, "wb") as f:
        pickle.dump(policy_dict, f)
    print(f"Policy saved to {filename}. Dictionary length: {len(policy_dict)}")


def load_policy_and_play(filename: str) -> None:
    """Load a policy from a file and play against a human.

    Args
    ----
        filename: str
            The filename to load the policy dictionary from.
    """
    with open(filename, "rb") as f:
        policy_dict = pickle.load(f)
    policy = generate_deterministic_policy_function(policy_dict)
    play_against_human(policy)


if __name__ == "__main__":
    demo()
    # generate_policy_and_save(1000000, 0.1, "optimal_policy.pkl")
    # load_policy_and_play("optimal_policy.pkl")

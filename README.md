# Tic Tac Toe

This repository contains code that enables an RL agent to learn tic tac toe through a Monte Carlo Control algorithm.

## Installation

Clone the repository.
```
git clone https://gitlab.com/jftaggart02/tic-tac-toe.git
```

Install dependencies in a virtual environment.
```
cd ./tic-tac-toe
python3 -m venv venv
. ./venv/bin/activate
pip install -r ./requirements.txt
```

## Usage

First, ensure the `test_all` function is the only one that's uncommented inside `if __name__ == "__main__":`. Then, run `tictactoe.py`.

The program output should look like this:
```
Estimating V under random policy...
V_random(empty) ≈ 0.2962

Evaluating random vs random:
Random policy as X vs random O: win=0.586, draw=0.130, loss=0.283

Performing Monte Carlo Control to attempt to find optimal policy against random opponent...
Length of policy dictionary: 3104

Evaluating optimal policy vs random:
Optimal policy as X vs random O: win=0.991, draw=0.009, loss=0.000

Can you beat the AI?
 | | 
-----
 |X| 
-----
 | | 
Enter your move (1-9):
```

Feel free to try to beat the AI!

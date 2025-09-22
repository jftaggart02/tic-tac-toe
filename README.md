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

First, ensure the `demo` function is the only one that's uncommented inside `if __name__ == "__main__":`. Then, run `python tictactoe.py`.

The program output should look like this:
```
Estimating V under random policy...
Episode 50000/50000

V_random for 
 | | 
-----
 | | 
-----
 | | 
≈ 0.2962

V_random for 
 | | 
-----
 |X| 
-----
 |O| 
≈ 0.5906

V_random for 
O| | 
-----
 |X| 
-----
 |O|X
≈ 0.4194

V_random for 
O| |X
-----
 |X| 
-----
O|O|X
≈ 0.3103

Evaluating random vs random:
Random policy as X vs random O: win=0.586, draw=0.130, loss=0.283

Performing Monte Carlo Control to attempt to find an improved policy against random opponent...
Length of policy dictionary: 3104

Estimating V under improved policy...
Episode 50000/50000

V_improved for 
 | | 
-----
 | | 
-----
 | | 
≈ 0.9898

V_improved for 
 | | 
-----
 |X| 
-----
 |O| 
≈ 1.0

V_improved for 
O| | 
-----
 |X| 
-----
 |O|X
≈ 1.0

V_improved for 
O| |X
-----
 |X| 
-----
O|O|X
≈ 1.0

Evaluating improved policy vs random:
Improved policy as X vs random O: win=0.989, draw=0.011, loss=0.000

Can you beat the AI?
 | | 
-----
 |X| 
-----
 | | 
Enter your move (1-9):
```

Feel free to try to beat the AI! Note: if you play any of the edges (spots 2, 4, 6, and 8) for your first move, it appears you are guaranteed to lose! 

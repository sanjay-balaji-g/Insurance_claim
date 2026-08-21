import numpy as np 
import random 
from time import sleep

from sympy import evaluate 
 # Creates an empty board 
def create_board(): 
    return(np.array([[0, 0, 0], 
                     [0, 0, 0], 
                     [0, 0, 0]])) 
 # Check for empty places on board 
def possibilities(board): 
    l = [ ] 
    for i in range(len(board)): 
        for j in range(len(board)):
            if board[i][j] == 0: 
                l.append((i, j)) 
    return(l) 
def random_place(board, player): 
    selection = possibilities(board) 
    current_loc = random.choice(selection) 
    board[current_loc] = player 
    return(board) 
def row_win(board, player): 
    for x in range(len(board)): 
        win = True 
        for y in range(len(board)): 
            if board[x, y] != player: 
                win = False 
                continue 
        if win == True: 
            return(win) 
    return(win) 
def col_win(board, player): 
    for x in range(len(board)): 
        win = True 
        for y in range(len(board)): 
            if board[y][x] != player: 
                win = False 
                continue 
        if win == True: 
            return(win) 
    return(win)
def play_game(): 
    board, winner, counter = create_board(), 0, 1 
    print(board) 
    sleep(2) 
    while winner == 0: 
        for player in [1, 2]: 
            board = random_place(board, player) 
            print("Board after " + str(counter) + " move") 
            print(board) 
            sleep(2) 
            counter += 1 
            winner = evaluate(board) 
            if winner != 0: 
                break 
    return(winner) 
   
# Driver Code 
print("Winner is: " + str(play_game()))
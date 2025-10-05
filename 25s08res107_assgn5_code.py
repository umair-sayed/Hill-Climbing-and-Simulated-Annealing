"""
ECS5201 - ARTIFICIAL INTELLIGENCE LAB
ASSIGNMENT-5: Hill Climbing and Simulated Annealing
Date: October 05, 2025
Roll Number: 25s08res107
Name: Mohammad Umair
"""

import time
import math
import random
from typing import List, Tuple, Dict, Optional
import copy

class PuzzleState:
    """Represents a state in the 8-puzzle problem"""
    
    def __init__(self, board: List[List[int]], parent=None, move=None, depth=0):
        self.board = board
        self.parent = parent
        self.move = move  # The move that led to this state
        self.depth = depth
        self.size = len(board)
        
    def __eq__(self, other):
        return self.board == other.board
    
    def __hash__(self):
        return hash(str(self.board))
    
    def __str__(self):
        return '\n'.join([' '.join(map(str, row)) for row in self.board])
    
    def find_blank(self) -> Tuple[int, int]:
        """Find the position of the blank tile (0)"""
        for i in range(self.size):
            for j in range(self.size):
                if self.board[i][j] == 0:
                    return i, j
        return -1, -1
    
    def get_neighbors(self) -> List['PuzzleState']:
        """Generate all possible neighbor states by moving the blank tile"""
        neighbors = []
        i, j = self.find_blank()
        moves = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # Right, Down, Left, Up
        
        for dx, dy in moves:
            new_i, new_j = i + dx, j + dy
            if 0 <= new_i < self.size and 0 <= new_j < self.size:
                # Create new board by swapping blank with neighbor
                new_board = copy.deepcopy(self.board)
                new_board[i][j], new_board[new_i][new_j] = new_board[new_i][new_j], new_board[i][j]
                
                move_direction = ""
                if dx == 0 and dy == 1: move_direction = "RIGHT"
                elif dx == 1 and dy == 0: move_direction = "DOWN"
                elif dx == 0 and dy == -1: move_direction = "LEFT"
                elif dx == -1 and dy == 0: move_direction = "UP"
                
                neighbors.append(PuzzleState(new_board, self, move_direction, self.depth + 1))
        
        return neighbors

class EightPuzzleSolver:
    """Solver for 8-puzzle problem using Hill Climbing and Simulated Annealing"""
    
    def __init__(self, start_state: List[List[int]], goal_state: List[List[int]]):
        self.start = PuzzleState(start_state)
        self.goal = PuzzleState(goal_state)
        self.states_explored = 0
        self.execution_time = 0
        
    def h1_displaced_tiles(self, state: PuzzleState) -> int:
        """
        Heuristic 1: Number of tiles displaced from their goal positions
        This heuristic is ADMISSIBLE as it never overestimates the cost
        """
        count = 0
        for i in range(state.size):
            for j in range(state.size):
                if state.board[i][j] != 0 and state.board[i][j] != self.goal.board[i][j]:
                    count += 1
        return count
    
    def h2_manhattan_distance(self, state: PuzzleState) -> int:
        """
        Heuristic 2: Sum of Manhattan distances of each tile from its goal position
        This heuristic is ADMISSIBLE as it never overestimates the actual cost
        """
        distance = 0
        goal_positions = {}
        
        # Create mapping of tile values to their goal positions
        for i in range(self.goal.size):
            for j in range(self.goal.size):
                goal_positions[self.goal.board[i][j]] = (i, j)
        
        # Calculate Manhattan distance for each tile
        for i in range(state.size):
            for j in range(state.size):
                tile = state.board[i][j]
                if tile != 0:  # Don't count blank tile
                    goal_i, goal_j = goal_positions[tile]
                    distance += abs(i - goal_i) + abs(j - goal_j)
        
        return distance
    
    def h3_combined(self, state: PuzzleState) -> int:
        """
        Heuristic 3: Combination of h1 and h2 (h1 * h2)
        This heuristic is NOT ADMISSIBLE as it can overestimate the cost
        """
        return self.h1_displaced_tiles(state) * self.h2_manhattan_distance(state)
    
    def h4_manhattan_with_blank(self, state: PuzzleState) -> int:
        """
        Heuristic 4: Manhattan distance including blank tile
        This treats blank as another tile that needs to be in correct position
        """
        distance = 0
        goal_positions = {}
        
        # Create mapping including blank tile (0)
        for i in range(self.goal.size):
            for j in range(self.goal.size):
                goal_positions[self.goal.board[i][j]] = (i, j)
        
        # Calculate Manhattan distance for all tiles including blank
        for i in range(state.size):
            for j in range(state.size):
                tile = state.board[i][j]
                goal_i, goal_j = goal_positions[tile]
                distance += abs(i - goal_i) + abs(j - goal_j)
        
        return distance
    
    def is_goal(self, state: PuzzleState) -> bool:
        """Check if current state is the goal state"""
        return state.board == self.goal.board
    
    def reconstruct_path(self, state: PuzzleState) -> List[PuzzleState]:
        """Reconstruct the path from start to goal"""
        path = []
        current = state
        while current:
            path.append(current)
            current = current.parent
        return path[::-1]  # Reverse to get start to goal
    
    def hill_climbing(self, heuristic_func, max_iterations=1000) -> Dict:
        """
        Hill Climbing Search Algorithm for 8-puzzle
        
        Characteristics:
        - Local search algorithm
        - Always moves to better neighboring states
        - Can get stuck in local optima
        - No guarantee of finding global optimum
        """
        start_time = time.time()
        self.states_explored = 0
        
        current_state = self.start
        current_cost = heuristic_func(current_state)
        path = [current_state]
        
        print("Starting Hill Climbing Search...")
        print(f"Initial state cost (h={heuristic_func.__name__}): {current_cost}")
        
        for iteration in range(max_iterations):
            self.states_explored += 1
            
            # Check if goal reached
            if self.is_goal(current_state):
                self.execution_time = time.time() - start_time
                return {
                    'success': True,
                    'start_state': self.start,
                    'goal_state': self.goal,
                    'states_explored': self.states_explored,
                    'optimal_path_length': len(path),
                    'optimal_path': path,
                    'optimal_cost': current_cost,
                    'execution_time': self.execution_time,
                    'heuristic': heuristic_func.__name__
                }
            
            # Generate all neighbors and find the best one
            neighbors = current_state.get_neighbors()
            best_neighbor = None
            best_cost = float('inf')
            
            for neighbor in neighbors:
                neighbor_cost = heuristic_func(neighbor)
                if neighbor_cost < best_cost:
                    best_cost = neighbor_cost
                    best_neighbor = neighbor
            
            # If no better neighbor found, we're stuck in local optimum
            if best_cost >= current_cost:
                self.execution_time = time.time() - start_time
                return {
                    'success': False,
                    'start_state': self.start,
                    'goal_state': self.goal,
                    'states_explored': self.states_explored,
                    'execution_time': self.execution_time,
                    'final_cost': current_cost,
                    'best_cost': best_cost,
                    'heuristic': heuristic_func.__name__,
                    'message': 'Stuck in local optimum - no better neighbors found'
                }
            
            # Move to the best neighbor
            current_state = best_neighbor
            current_cost = best_cost
            path.append(current_state)
            
            if iteration % 50 == 0:
                print(f"Iteration {iteration}: Cost = {current_cost}")
        
        self.execution_time = time.time() - start_time
        return {
            'success': False,
            'start_state': self.start,
            'goal_state': self.goal,
            'states_explored': self.states_explored,
            'execution_time': self.execution_time,
            'final_cost': current_cost,
            'heuristic': heuristic_func.__name__,
            'message': f'Maximum iterations ({max_iterations}) reached'
        }
    
    def simulated_annealing(self, heuristic_func, initial_temp=1000, 
                          cooling_rate=0.95, min_temp=0.1, max_iterations=5000) -> Dict:
        """
        Simulated Annealing Search Algorithm for 8-puzzle
        
        Characteristics:
        - Probabilistic global optimization
        - Can escape local optima by accepting worse moves
        - Convergence to global optimum with proper cooling schedule
        """
        start_time = time.time()
        self.states_explored = 0
        
        current_state = self.start
        current_cost = heuristic_func(current_state)
        temperature = initial_temp
        path = [current_state]
        
        print("Starting Simulated Annealing Search...")
        print(f"Initial temperature: {initial_temp}, Cooling rate: {cooling_rate}")
        print(f"Initial state cost (h={heuristic_func.__name__}): {current_cost}")
        
        for iteration in range(max_iterations):
            self.states_explored += 1
            
            # Check if goal reached
            if self.is_goal(current_state):
                self.execution_time = time.time() - start_time
                return {
                    'success': True,
                    'start_state': self.start,
                    'goal_state': self.goal,
                    'states_explored': self.states_explored,
                    'optimal_path_length': len(path),
                    'optimal_path': path,
                    'optimal_cost': current_cost,
                    'execution_time': self.execution_time,
                    'heuristic': heuristic_func.__name__,
                    'initial_temperature': initial_temp,
                    'final_temperature': temperature,
                    'cooling_function': 'exponential'
                }
            
            # Check if temperature is too low
            if temperature < min_temp:
                self.execution_time = time.time() - start_time
                return {
                    'success': False,
                    'start_state': self.start,
                    'goal_state': self.goal,
                    'states_explored': self.states_explored,
                    'execution_time': self.execution_time,
                    'final_cost': current_cost,
                    'heuristic': heuristic_func.__name__,
                    'initial_temperature': initial_temp,
                    'final_temperature': temperature,
                    'message': 'Temperature below minimum threshold'
                }
            
            # Generate random neighbor
            neighbors = current_state.get_neighbors()
            if not neighbors:
                break
                
            next_state = random.choice(neighbors)
            next_cost = heuristic_func(next_state)
            
            # Calculate cost difference
            cost_difference = next_cost - current_cost
            
            # If neighbor is better, always accept
            if cost_difference < 0:
                current_state = next_state
                current_cost = next_cost
                path.append(current_state)
            else:
                # If neighbor is worse, accept with probability based on temperature
                probability = math.exp(-cost_difference / temperature)
                if random.random() < probability:
                    current_state = next_state
                    current_cost = next_cost
                    path.append(current_state)
            
            # Cool down temperature
            temperature *= cooling_rate
            
            if iteration % 500 == 0:
                print(f"Iteration {iteration}: Cost = {current_cost}, Temp = {temperature:.4f}")
        
        self.execution_time = time.time() - start_time
        return {
            'success': False,
            'start_state': self.start,
            'goal_state': self.goal,
            'states_explored': self.states_explored,
            'execution_time': self.execution_time,
            'final_cost': current_cost,
            'heuristic': heuristic_func.__name__,
            'initial_temperature': initial_temp,
            'final_temperature': temperature,
            'message': f'Maximum iterations ({max_iterations}) reached'
        }
    
    def print_results(self, results: Dict, algorithm_name: str):
        """Print formatted results"""
        print("\n" + "="*80)
        print(f"{algorithm_name.upper()} RESULTS")
        print("="*80)
        
        if results['success']:
            print("✓ SUCCESS: Goal state reached!")
            print(f"Start State:\n{results['start_state']}")
            print(f"Goal State:\n{results['goal_state']}")
            print(f"Total states explored: {results['states_explored']}")
            print(f"Optimal path length: {results['optimal_path_length']}")
            print(f"Optimal path cost: {results['optimal_cost']}")
            print(f"Execution time: {results['execution_time']:.4f} seconds")
            print(f"Heuristic used: {results['heuristic']}")
            
            if algorithm_name == "simulated annealing":
                print(f"Initial temperature: {results['initial_temperature']}")
                print(f"Final temperature: {results['final_temperature']:.4f}")
                print(f"Cooling function: {results['cooling_function']}")
            
            # Print path (first 3 and last 3 states to avoid clutter)
            print("\nOptimal Path (showing key states):")
            path = results['optimal_path']
            if len(path) <= 6:
                for i, state in enumerate(path):
                    print(f"Step {i}: {state.move if state.move else 'START'}")
                    print(state)
                    print()
            else:
                for i in range(3):
                    print(f"Step {i}: {path[i].move if path[i].move else 'START'}")
                    print(path[i])
                    print()
                print("...")
                for i in range(len(path)-3, len(path)):
                    print(f"Step {i}: {path[i].move}")
                    print(path[i])
                    print()
        else:
            print("✗ FAILURE: Goal state not reached")
            print(f"Start State:\n{results['start_state']}")
            print(f"Goal State:\n{results['goal_state']}")
            print(f"Total states explored: {results['states_explored']}")
            print(f"Final cost: {results['final_cost']}")
            print(f"Execution time: {results['execution_time']:.4f} seconds")
            print(f"Heuristic used: {results['heuristic']}")
            print(f"Message: {results['message']}")
            
            if algorithm_name == "simulated annealing":
                print(f"Initial temperature: {results['initial_temperature']}")
                print(f"Final temperature: {results['final_temperature']:.4f}")

def read_puzzle_from_file(filename: str) -> Tuple[List[List[int]], List[List[int]]]:
    """Read start and goal states from input file"""
    try:
        with open(filename, 'r') as file:
            lines = [line.strip() for line in file if line.strip()]
        
        # Find start and goal state sections
        start_idx = None
        goal_idx = None
        
        for i, line in enumerate(lines):
            if "start state" in line.lower():
                start_idx = i
            elif "goal state" in line.lower():
                goal_idx = i
        
        if start_idx is None or goal_idx is None:
            raise ValueError("Could not find 'Start State' and 'Goal State' markers in file")
        
        # Parse start state
        start_state = []
        for i in range(start_idx + 1, goal_idx):
            if lines[i] and not lines[i].startswith('#'):
                row = []
                for char in lines[i].split():
                    if char == 'B':
                        row.append(0)
                    else:
                        row.append(int(char.replace('T', '')))
                start_state.append(row)
        
        # Parse goal state
        goal_state = []
        for i in range(goal_idx + 1, len(lines)):
            if lines[i] and not lines[i].startswith('#'):
                row = []
                for char in lines[i].split():
                    if char == 'B':
                        row.append(0)
                    else:
                        row.append(int(char.replace('T', '')))
                goal_state.append(row)
        
        return start_state, goal_state
        
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return None, None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None, None

def write_results_to_file(results: Dict, filename: str, algorithm_name: str):
    """Write results to output file"""
    try:
        with open(filename, 'w') as file:
            file.write(f"{algorithm_name.upper()} RESULTS\n")
            file.write("="*50 + "\n")
            
            if results['success']:
                file.write("STATUS: SUCCESS\n")
                file.write(f"Start State:\n{results['start_state']}\n")
                file.write(f"Goal State:\n{results['goal_state']}\n")
                file.write(f"Heuristic: {results['heuristic']}\n")
                file.write(f"Total states explored: {results['states_explored']}\n")
                file.write(f"Optimal path length: {results['optimal_path_length']}\n")
                file.write(f"Optimal path cost: {results['optimal_cost']}\n")
                file.write(f"Execution time: {results['execution_time']:.4f} seconds\n")
                
                if algorithm_name == "simulated annealing":
                    file.write(f"Initial temperature: {results['initial_temperature']}\n")
                    file.write(f"Final temperature: {results['final_temperature']:.4f}\n")
                    file.write(f"Cooling function: {results['cooling_function']}\n")
                
                file.write("\nOptimal Path:\n")
                for i, state in enumerate(results['optimal_path']):
                    file.write(f"Step {i}: {state.move if state.move else 'START'}\n")
                    file.write(f"{state}\n\n")
            else:
                file.write("STATUS: FAILURE\n")
                file.write(f"Start State:\n{results['start_state']}\n")
                file.write(f"Goal State:\n{results['goal_state']}\n")
                file.write(f"Heuristic: {results['heuristic']}\n")
                file.write(f"Total states explored: {results['states_explored']}\n")
                file.write(f"Final cost: {results['final_cost']}\n")
                file.write(f"Execution time: {results['execution_time']:.4f} seconds\n")
                file.write(f"Message: {results['message']}\n")
                
                if algorithm_name == "simulated annealing":
                    file.write(f"Initial temperature: {results['initial_temperature']}\n")
                    file.write(f"Final temperature: {results['final_temperature']:.4f}\n")
        
        print(f"Results written to {filename}")
    except Exception as e:
        print(f"Error writing to file: {e}")

def heuristic_analysis(solver: EightPuzzleSolver):
    """Analyze different heuristics and their properties"""
    print("\n" + "="*80)
    print("HEURISTIC ANALYSIS")
    print("="*80)
    
    test_state = solver.start
    
    print("Heuristic values for start state:")
    print(f"h1 (Displaced tiles): {solver.h1_displaced_tiles(test_state)}")
    print(f"h2 (Manhattan distance): {solver.h2_manhattan_distance(test_state)}")
    print(f"h3 (h1 * h2): {solver.h3_combined(test_state)}")
    print(f"h4 (Manhattan with blank): {solver.h4_manhattan_with_blank(test_state)}")
    
    print("\nAdmissibility Analysis:")
    print("h1: ADMISSIBLE - Never overestimates the actual cost")
    print("h2: ADMISSIBLE - Never overestimates the actual cost") 
    print("h3: NOT ADMISSIBLE - Can overestimate (product of two heuristics)")
    print("h4: ADMISSIBLE - Treats blank as regular tile, still never overestimates")
    
    print("\nObservations about h3 (h1 * h2):")
    print("- Can significantly overestimate the actual cost")
    print("- May lead to poor performance in search algorithms")
    print("- Not recommended for admissible heuristic requirements")
    
    print("\nObservations about including blank tile:")
    print("- Makes the heuristic more informed")
    print("- Still maintains admissibility")
    print("- May provide better guidance in some cases")

def main():
    """Main function to run the assignment experiments"""
    print("ECS5201 - ARTIFICIAL INTELLIGENCE LAB")
    print("ASSIGNMENT-5: Hill Climbing and Simulated Annealing")
    print("Date: October 04, 2025")
    print("Roll Number: 25s08res107")
    print("Name: Mohammad Umair")
    print("="*80)
    
    # Try to read from file, else use default puzzle
    start_state, goal_state = read_puzzle_from_file("input.txt")
    
    if start_state is None:
        print("Using default puzzle configuration...")
        # Default 8-puzzle configuration
        start_state = [
            [1, 2, 3],
            [4, 0, 6],
            [7, 5, 8]
        ]
        goal_state = [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 0]
        ]
    
    print("Start State:")
    for row in start_state:
        print(row)
    print("\nGoal State:")
    for row in goal_state:
        print(row)
    
    # Create solver instance
    solver = EightPuzzleSolver(start_state, goal_state)
    
    # Heuristic analysis
    heuristic_analysis(solver)
    
    # QUESTION 1: Hill Climbing
    print("\n" + "="*80)
    print("QUESTION 1: HILL CLIMBING SEARCH")
    print("="*80)
    
    # Test with h1 (displaced tiles)
    print("\n--- Hill Climbing with h1 (Displaced Tiles) ---")
    hc_results_h1 = solver.hill_climbing(solver.h1_displaced_tiles)
    solver.print_results(hc_results_h1, "hill climbing")
    write_results_to_file(hc_results_h1, "hill_climbing_h1_results.txt", "hill climbing")
    
    # Test with h2 (Manhattan distance)
    print("\n--- Hill Climbing with h2 (Manhattan Distance) ---")
    hc_results_h2 = solver.hill_climbing(solver.h2_manhattan_distance)
    solver.print_results(hc_results_h2, "hill climbing")
    write_results_to_file(hc_results_h2, "hill_climbing_h2_results.txt", "hill climbing")
    
    # QUESTION 2: Simulated Annealing
    print("\n" + "="*80)
    print("QUESTION 2: SIMULATED ANNEALING")
    print("="*80)
    
    # Test with h1 (displaced tiles)
    print("\n--- Simulated Annealing with h1 (Displaced Tiles) ---")
    sa_results_h1 = solver.simulated_annealing(
        solver.h1_displaced_tiles, 
        initial_temp=1000, 
        cooling_rate=0.95,
        max_iterations=5000
    )
    solver.print_results(sa_results_h1, "simulated annealing")
    write_results_to_file(sa_results_h1, "simulated_annealing_h1_results.txt", "simulated annealing")
    
    # Test with h2 (Manhattan distance)
    print("\n--- Simulated Annealing with h2 (Manhattan Distance) ---")
    sa_results_h2 = solver.simulated_annealing(
        solver.h2_manhattan_distance, 
        initial_temp=1000, 
        cooling_rate=0.95,
        max_iterations=5000
    )
    solver.print_results(sa_results_h2, "simulated annealing")
    write_results_to_file(sa_results_h2, "simulated_annealing_h2_results.txt", "simulated annealing")
    
    # Additional experiments with different heuristics
    print("\n" + "="*80)
    print("ADDITIONAL EXPERIMENTS")
    print("="*80)
    
    # Test with h3 (combined heuristic)
    print("\n--- Simulated Annealing with h3 (h1 * h2) ---")
    sa_results_h3 = solver.simulated_annealing(
        solver.h3_combined, 
        initial_temp=1000, 
        cooling_rate=0.95,
        max_iterations=5000
    )
    solver.print_results(sa_results_h3, "simulated annealing")
    
    # Test with h4 (Manhattan with blank)
    print("\n--- Simulated Annealing with h4 (Manhattan with Blank) ---")
    sa_results_h4 = solver.simulated_annealing(
        solver.h4_manhattan_with_blank, 
        initial_temp=1000, 
        cooling_rate=0.95,
        max_iterations=5000
    )
    solver.print_results(sa_results_h4, "simulated annealing")
    
    # Comparative analysis
    print("\n" + "="*80)
    print("COMPARATIVE ANALYSIS")
    print("="*80)
    
    print("\nKey Observations:")
    print("1. Hill Climbing often gets stuck in local optima")
    print("2. Simulated Annealing can escape local optima through probabilistic moves")
    print("3. Manhattan distance (h2) generally performs better than displaced tiles (h1)")
    print("4. Combined heuristic (h3) may overestimate and perform poorly")
    print("5. Including blank tile (h4) provides more informed search guidance")
    print("6. Simulated Annealing is more robust but computationally more expensive")
    
    print("\nEscaping Local Optima:")
    print("- Hill Climbing: Gets stuck permanently in local optima")
    print("- Simulated Annealing: Can escape via temperature-dependent probability")
    print("- Other strategies: Random restarts, beam search, genetic algorithms")

if __name__ == "__main__":
    main()
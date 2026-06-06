import random
import os
from typing import List, Tuple

class Game2048:
    """2048 game implementation.
    
    A game implementation of 2048, where players combine tiles with the same value
    to create larger numbers. The goal is to reach a tile with value 2048.
    
    Attributes:
        size (int): The dimensions of the square grid (default: 4x4).
        grid (List[List[int]]): The game board represented as a 2D list.
        score (int): The current game score.
        game_over (bool): Whether the game has ended.
    """
    
    def __init__(self, size: int = 4) -> None:
        """Initialize a new Game2048 instance.
        
        Args:
            size (int, optional): The width and height of the game grid. Defaults to 4.
        """
        self.size: int = size
        
        # Initialize the grid with all zeros (empty cells)
        self.grid: List[List[int]] = [[0] * size for _ in range(size)]
        
        self.score: int = 0
        self.game_over: bool = False
        self.reset()

    def reset(self) -> List[List[int]]:
        """Reset the game to its initial state.
        
        Clears the grid, resets the score and game_over flag, and spawns
        two random tiles to start a new game.
        
        Returns:
            List[List[int]]: The reset game grid.
        """
        self.grid = [[0] * self.size for _ in range(self.size)]
        self.score = 0
        self.game_over = False
        
        # Spawn two initial tiles
        self._spawn_tile()
        self._spawn_tile()
        
        return self.grid

    def _spawn_tile(self) -> None:
        """Add a new tile to a random empty cell on the grid.
        
        A new tile is spawned with a 90% chance of being valued at 2,
        and a 10% chance of being valued at 4. If no empty cells are available,
        the method returns without doing anything.
        """
        empty_cells: List[Tuple[int, int]] = []
        for row in range(self.size):
            for col in range(self.size):
                if self.grid[row][col] == 0:
                    empty_cells.append((row, col))
        
        if not empty_cells:
            return
        
        row, col = random.choice(empty_cells)
        
        tile_value = 2 if random.random() < 0.9 else 4
        self.grid[row][col] = tile_value

    def _compress(self, row: List[int]) -> List[int]:
        """Compress a row by moving non-zero elements to the left.
        
        Removes all zeros from the row and pads the right side with zeros
        to maintain the row length.
        
        Args:
            row (List[int]): A row of the game grid.
            
        Returns:
            List[int]: The compressed row with non-zero elements on the left.
        """
        non_zero_values = []
        for value in row:
            if value != 0:
                non_zero_values.append(value)
        
        num_zeros = self.size - len(non_zero_values)
        compressed_row = non_zero_values + [0] * num_zeros
        
        return compressed_row

    def _merge(self, row: List[int]) -> List[int]:
        """Merge adjacent identical elements in a row.
        
        Combines adjacent tiles with the same value by doubling the left tile
        and setting the right tile to zero. Updates the score accordingly.
        
        Args:
            row (List[int]): A row of the game grid.
            
        Returns:
            List[int]: The row with merged elements.
        """
        # Iterate through each position in the row
        for i in range(self.size - 1):
            current_value = row[i]
            next_value = row[i + 1]
            
            if current_value != 0 and current_value == next_value:
                merged_value = current_value * 2
                row[i] = merged_value
                
                row[i + 1] = 0
                
                self.score += merged_value
        
        return row

    def _move_row_left(self, row: List[int]) -> List[int]:
        """Execute a left move for a single row.
        
        Performs the sequence: compress -> merge -> compress to simulate
        the left move operation in the 2048 game.
        
        Args:
            row (List[int]): A row of the game grid.
            
        Returns:
            List[int]: The row after applying the left move.
        """
        # Step 1: Compress - move all non-zero values to the left
        row = self._compress(row)
        
        # Step 2: Merge - combine adjacent identical values
        row = self._merge(row)
        
        # Step 3: Compress again - fill the gaps created by merging
        row = self._compress(row)
        
        return row

    def step(self, action: int) -> Tuple[List[List[int]], int, bool]:
        """Execute a single game move.
        
        Applies the specified action to the game grid, spawns a new tile if the
        move was valid, and checks if the game is over.
        
        Args:
            action (int): The direction of movement:
                - 0: Move left
                - 1: Move up
                - 2: Move right
                - 3: Move down
                
        Returns:
            Tuple[List[List[int]], int, bool]: A tuple containing:
                - The updated game grid
                - The current score
                - A boolean indicating if the game is over
        """
        if self.game_over:
            return self.grid, self.score, True

        # Store the original grid to check if the xmove was valid
        original_grid = [row[:] for row in self.grid]
        
        # Apply the move by transforming the grid and moving rows left
        if action == 0:   # Left
            self._move_left()
        elif action == 1: # Up
            self._move_up()
        elif action == 2: # Right
            self._move_right()
        elif action == 3: # Down
            self._move_down()

        # If the grid changed, spawn a new tile and check if game is over
        grid_changed = self.grid != original_grid
        if grid_changed:
            self._spawn_tile()
            if not self._can_move():
                self.game_over = True
        
        return self.grid, self.score, self.game_over
    
    def _move_left(self) -> None:
        """Move all tiles left."""
        self.grid = [self._move_row_left(row) for row in self.grid]
    
    def _move_up(self) -> None:
        """Move all tiles up.
        
        Strategy: Transpose grid -> Move left -> Transpose back
        """
        self.grid = [list(row) for row in zip(*self.grid)]
        self.grid = [self._move_row_left(row) for row in self.grid]
        self.grid = [list(row) for row in zip(*self.grid)]
    
    def _move_right(self) -> None:
        """Move all tiles right.
        
        Strategy: Reverse each row -> Move left -> Reverse each row
        """
        self.grid = [row[::-1] for row in self.grid]
        self.grid = [self._move_row_left(row) for row in self.grid]
        self.grid = [row[::-1] for row in self.grid]
    
    def _move_down(self) -> None:
        """Move all tiles down.
        
        Strategy: Transpose -> Reverse each row -> Move left -> Reverse -> Transpose
        """
        self.grid = [list(row) for row in zip(*self.grid)]
        self.grid = [row[::-1] for row in self.grid]
        self.grid = [self._move_row_left(row) for row in self.grid]
        self.grid = [row[::-1] for row in self.grid]
        self.grid = [list(row) for row in zip(*self.grid)]

    def _can_move(self) -> bool:
        """Check if any valid move is available.
        
        Determines if the game can continue by checking for:
        - Empty cells on the grid
        - Possible merges (adjacent identical tiles)
        
        Returns:
            bool: True if at least one valid move exists, False otherwise.
        """
        for row in range(self.size):
            for col in range(self.size):
                if self.grid[row][col] == 0:
                    return True
        
        for row in range(self.size):
            for col in range(self.size - 1):
                current_value = self.grid[row][col]
                next_value = self.grid[row][col + 1]
                if current_value == next_value:
                    return True
        for col in range(self.size):
            for row in range(self.size - 1):
                current_value = self.grid[row][col]
                next_value = self.grid[row + 1][col]
                if current_value == next_value:
                    return True
        
        return False

    def render(self) -> None:
        """Display the current game state in the console.
        
        Clears the screen and prints the current grid with the score.
        Zeros are displayed as dots for better readability.
        """
        os.system('cls' if os.name == 'nt' else 'clear')
        
        print(f"Score: {self.score}")

        max_tile = max(max(row) for row in self.grid)
        cell_width = max(4, len(str(max_tile)))
        
        border_segment = "-" * (cell_width + 2)
        horizontal_border = "+" + "+".join([border_segment] * self.size) + "+"

        # Print the grid
        print(horizontal_border)
        for row in self.grid:
            formatted_cells = []
            for value in row:
                if value == 0:
                    formatted_cell = '.'
                else:
                    formatted_cell = str(value)
                formatted_cells.append(formatted_cell.rjust(cell_width))
            print("| " + " | ".join(formatted_cells) + " |")
        print(horizontal_border)
        

def main() -> None:
    """Run the interactive 2048 game.
    
    Starts a new game and provides an interactive console interface for players.
    Controls:
        - W: Move up
        - A: Move left
        - S: Move down
        - D: Move right
        - Q: Quit the game
    """
    game = Game2048()
    
    # Map keyboard input to actions: 0: Left, 1: Up, 2: Right, 3: Down
    controls = {
        'a': 0, 'w': 1, 'd': 2, 's': 3,
        'A': 0, 'W': 1, 'D': 2, 'S': 3
    }

    game.render()

    # Main game loop
    while not game.game_over:
        try:
            # Get player input
            user_input = input("Move (W/A/S/D) or Q to quit: ").strip()
            
            if user_input.lower() == 'q':
                print("Game Aborted.")
                break
            
            # Execute move if input is valid
            if user_input in controls:
                action = controls[user_input]
                grid, score, done = game.step(action)
                game.render()
                
                if done:
                    print(f"Game Over! Final Score: {score}")
            else:
                print("Invalid input. Use W, A, S, or D.")
                
        except (KeyboardInterrupt, EOFError):
            # Handle Ctrl+C or EOF
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()
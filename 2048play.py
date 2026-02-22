import random
import tkinter as tk
import threading
import time
from typing import List, Tuple, Optional


class Game2048:
    """Encapsulates the game logic and AI for 2048."""

    def __init__(self):
        # Initialise the board and scores
        self.size = 4
        self.board: List[List[int]] = [[0] * self.size for _ in range(self.size)]
        self.score = 0
        self.best_score = 0
        self.move_history: List[str] = []  # track AI moves for analysis
        # populate two initial tiles
        self.add_random_tile()
        self.add_random_tile()

        # Heuristic weights (tuned by experimentation).  Feel free to adjust.
        self.weight_matrix = [
            [65536, 32768, 16384, 8192],
            [512,    1024,  2048,  4096],
            [256,    128,    64,    32],
            [16,      8,     4,     2],
        ]
        self.empty_weight = 2500.0
        self.monotonicity_weight = 100.0
        self.smoothness_weight = 1.0
        self.weight_matrix_weight = 1.0

    # ------------------------------------------------------------------
    # Board manipulation helpers
    # ------------------------------------------------------------------
    def add_random_tile(self) -> None:
        """Insert a random tile (2 with 90 % probability, 4 with 10 %)."""
        empty_cells = [(r, c) for r in range(self.size) for c in range(self.size) if self.board[r][c] == 0]
        if not empty_cells:
            return
        r, c = random.choice(empty_cells)
        self.board[r][c] = 4 if random.random() < 0.1 else 2

    def reset(self) -> None:
        """Reset the game to a new random starting state."""
        self.board = [[0] * self.size for _ in range(self.size)]
        self.score = 0
        # start with two tiles
        self.add_random_tile()
        self.add_random_tile()
        self.move_history.clear()

    def move(self, direction: str) -> Tuple[bool, int]:
        """Perform a move.  Returns a tuple (moved, gained_score)."""
        moved = False
        gained_score = 0
        def compress_and_merge(line: List[int]) -> Tuple[List[int], int]:
            """Compresses a row/column left and merges equal tiles.
            Returns the new row and score gained.
            """
            new_line = [v for v in line if v != 0]
            score_gain = 0
            i = 0
            while i < len(new_line) - 1:
                if new_line[i] == new_line[i + 1]:
                    new_line[i] *= 2
                    score_gain += new_line[i]
                    del new_line[i + 1]
                    i += 1
                else:
                    i += 1
            # pad with zeros
            new_line.extend([0] * (self.size - len(new_line)))
            return new_line, score_gain

        def rotate(board: List[List[int]]) -> List[List[int]]:
            """Rotate the board clockwise."""
            return [list(row) for row in zip(*board[::-1])]

        board_before = [row[:] for row in self.board]

        # rotate board so that movement is always to the left
        rotations = 0
        if direction == 'Up':
            rotations = 0
        elif direction == 'Right':
            rotations = 1
        elif direction == 'Down':
            rotations = 2
        elif direction == 'Left':
            rotations = 3
        else:
            raise ValueError(f"Unknown direction: {direction}")

        # rotate board to align direction to left move
        for _ in range(rotations):
            self.board = rotate(self.board)
        total_gain = 0
        new_board = []
        for row in self.board:
            compressed, gain = compress_and_merge(row)
            new_board.append(compressed)
            total_gain += gain
        self.board = new_board
        # rotate back
        for _ in range((4 - rotations) % 4):
            self.board = rotate(self.board)

        if self.board != board_before:
            moved = True
        if moved:
            self.score += total_gain
            if self.score > self.best_score:
                self.best_score = self.score
        return moved, total_gain

    def can_move(self) -> bool:
        """Return True if any move is possible."""
        # any empty cell
        for row in self.board:
            if 0 in row:
                return True
        # check merges
        for r in range(self.size):
            for c in range(self.size):
                v = self.board[r][c]
                if r < self.size - 1 and v == self.board[r + 1][c]:
                    return True
                if c < self.size - 1 and v == self.board[r][c + 1]:
                    return True
        return False

    # ------------------------------------------------------------------
    # Heuristic evaluation functions
    # ------------------------------------------------------------------
    def count_empty_cells(self, board: List[List[int]]) -> int:
        return sum(1 for r in range(self.size) for c in range(self.size) if board[r][c] == 0)

    def monotonicity_score(self, board: List[List[int]]) -> float:
        best = 0
        # check monotonicity in four orientations
        rotated = [row[:] for row in board]
        for _ in range(4):
            current = 0
            # rows non‑increasing left to right
            for r in range(self.size):
                for c in range(self.size - 1):
                    if rotated[r][c] >= rotated[r][c + 1]:
                        current += 1
            # columns non‑increasing top to bottom
            for c in range(self.size):
                for r in range(self.size - 1):
                    if rotated[r][c] >= rotated[r + 1][c]:
                        current += 1
            if current > best:
                best = current
            # rotate board 90° clockwise for next orientation
            rotated = [list(row) for row in zip(*rotated[::-1])]
        return float(best)

    def smoothness_score(self, board: List[List[int]]) -> float:
        """Compute a smoothness score (lower is better).  We count the
        absolute difference between neighbouring tiles horizontally and
        vertically.  Similar tiles yield a smaller penalty.  This heuristic
        encourages grouping similar values together so that they merge
        easily【509966054342366†L118-L154】.
        """
        penalty = 0.0
        for r in range(self.size):
            for c in range(self.size):
                v = board[r][c]
                if v == 0:
                    continue
                # compare with right neighbour
                if c < self.size - 1 and board[r][c + 1] != 0:
                    penalty += abs(v - board[r][c + 1])
                # compare with down neighbour
                if r < self.size - 1 and board[r + 1][c] != 0:
                    penalty += abs(v - board[r + 1][c])
        return penalty

    def weight_matrix_score(self, board: List[List[int]]) -> float:
        """Compute a score based on a static weight matrix.  Boards with
        larger numbers in high‑weight positions earn more points,
        encouraging the largest tile to occupy a corner【509966054342366†L118-L129】.
        """
        score = 0.0
        for r in range(self.size):
            for c in range(self.size):
                score += board[r][c] * self.weight_matrix[r][c]
        return score

    def evaluate(self, board: List[List[int]]) -> float:
        """Combine heuristics into a single evaluation score."""
        empty_cells = self.count_empty_cells(board)
        mono = self.monotonicity_score(board)
        smooth = self.smoothness_score(board)
        weight = self.weight_matrix_score(board)
        # Weighted sum – adjust weights as desired
        return (
            self.empty_weight * empty_cells
            + self.monotonicity_weight * mono
            - self.smoothness_weight * smooth
            + self.weight_matrix_weight * weight
        )

    # ------------------------------------------------------------------
    # AI search
    # ------------------------------------------------------------------
    def get_available_moves(self, board: List[List[int]]) -> List[str]:
        """Return a list of valid moves for the given board."""
        moves = []
        for direction in ('Up', 'Right', 'Down', 'Left'):
            temp_board = [row[:] for row in board]
            moved, _ = self._try_move(temp_board, direction)
            if moved:
                moves.append(direction)
        return moves

    def _try_move(self, board: List[List[int]], direction: str) -> Tuple[bool, int]:
        """Attempt a move on a copied board (non‑invasive).  Returns
        (moved, gained_score).  This helper is separate from the actual
        ``move`` method because it operates on a board passed by
        reference rather than ``self.board``.
        """
        moved = False
        gained_score = 0
        def compress_and_merge(line: List[int]) -> Tuple[List[int], int]:
            new_line = [v for v in line if v != 0]
            score_gain = 0
            i = 0
            while i < len(new_line) - 1:
                if new_line[i] == new_line[i + 1]:
                    new_line[i] *= 2
                    score_gain += new_line[i]
                    del new_line[i + 1]
                    i += 1
                else:
                    i += 1
            new_line.extend([0] * (self.size - len(new_line)))
            return new_line, score_gain
        def rotate(board_: List[List[int]]) -> List[List[int]]:
            return [list(row) for row in zip(*board_[::-1])]
        # determine rotations
        rotations = 0
        if direction == 'Up':
            rotations = 0
        elif direction == 'Right':
            rotations = 1
        elif direction == 'Down':
            rotations = 2
        elif direction == 'Left':
            rotations = 3
        else:
            raise ValueError(f"Unknown direction: {direction}")
        board_before = [row[:] for row in board]
        for _ in range(rotations):
            board[:] = rotate(board)
        total_gain = 0
        new_board = []
        for row in board:
            compressed, gain = compress_and_merge(row)
            new_board.append(compressed)
            total_gain += gain
        board[:] = new_board
        for _ in range((4 - rotations) % 4):
            board[:] = rotate(board)
        if board != board_before:
            moved = True
        return moved, total_gain

    def expectimax(self, board: List[List[int]], depth: int) -> float:
        """Expectimax search with depth limit.  Evaluates the expected value
        of a board by alternating between player moves and random tile
        insertions.  Only one level of chance nodes is used to keep the
        computation tractable in an interactive setting.
        """
        # terminal conditions
        if depth == 0 or not self.get_available_moves(board):
            return self.evaluate(board)
        # player (max) node
        best_value = float('-inf')
        for direction in ('Up', 'Right', 'Down', 'Left'):
            # copy the board
            new_board = [row[:] for row in board]
            moved, _ = self._try_move(new_board, direction)
            if not moved:
                continue
            value = self.expecti_chance(new_board, depth - 1)
            if value > best_value:
                best_value = value
        if best_value == float('-inf'):
            return self.evaluate(board)
        return best_value

    def expecti_chance(self, board: List[List[int]], depth: int) -> float:
        """Chance node: evaluate expectation over all possible random tile
        insertions (2 or 4 in each empty cell)."""
        empty = [(r, c) for r in range(self.size) for c in range(self.size) if board[r][c] == 0]
        if not empty:
            # no random tile can be added – simply evaluate recursively
            return self.expectimax(board, depth)
        total = 0.0
        # the random tile can be 2 or 4
        for (r, c) in empty:
            for value, prob in ((2, 0.9), (4, 0.1)):
                new_board = [row[:] for row in board]
                new_board[r][c] = value
                total += prob * self.expectimax(new_board, depth)
        # average over empty cells
        return total / len(empty)

    def get_best_move(self, depth: int = 1) -> Optional[str]:
        """Return the best move direction according to expectimax.  If no
        move is possible, returns None."""
        best_value = float('-inf')
        best_move = None
        for direction in ('Up', 'Right', 'Down', 'Left'):
            new_board = [row[:] for row in self.board]
            moved, _ = self._try_move(new_board, direction)
            if not moved:
                continue
            # evaluate using expectimax at specified depth
            value = self.expecti_chance(new_board, depth)
            if value > best_value:
                best_value = value
                best_move = direction
        return best_move


class GameUI:
    """Graphical interface for the 2048 game and AI."""

    TILE_COLORS = {
        0:    (205, 193, 180),
        2:    (238, 228, 218),
        4:    (237, 224, 200),
        8:    (242, 177, 121),
        16:   (245, 149, 99),
        32:   (246, 124, 95),
        64:   (246, 94, 59),
        128:  (237, 207, 114),
        256:  (237, 204, 97),
        512:  (237, 200, 80),
        1024: (237, 197, 63),
        2048: (237, 194, 46),
        4096: (60, 58, 50),
        8192: (60, 58, 50),
    }
    FONT_COLOR = {
        2:    (119, 110, 101),
        4:    (119, 110, 101),
        8:    (249, 246, 242),
        16:   (249, 246, 242),
        32:   (249, 246, 242),
        64:   (249, 246, 242),
        128:  (249, 246, 242),
        256:  (249, 246, 242),
        512:  (249, 246, 242),
        1024: (249, 246, 242),
        2048: (249, 246, 242),
        4096: (249, 246, 242),
        8192: (249, 246, 242),
    }

    def __init__(self, root: tk.Tk, game: Game2048):
        self.root = root
        self.game = game
        self.cell_size = 100
        self.padding = 10
        self.auto_play_enabled = False
        # Set up UI elements
        self.root.title("2048 AI Game")
        self.root.resizable(False, False)
        canvas_width = self.game.size * self.cell_size + (self.game.size + 1) * self.padding
        canvas_height = canvas_width + 100  # additional space for score display
        self.canvas = tk.Canvas(self.root, width=canvas_width, height=canvas_height, bg='#bbada0')
        self.canvas.pack()
        self.draw()
        # Bind keys
        self.root.bind('<Up>', self.on_up)
        self.root.bind('<Down>', self.on_down)
        self.root.bind('<Left>', self.on_left)
        self.root.bind('<Right>', self.on_right)
        self.root.bind('a', self.toggle_autoplay)
        self.root.bind('A', self.toggle_autoplay)
        self.root.bind('n', self.new_game)
        self.root.bind('N', self.new_game)
        # Start auto‑play loop if needed
        self.auto_play_delay = 200  # milliseconds between AI moves

    def draw(self) -> None:
        """Redraw the entire UI (board and score)."""
        self.canvas.delete('all')
        # Draw score and best score
        self.canvas.create_text(
            self.padding,
            30,
            anchor='w',
            text=f"Score: {self.game.score}",
            font=('Helvetica', 24, 'bold'),
            fill='#eee4da'
        )
        self.canvas.create_text(
            self.canvas.winfo_reqwidth() - self.padding,
            30,
            anchor='e',
            text=f"Best: {self.game.best_score}",
            font=('Helvetica', 24, 'bold'),
            fill='#eee4da'
        )
        # Draw the board background
        board_top = 60
        for r in range(self.game.size):
            for c in range(self.game.size):
                x0 = self.padding + c * (self.cell_size + self.padding)
                y0 = board_top + self.padding + r * (self.cell_size + self.padding)
                x1 = x0 + self.cell_size
                y1 = y0 + self.cell_size
                value = self.game.board[r][c]
                color = '#%02x%02x%02x' % self.TILE_COLORS.get(value, self.TILE_COLORS[8192])
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline='', width=0, tags='tile')
                if value != 0:
                    # choose appropriate text colour
                    fcolor = self.FONT_COLOR.get(value, (249, 246, 242))
                    self.canvas.create_text(
                        (x0 + x1) / 2,
                        (y0 + y1) / 2,
                        text=str(value),
                        font=('Helvetica', 24, 'bold'),
                        fill='#%02x%02x%02x' % fcolor
                    )
        # Update the window title to indicate auto‑play status
        status = 'ON' if self.auto_play_enabled else 'OFF'
        self.root.title(f"2048 AI Game – Auto‑play {status}")

    # --------------------- Event handlers ---------------------
    def new_game(self, _event=None) -> None:
        self.game.reset()
        self.auto_play_enabled = False
        self.draw()

    def toggle_autoplay(self, _event=None) -> None:
        self.auto_play_enabled = not self.auto_play_enabled
        self.draw()
        if self.auto_play_enabled:
            self.root.after(self.auto_play_delay, self.auto_play_loop)

    def on_up(self, _event=None) -> None:
        if not self.auto_play_enabled:
            moved, _ = self.game.move('Up')
            if moved:
                self.game.add_random_tile()
                self.draw()
                if not self.game.can_move():
                    self.game_over()

    def on_down(self, _event=None) -> None:
        if not self.auto_play_enabled:
            moved, _ = self.game.move('Down')
            if moved:
                self.game.add_random_tile()
                self.draw()
                if not self.game.can_move():
                    self.game_over()

    def on_left(self, _event=None) -> None:
        if not self.auto_play_enabled:
            moved, _ = self.game.move('Left')
            if moved:
                self.game.add_random_tile()
                self.draw()
                if not self.game.can_move():
                    self.game_over()

    def on_right(self, _event=None) -> None:
        if not self.auto_play_enabled:
            moved, _ = self.game.move('Right')
            if moved:
                self.game.add_random_tile()
                self.draw()
                if not self.game.can_move():
                    self.game_over()

    def game_over(self) -> None:
        """Display a game over message."""
        self.auto_play_enabled = False
        self.canvas.create_text(
            self.canvas.winfo_reqwidth() / 2,
            self.canvas.winfo_reqheight() / 2,
            text='GAME OVER',
            font=('Helvetica', 40, 'bold'),
            fill='red'
        )

    def auto_play_loop(self) -> None:
        """Loop that repeatedly makes AI moves when auto‑play is enabled."""
        if not self.auto_play_enabled:
            return
        # ask the AI for the best move.  We use depth=1 for a quick
        # calculation; increase for stronger play at the cost of speed.
        best_move = self.game.get_best_move(depth=1)
        if best_move is None:
            self.game_over()
            return
        moved, gain = self.game.move(best_move)
        if moved:
            # Record the move in the history and print it to the console
            self.game.move_history.append(best_move)
            print(f"AI move: {best_move}, score gained: {gain}, total score: {self.game.score}")
            self.game.add_random_tile()
            self.draw()
            if not self.game.can_move():
                self.game_over()
                return
        # schedule the next AI step
        if self.auto_play_enabled:
            self.root.after(self.auto_play_delay, self.auto_play_loop)


def main() -> None:
    root = tk.Tk()
    game = Game2048()
    ui = GameUI(root, game)
    root.mainloop()


if __name__ == '__main__':
    main()
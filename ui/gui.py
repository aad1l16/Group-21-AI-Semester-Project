import os
import sys
import pygame

from agents.base_agent import BaseAgent
from agents.expectimax_agent import ExpectimaxAgent
from agents.greedy_agent import GreedyAgent
from agents.q_learning_agent import QLearningAgent
from agents.random_agent import RandomAgent
from env.board import BASE, END_OF_TRACK, FINISHED, PLAYERS, SAFE_TILES, to_global_pos
from env.ludo_env import BLOCK_ACTION_OFFSET, LudoEnv

# Window & Board Geometry
WIDTH, HEIGHT = 1080, 780
BOARD_ORIGIN = (28, 56)
CELL = 46
BOARD_SIZE = CELL * 15  # 690x690

# Theme Colors
BG_COLOR = (22, 26, 33)
PANEL_BG = (33, 39, 49)
CARD_BG = (43, 50, 62)
CARD_HOVER = (56, 65, 81)
BOARD_BG = (248, 249, 250)
GRID_LINE = (182, 188, 196)
SAFE_BG = (225, 232, 240)
TEXT_LIGHT = (242, 244, 248)
TEXT_MUTED = (165, 174, 187)
ACCENT_GOLD = (255, 210, 48)
ACCENT_BLUE = (56, 139, 253)
ACCENT_GREEN = (46, 160, 67)

PLAYER_NAMES = ["Red", "Green", "Yellow", "Blue"]
PLAYER_COLORS = [
    (220, 53, 69),    # Player 0: Red (top-left)
    (40, 167, 69),    # Player 1: Green (top-right)
    (235, 180, 20),   # Player 2: Yellow (bottom-right)
    (30, 120, 225),   # Player 3: Blue (bottom-left)
]
PLAYER_LIGHT = [
    (248, 205, 210),
    (200, 238, 210),
    (252, 238, 185),
    (198, 224, 252),
]

AI_CATALOG = ["Expectimax(d=1)", "Greedy", "QLearning", "Random"]
SEAT_ROLE_OPTIONS = ["Human", "Expectimax(d=1)", "Greedy", "QLearning", "Random"]

SPEED_PRESETS: list[tuple[str, int]] = [
    ("0.25x", 1200),
    ("0.5x", 650),
    ("1x", 320),
    ("2x", 140),
    ("4x", 45),
]

OUTER_TRACK_COORDS: list[tuple[int, int]] = [
    (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
    (6, 5), (6, 4), (6, 3), (6, 2), (6, 1), (6, 0),
    (7, 0), (8, 0),
    (8, 1), (8, 2), (8, 3), (8, 4), (8, 5),
    (9, 6), (10, 6), (11, 6), (12, 6), (13, 6), (14, 6),
    (14, 7), (14, 8),
    (13, 8), (12, 8), (11, 8), (10, 8), (9, 8),
    (8, 9), (8, 10), (8, 11), (8, 12), (8, 13), (8, 14),
    (7, 14), (6, 14),
    (6, 13), (6, 12), (6, 11), (6, 10), (6, 9),
    (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    (0, 7), (0, 6),
]

HOME_STRETCH_COORDS: dict[int, list[tuple[int, int]]] = {
    0: [(1, 7), (2, 7), (3, 7), (4, 7), (5, 7)],
    1: [(7, 1), (7, 2), (7, 3), (7, 4), (7, 5)],
    2: [(13, 7), (12, 7), (11, 7), (10, 7), (9, 7)],
    3: [(7, 13), (7, 12), (7, 11), (7, 10), (7, 9)],
}

GOAL_COORDS: dict[int, tuple[float, float]] = {
    0: (6.35, 7.0),
    1: (7.0, 6.35),
    2: (7.65, 7.0),
    3: (7.0, 7.65),
}

BASE_SLOTS: dict[int, list[tuple[float, float]]] = {
    0: [(1.8, 1.8), (3.2, 1.8), (1.8, 3.2), (3.2, 3.2)],
    1: [(10.8, 1.8), (12.2, 1.8), (10.8, 3.2), (12.2, 3.2)],
    2: [(10.8, 10.8), (12.2, 10.8), (10.8, 12.2), (12.2, 12.2)],
    3: [(1.8, 10.8), (3.2, 10.8), (1.8, 12.2), (3.2, 12.2)],
}


def cell_center(col: float, row: float) -> tuple[int, int]:
    ox, oy = BOARD_ORIGIN
    return int(ox + (col + 0.5) * CELL), int(oy + (row + 0.5) * CELL)


def token_pixel_pos(player: int, token_idx: int, rel_pos: int) -> tuple[int, int]:
    if rel_pos == BASE:
        c, r = BASE_SLOTS[player][token_idx]
        return cell_center(c, r)
    if rel_pos == FINISHED:
        c, r = GOAL_COORDS[player]
        offset = (token_idx - 1.5) * 0.14
        if player in (0, 2):
            return cell_center(c, r + offset)
        return cell_center(c + offset, r)
    if rel_pos > END_OF_TRACK:
        step_idx = min(4, rel_pos - END_OF_TRACK - 1)
        c, r = HOME_STRETCH_COORDS[player][step_idx]
        return cell_center(c, r)

    g = to_global_pos(player, rel_pos)
    c, r = OUTER_TRACK_COORDS[g]
    return cell_center(c, r)


def make_agent(agent_name: str, seed: int, model_path: str = "models/q_table.pkl") -> BaseAgent:
    if agent_name == "Expectimax(d=1)":
        return ExpectimaxAgent(depth=1, seed=seed, name="Expectimax(d=1)")
    if agent_name == "Greedy":
        return GreedyAgent(seed=seed, name="Greedy")
    if agent_name == "QLearning":
        ql = QLearningAgent(epsilon=0.0, seed=seed, name="QLearning")
        if os.path.exists(model_path):
            ql.load(model_path)
        return ql
    return RandomAgent(seed=seed, name="Random")


def build_seats_from_roles(
    role_names: list[str],
    model_path: str = "models/q_table.pkl",
) -> list[BaseAgent | None]:
    """Build seat list from 4 role strings ('Human' or an AI model name)."""
    seats: list[BaseAgent | None] = []
    for p in range(PLAYERS):
        role = role_names[p]
        if role == "Human":
            seats.append(None)
        else:
            seats.append(make_agent(role, seed=10 + p, model_path=model_path))
    return seats


def build_default_seats(
    human_seat: int | None = None,
    opponent_names: list[str] | None = None,
    model_path: str = "models/q_table.pkl",
) -> list[BaseAgent | None]:
    names = opponent_names if opponent_names is not None else AI_CATALOG
    roles: list[str] = []
    ai_idx = 0
    for p in range(PLAYERS):
        if human_seat == p:
            roles.append("Human")
        else:
            roles.append(names[ai_idx % len(names)])
            ai_idx += 1
    return build_seats_from_roles(roles, model_path=model_path)


class Button:
    """Simple clickable UI button."""

    def __init__(
        self,
        rect: tuple[int, int, int, int],
        label: str,
        bg: tuple[int, int, int] = CARD_BG,
        hover_bg: tuple[int, int, int] = CARD_HOVER,
        border: tuple[int, int, int] | None = None,
        text_color: tuple[int, int, int] = TEXT_LIGHT,
    ) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.bg = bg
        self.hover_bg = hover_bg
        self.border = border
        self.text_color = text_color

    def draw(self, surface: pygame.Surface, font: pygame.font.Font, active: bool = False) -> None:
        mouse_pos = pygame.mouse.get_pos()
        is_hover = self.rect.collidepoint(mouse_pos)
        fill = ACCENT_BLUE if active else (self.hover_bg if is_hover else self.bg)
        pygame.draw.rect(surface, fill, self.rect, border_radius=8)
        if self.border or active:
            pygame.draw.rect(surface, ACCENT_GOLD if active else self.border, self.rect, 2, border_radius=8)

        txt = font.render(self.label, True, self.text_color)
        surface.blit(txt, txt.get_rect(center=self.rect.center))

    def clicked(self, pos: tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos)


class LudoGUI:
    """Multi-screen Pygame-CE Ludo Terminal: Main Menu -> Multiplayer/AI Setup -> Live Match."""

    def __init__(
        self,
        initial_screen: str = "menu",
        seats: list[BaseAgent | None] | None = None,
        step_delay_ms: int = 320,
        seed: int = 2026,
    ) -> None:
        pygame.init()
        pygame.display.set_caption("CS220 4-Player Ludo AI Terminal")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_hero = pygame.font.SysFont("segoeui", 34, bold=True)
        self.font_title = pygame.font.SysFont("segoeui", 21, bold=True)
        self.font_med = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_sm = pygame.font.SysFont("segoeui", 14)

        self.seed = seed
        self.env = LudoEnv(seed=seed)

        # Active seat roles (used for restarts and custom multiplayer setup)
        self.seat_roles: list[str] = ["Human", "Expectimax(d=1)", "Greedy", "QLearning"]
        if seats is not None:
            self.seats = seats
            self.seat_roles = ["Human" if s is None else s.name for s in seats]
        else:
            self.seats = build_seats_from_roles(AI_CATALOG)

        self.step_delay_ms = step_delay_ms

        # Screen state: "menu" | "setup_custom" | "game"
        self.screen_state = initial_screen

        # Game state
        self.paused = False
        self.pending_dice: int | None = None
        self.valid_actions: list[int] = []
        self.waiting_for_human_roll = False
        self.status_msg = "Match started."
        self.last_step_time = 0
        self.token_hitboxes: dict[tuple[int, int], tuple[int, int]] = {}

        self._init_buttons()
        if initial_screen == "game":
            self._prepare_turn_state()

    def _init_buttons(self) -> None:
        # Main Menu buttons
        cx = WIDTH // 2 - 230
        self.btn_menu_ai = Button((cx, 245, 460, 74), "1.  AI vs AI Match  (All 4 Models)", border=ACCENT_BLUE)
        self.btn_menu_multi = Button(
            (cx, 340, 460, 74), "2.  Multiplayer / Human vs AI Setup", border=ACCENT_GREEN
        )
        self.btn_menu_quit = Button((cx, 435, 460, 62), "3.  Exit", border=(120, 128, 140))

        # Custom Multiplayer Setup: Quick presets
        self.btn_preset_1h = Button((210, 185, 200, 42), "1 Human + 3 AIs", border=ACCENT_BLUE)
        self.btn_preset_2h = Button((435, 185, 200, 42), "2 Humans + 2 AIs", border=ACCENT_BLUE)
        self.btn_preset_4h = Button((660, 185, 210, 42), "4 Humans (Pass & Play)", border=ACCENT_BLUE)

        # Custom Multiplayer Setup: 4 Seat role cyclers (Red, Green, Yellow, Blue)
        self.btn_seat_role_cycles = [
            Button((430, 265 + i * 66, 440, 50), self.seat_roles[i], border=PLAYER_COLORS[i])
            for i in range(PLAYERS)
        ]

        self.btn_setup_back = Button((WIDTH // 2 - 230, 565, 210, 56), "Back to Menu", border=(130, 138, 150))
        self.btn_setup_start = Button(
            (WIDTH // 2 + 20, 565, 210, 56), "Start Match", bg=ACCENT_GREEN, hover_bg=(56, 180, 80)
        )

        # Top Bar & Game Controls
        self.btn_top_menu = Button((28, 10, 120, 36), "< Main Menu", border=(120, 128, 140))
        self.btn_top_pause = Button((160, 10, 130, 36), "Pause", border=ACCENT_GOLD)
        self.btn_top_restart = Button((302, 10, 120, 36), "Restart", border=ACCENT_BLUE)

        self.speed_buttons: list[tuple[Button, int]] = []
        for idx, (label, delay) in enumerate(SPEED_PRESETS):
            btn = Button((450 + idx * 54, 10, 50, 36), label, border=(100, 108, 120))
            self.speed_buttons.append((btn, delay))

        # Human Roll button inside sidebar
        px = BOARD_ORIGIN[0] + BOARD_SIZE + 22
        pw = WIDTH - px - 22
        self.btn_roll_dice = Button(
            (px + 18, 222, pw - 36, 46), "Roll Dice  [SPACE]", bg=ACCENT_GREEN, hover_bg=(56, 180, 80)
        )

        # Post-game modal buttons
        self.btn_over_again = Button(
            (BOARD_ORIGIN[0] + 135, 420, 190, 50), "Play Again", bg=ACCENT_GREEN, hover_bg=(56, 180, 80)
        )
        self.btn_over_menu = Button((BOARD_ORIGIN[0] + 365, 420, 190, 50), "Main Menu", border=ACCENT_BLUE)

    def start_match_with_roles(self, roles: list[str]) -> None:
        self.seed += 1
        self.seat_roles = roles[:]
        self.seats = build_seats_from_roles(self.seat_roles)
        self.env.reset(seed=self.seed)
        self.paused = False
        self.pending_dice = None
        self.valid_actions = []
        self.screen_state = "game"
        self.last_step_time = pygame.time.get_ticks()
        self._prepare_turn_state()

    def start_ai_vs_ai(self) -> None:
        self.start_match_with_roles(AI_CATALOG)
        self.status_msg = "AI vs AI: All 4 models competing!"

    def _prepare_turn_state(self) -> None:
        if self.env.done:
            return
        p = self.env.current_player
        if self.seats[p] is None:
            self.waiting_for_human_roll = True
            self.pending_dice = None
            self.valid_actions = []
            self.status_msg = f"{PLAYER_NAMES[p]} (Human) — Click 'Roll Dice' or press SPACE."
        else:
            self.waiting_for_human_roll = False

    def _roll_now(self) -> None:
        if self.env.done or self.pending_dice is not None:
            return
        self.waiting_for_human_roll = False
        self.pending_dice = self.env.roll_dice()
        self.valid_actions = self.env.get_valid_actions(dice=self.pending_dice)

        p = self.env.current_player
        who = "Human" if self.seats[p] is None else self.seats[p].name
        if not self.valid_actions:
            self.status_msg = f"{PLAYER_NAMES[p]} ({who}) rolled {self.pending_dice} — no moves."
        elif self.seats[p] is None:
            self.status_msg = f"{PLAYER_NAMES[p]} rolled {self.pending_dice}! Click a highlighted token."
        else:
            self.status_msg = f"{PLAYER_NAMES[p]} ({who}) rolled {self.pending_dice}..."
        self.last_step_time = pygame.time.get_ticks()

    def _execute_turn_step(self, action: int | None) -> None:
        if self.env.done or self.pending_dice is None:
            return
        p = self.env.current_player
        who = "Human" if self.seats[p] is None else self.seats[p].name
        dice = self.pending_dice
        self.env.step(action, dice=dice)
        self.pending_dice = None
        self.valid_actions = []
        self.last_step_time = pygame.time.get_ticks()

        if self.env.done and self.env.winner is not None:
            w = self.env.winner
            w_name = "Human" if self.seats[w] is None else self.seats[w].name
            self.status_msg = f"WINNER: {PLAYER_NAMES[w]} ({w_name}) in {self.env.turn_count} turns!"
            return

        if action is not None:
            label = f"Block {action - BLOCK_ACTION_OFFSET}" if action >= BLOCK_ACTION_OFFSET else f"Token {action}"
            self.status_msg = f"{PLAYER_NAMES[p]} ({who}) rolled {dice} -> moved {label}."
        self._prepare_turn_state()

    def _handle_human_token_click(self, pos: tuple[int, int]) -> None:
        p = self.env.current_player
        if self.env.done or self.seats[p] is not None or not self.valid_actions:
            return

        mx, my = pos
        for tok in range(4):
            cx, cy = self.token_hitboxes.get((p, tok), (-999, -999))
            if (mx - cx) ** 2 + (my - cy) ** 2 <= 22**2:
                if tok in self.valid_actions:
                    self._execute_turn_step(tok)
                    return
                if (tok + BLOCK_ACTION_OFFSET) in self.valid_actions:
                    self._execute_turn_step(tok + BLOCK_ACTION_OFFSET)
                    return
                clicked_pos = self.env.positions[p][tok]
                for act in self.valid_actions:
                    base_tok = act - BLOCK_ACTION_OFFSET if act >= BLOCK_ACTION_OFFSET else act
                    if self.env.positions[p][base_tok] == clicked_pos:
                        self._execute_turn_step(act)
                        return

    # ------------------------------------------------------------------
    # Screen 1: Main Menu
    # ------------------------------------------------------------------
    def _draw_menu_screen(self) -> None:
        self.screen.fill(BG_COLOR)
        card = pygame.Rect(WIDTH // 2 - 290, 90, 580, 470)
        pygame.draw.rect(self.screen, PANEL_BG, card, border_radius=16)
        pygame.draw.rect(self.screen, (65, 74, 90), card, 2, border_radius=16)

        title = self.font_hero.render("CS220 4-Player Ludo AI", True, TEXT_LIGHT)
        sub = self.font_sm.render(
            "Select a game mode below or press [1] / [2] on your keyboard", True, TEXT_MUTED
        )
        self.screen.blit(title, title.get_rect(center=(WIDTH // 2, 150)))
        self.screen.blit(sub, sub.get_rect(center=(WIDTH // 2, 195)))

        self.btn_menu_ai.draw(self.screen, self.font_title)
        self.btn_menu_multi.draw(self.screen, self.font_title)
        self.btn_menu_quit.draw(self.screen, self.font_med)

        footer = self.font_sm.render(
            "Supports 0-4 Human Players & Expectimax / Greedy / Q-Learning / Random AIs",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(footer, footer.get_rect(center=(WIDTH // 2, 600)))

    # ------------------------------------------------------------------
    # Screen 2: Custom Multiplayer & AI Setup
    # ------------------------------------------------------------------
    def _draw_setup_screen(self) -> None:
        self.screen.fill(BG_COLOR)
        panel = pygame.Rect(150, 65, WIDTH - 300, HEIGHT - 130)
        pygame.draw.rect(self.screen, PANEL_BG, panel, border_radius=16)
        pygame.draw.rect(self.screen, (65, 74, 90), panel, 2, border_radius=16)

        title = self.font_hero.render("Multiplayer & AI Seat Setup", True, TEXT_LIGHT)
        sub = self.font_sm.render(
            "Click any color slot below to switch between Human and AI agents", True, TEXT_MUTED
        )
        self.screen.blit(title, title.get_rect(center=(WIDTH // 2, 112)))
        self.screen.blit(sub, sub.get_rect(center=(WIDTH // 2, 150)))

        # Quick preset buttons
        self.btn_preset_1h.draw(self.screen, self.font_sm)
        self.btn_preset_2h.draw(self.screen, self.font_sm)
        self.btn_preset_4h.draw(self.screen, self.font_sm)

        # 4 Color rows (Red, Green, Yellow, Blue)
        for p in range(PLAYERS):
            row_y = 265 + p * 66
            badge = pygame.Rect(210, row_y, 195, 50)
            pygame.draw.rect(self.screen, PLAYER_COLORS[p], badge, border_radius=8)
            color_txt = self.font_title.render(f"{PLAYER_NAMES[p]} (Seat {p + 1})", True, (255, 255, 255))
            self.screen.blit(color_txt, color_txt.get_rect(center=badge.center))

            role = self.seat_roles[p]
            btn = self.btn_seat_role_cycles[p]
            btn.label = f"Human Player  (Click to change)" if role == "Human" else f"AI: {role}  (Click to change)"
            btn.draw(self.screen, self.font_med, active=(role == "Human"))

        human_count = sum(1 for r in self.seat_roles if r == "Human")
        ai_count = PLAYERS - human_count
        summary = self.font_med.render(
            f"Lineup: {human_count} Human(s)  +  {ai_count} AI Agent(s)", True, ACCENT_GOLD
        )
        self.screen.blit(summary, summary.get_rect(center=(WIDTH // 2, 535)))

        self.btn_setup_back.draw(self.screen, self.font_med)
        self.btn_setup_start.draw(self.screen, self.font_title)

    # ------------------------------------------------------------------
    # Screen 3: Active Game Screen
    # ------------------------------------------------------------------
    def _draw_top_bar(self) -> None:
        self.btn_top_menu.draw(self.screen, self.font_sm)
        self.btn_top_pause.label = "Resume" if self.paused else "Pause"
        self.btn_top_pause.draw(self.screen, self.font_sm, active=self.paused)
        self.btn_top_restart.draw(self.screen, self.font_sm)

        spd_lbl = self.font_sm.render("Speed:", True, TEXT_MUTED)
        self.screen.blit(spd_lbl, (728, 19))
        for btn, delay in self.speed_buttons:
            btn.draw(self.screen, self.font_sm, active=(self.step_delay_ms == delay))

    def _draw_board(self) -> None:
        ox, oy = BOARD_ORIGIN
        pygame.draw.rect(self.screen, BOARD_BG, (ox, oy, BOARD_SIZE, BOARD_SIZE), border_radius=8)

        yard_specs = [
            (0, 0, PLAYER_COLORS[0], PLAYER_LIGHT[0]),
            (9, 0, PLAYER_COLORS[1], PLAYER_LIGHT[1]),
            (9, 9, PLAYER_COLORS[2], PLAYER_LIGHT[2]),
            (0, 9, PLAYER_COLORS[3], PLAYER_LIGHT[3]),
        ]
        for yc, yr, main_col, light_col in yard_specs:
            pygame.draw.rect(self.screen, main_col, (ox + yc * CELL, oy + yr * CELL, 6 * CELL, 6 * CELL))
            pygame.draw.rect(
                self.screen,
                light_col,
                (ox + (yc + 1) * CELL, oy + (yr + 1) * CELL, 4 * CELL, 4 * CELL),
                border_radius=10,
            )

        start_tiles = {0: 0, 13: 1, 26: 2, 39: 3}
        for g_idx, (c, r) in enumerate(OUTER_TRACK_COORDS):
            rect = (ox + c * CELL, oy + r * CELL, CELL, CELL)
            if g_idx in start_tiles:
                pygame.draw.rect(self.screen, PLAYER_LIGHT[start_tiles[g_idx]], rect)
            elif g_idx in SAFE_TILES:
                pygame.draw.rect(self.screen, SAFE_BG, rect)
            pygame.draw.rect(self.screen, GRID_LINE, rect, 1)

            if g_idx in SAFE_TILES:
                cx, cy = cell_center(c, r)
                pygame.draw.circle(self.screen, (130, 142, 158), (cx, cy), 6, 2)

        for p, coords in HOME_STRETCH_COORDS.items():
            for c, r in coords:
                rect = (ox + c * CELL, oy + r * CELL, CELL, CELL)
                pygame.draw.rect(self.screen, PLAYER_LIGHT[p], rect)
                pygame.draw.rect(self.screen, GRID_LINE, rect, 1)

        gx, gy = ox + 6 * CELL, oy + 6 * CELL
        mid = (ox + 7.5 * CELL, oy + 7.5 * CELL)
        triangles = [
            ([(gx, gy), (gx, gy + 3 * CELL), mid], PLAYER_COLORS[0]),
            ([(gx, gy), (gx + 3 * CELL, gy), mid], PLAYER_COLORS[1]),
            ([(gx + 3 * CELL, gy), (gx + 3 * CELL, gy + 3 * CELL), mid], PLAYER_COLORS[2]),
            ([(gx, gy + 3 * CELL), (gx + 3 * CELL, gy + 3 * CELL), mid], PLAYER_COLORS[3]),
        ]
        for pts, col in triangles:
            pygame.draw.polygon(self.screen, col, pts)
            pygame.draw.polygon(self.screen, (40, 40, 40), pts, 2)

    def _draw_tokens(self) -> None:
        self.token_hitboxes.clear()
        coord_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}

        for p in range(PLAYERS):
            for tok in range(4):
                px, py = token_pixel_pos(p, tok, self.env.positions[p][tok])
                coord_groups.setdefault((px, py), []).append((p, tok))

        active_p = self.env.current_player
        selectable_tokens: set[int] = set()
        if self.seats[active_p] is None and self.valid_actions:
            for act in self.valid_actions:
                base_tok = act - BLOCK_ACTION_OFFSET if act >= BLOCK_ACTION_OFFSET else act
                target_pos = self.env.positions[active_p][base_tok]
                for tok in range(4):
                    if self.env.positions[active_p][tok] == target_pos:
                        selectable_tokens.add(tok)

        stack_offsets = [(-7, -7), (7, -7), (-7, 7), (7, 7)]
        for (bx, by), group in coord_groups.items():
            for idx, (p, tok) in enumerate(group):
                dx, dy = (0, 0) if len(group) == 1 else stack_offsets[idx % 4]
                cx, cy = bx + dx, by + dy
                self.token_hitboxes[(p, tok)] = (cx, cy)

                radius = 15 if len(group) == 1 else 12
                if p == active_p and tok in selectable_tokens:
                    pygame.draw.circle(self.screen, ACCENT_GOLD, (cx, cy), radius + 5)

                pygame.draw.circle(self.screen, (25, 25, 25), (cx, cy), radius + 2)
                pygame.draw.circle(self.screen, PLAYER_COLORS[p], (cx, cy), radius)
                pygame.draw.circle(self.screen, (255, 255, 255), (cx - 4, cy - 4), 3)

    def _draw_sidebar(self) -> None:
        px = BOARD_ORIGIN[0] + BOARD_SIZE + 22
        py = BOARD_ORIGIN[1]
        pw = WIDTH - px - 22
        ph = BOARD_SIZE

        pygame.draw.rect(self.screen, PANEL_BG, (px, py, pw, ph), border_radius=10)

        human_cnt = sum(1 for s in self.seats if s is None)
        mode_name = "AI vs AI Match" if human_cnt == 0 else f"Multiplayer ({human_cnt} Human)"
        self.screen.blit(self.font_title.render(mode_name, True, TEXT_LIGHT), (px + 18, py + 14))
        self.screen.blit(
            self.font_sm.render(
                f"Turn: {self.env.turn_count}   |   Delay: {self.step_delay_ms} ms", True, TEXT_MUTED
            ),
            (px + 18, py + 44),
        )

        # Dice card
        dice_rect = pygame.Rect(px + 18, py + 74, pw - 36, 78)
        cur_p = self.env.current_player
        pygame.draw.rect(self.screen, CARD_BG, dice_rect, border_radius=8)
        pygame.draw.rect(self.screen, PLAYER_COLORS[cur_p], dice_rect, 2, border_radius=8)

        dice_val = self.pending_dice if self.pending_dice is not None else self.env.current_dice
        dice_str = f"Dice: {dice_val if dice_val is not None else '-'}"
        cur_who = "Human" if self.seats[cur_p] is None else self.seats[cur_p].name

        self.screen.blit(self.font_title.render(dice_str, True, ACCENT_GOLD), (px + 32, py + 84))
        self.screen.blit(
            self.font_sm.render(f"Active: {PLAYER_NAMES[cur_p]} ({cur_who})", True, TEXT_LIGHT),
            (px + 32, py + 118),
        )

        if self.waiting_for_human_roll and not self.env.done:
            self.btn_roll_dice.draw(self.screen, self.font_med)

        # Player roster cards
        y_cursor = py + 226
        for p in range(PLAYERS):
            card = pygame.Rect(px + 18, y_cursor, pw - 36, 74)
            is_turn = (p == cur_p and not self.env.done)
            pygame.draw.rect(self.screen, CARD_HOVER if is_turn else CARD_BG, card, border_radius=8)
            pygame.draw.rect(self.screen, PLAYER_COLORS[p], (px + 18, y_cursor, 8, 74), border_radius=4)
            if is_turn:
                pygame.draw.rect(self.screen, ACCENT_GOLD, card, 1, border_radius=8)

            agent_label = "Human" if self.seats[p] is None else self.seats[p].name
            self.screen.blit(
                self.font_med.render(f"{PLAYER_NAMES[p]}: {agent_label}", True, TEXT_LIGHT),
                (px + 36, y_cursor + 10),
            )

            finished = sum(1 for pos in self.env.positions[p] if pos == FINISHED)
            in_base = sum(1 for pos in self.env.positions[p] if pos == BASE)
            active = 4 - finished - in_base
            self.screen.blit(
                self.font_sm.render(
                    f"Home: {finished}/4   Active: {active}   Base: {in_base}", True, TEXT_MUTED
                ),
                (px + 36, y_cursor + 40),
            )
            y_cursor += 86

        self.screen.blit(self.font_sm.render(self.status_msg[:46], True, ACCENT_GOLD), (px + 18, py + ph - 62))
        self.screen.blit(
            self.font_sm.render("Keys: [SPACE] Roll/Pause  [+/-] Speed  [ESC] Menu", True, TEXT_MUTED),
            (px + 18, py + ph - 34),
        )

    def _draw_game_over_overlay(self) -> None:
        if not self.env.done:
            return
        ox, oy = BOARD_ORIGIN
        overlay = pygame.Surface((BOARD_SIZE, BOARD_SIZE), pygame.SRCALPHA)
        overlay.fill((15, 18, 24, 200))
        self.screen.blit(overlay, (ox, oy))

        box = pygame.Rect(ox + 95, oy + 210, 500, 240)
        pygame.draw.rect(self.screen, PANEL_BG, box, border_radius=14)
        pygame.draw.rect(self.screen, ACCENT_GOLD, box, 2, border_radius=14)

        if self.env.winner is not None:
            w = self.env.winner
            w_name = "Human" if self.seats[w] is None else self.seats[w].name
            headline = f"{PLAYER_NAMES[w]} ({w_name}) Wins!"
            col = PLAYER_COLORS[w]
        else:
            headline = "Match Truncated (Turn Limit)"
            col = TEXT_LIGHT

        h_surf = self.font_hero.render(headline, True, col)
        t_surf = self.font_med.render(f"Completed in {self.env.turn_count} turns", True, TEXT_LIGHT)
        self.screen.blit(h_surf, h_surf.get_rect(center=(ox + BOARD_SIZE // 2, oy + 265)))
        self.screen.blit(t_surf, t_surf.get_rect(center=(ox + BOARD_SIZE // 2, oy + 312)))

        self.btn_over_again.draw(self.screen, self.font_med)
        self.btn_over_menu.draw(self.screen, self.font_med)

    # ------------------------------------------------------------------
    # Event & Update Loop
    # ------------------------------------------------------------------
    def _handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.QUIT:
            return False

        if self.screen_state == "menu":
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_1, pygame.K_KP1):
                    self.start_ai_vs_ai()
                elif event.key in (pygame.K_2, pygame.K_KP2):
                    self.screen_state = "setup_custom"
                elif event.key in (pygame.K_3, pygame.K_KP3, pygame.K_ESCAPE):
                    return False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.btn_menu_ai.clicked(event.pos):
                    self.start_ai_vs_ai()
                elif self.btn_menu_multi.clicked(event.pos):
                    self.screen_state = "setup_custom"
                elif self.btn_menu_quit.clicked(event.pos):
                    return False

        elif self.screen_state == "setup_custom":
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.screen_state = "menu"
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.btn_preset_1h.clicked(event.pos):
                    self.seat_roles = ["Human", "Expectimax(d=1)", "Greedy", "QLearning"]
                elif self.btn_preset_2h.clicked(event.pos):
                    self.seat_roles = ["Human", "Greedy", "Human", "Expectimax(d=1)"]
                elif self.btn_preset_4h.clicked(event.pos):
                    self.seat_roles = ["Human", "Human", "Human", "Human"]

                for p, btn in enumerate(self.btn_seat_role_cycles):
                    if btn.clicked(event.pos):
                        cur = SEAT_ROLE_OPTIONS.index(self.seat_roles[p])
                        self.seat_roles[p] = SEAT_ROLE_OPTIONS[(cur + 1) % len(SEAT_ROLE_OPTIONS)]

                if self.btn_setup_back.clicked(event.pos):
                    self.screen_state = "menu"
                elif self.btn_setup_start.clicked(event.pos):
                    self.start_match_with_roles(self.seat_roles)

        elif self.screen_state == "game":
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.screen_state = "menu"
                elif event.key == pygame.K_SPACE:
                    if self.waiting_for_human_roll and not self.env.done:
                        self._roll_now()
                    else:
                        self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.start_match_with_roles(self.seat_roles)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.step_delay_ms = max(30, self.step_delay_ms // 2)
                elif event.key == pygame.K_MINUS:
                    self.step_delay_ms = min(2000, self.step_delay_ms * 2)
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    tok = event.key - pygame.K_1
                    p = self.env.current_player
                    if self.seats[p] is None and self.valid_actions:
                        if tok in self.valid_actions:
                            self._execute_turn_step(tok)
                        elif (tok + BLOCK_ACTION_OFFSET) in self.valid_actions:
                            self._execute_turn_step(tok + BLOCK_ACTION_OFFSET)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.btn_top_menu.clicked(event.pos):
                    self.screen_state = "menu"
                    return True
                if self.btn_top_pause.clicked(event.pos):
                    self.paused = not self.paused
                    return True
                if self.btn_top_restart.clicked(event.pos):
                    self.start_match_with_roles(self.seat_roles)
                    return True

                for btn, delay in self.speed_buttons:
                    if btn.clicked(event.pos):
                        self.step_delay_ms = delay
                        return True

                if self.env.done:
                    if self.btn_over_again.clicked(event.pos):
                        self.start_match_with_roles(self.seat_roles)
                    elif self.btn_over_menu.clicked(event.pos):
                        self.screen_state = "menu"
                    return True

                if self.waiting_for_human_roll and self.btn_roll_dice.clicked(event.pos):
                    self._roll_now()
                    return True

                self._handle_human_token_click(event.pos)

        return True

    def _update_game(self) -> None:
        if self.screen_state != "game" or self.paused or self.env.done:
            return

        now = pygame.time.get_ticks()
        p = self.env.current_player

        if self.seats[p] is None:
            if self.pending_dice is not None and not self.valid_actions:
                if now - self.last_step_time >= max(500, self.step_delay_ms):
                    self._execute_turn_step(None)
            return

        if self.pending_dice is None:
            if now - self.last_step_time >= self.step_delay_ms // 2:
                self._roll_now()
        else:
            if now - self.last_step_time >= self.step_delay_ms:
                if not self.valid_actions:
                    self._execute_turn_step(None)
                else:
                    action = self.seats[p].select_action(self.env, self.valid_actions)
                    self._execute_turn_step(action)

    def run(self) -> None:
        running = True
        while running:
            for event in pygame.event.get():
                if not self._handle_event(event):
                    running = False
                    break

            self._update_game()

            if self.screen_state == "menu":
                self._draw_menu_screen()
            elif self.screen_state == "setup_custom":
                self._draw_setup_screen()
            else:
                self.screen.fill(BG_COLOR)
                self._draw_top_bar()
                self._draw_board()
                self._draw_tokens()
                self._draw_sidebar()
                self._draw_game_over_overlay()

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()
        sys.exit(0)
from tekken_8_bot.input_handler import is_escape_pressed, is_hotkey_pressed, disable_quick_edit
from tekken_8_bot.command_listener import listen_for_record_commands
import csv
import os
import json
import matplotlib.pyplot as plt
from collections import deque
from tekken_8_bot.human_game_recorder import HumanGameRecorder

pydirectinput.FAILSAFE = False

# ---------------- CONFIGURATION ---------------- #
CONFIG = {
    "monitor": {"top": 100, "left": 100, "width": 800, "height": 450},
    "resize_dim": (640, 360),
    "action_delay": 0.04,
    "punch_distance": 100,
    "kick_distance": 200,
    "danger_threshold": 10,
    "safe_health_threshold": 30,
    "finish_health_threshold": 15,
    "history_length": 10,
    "tekken_window_title": "TEKKEN™8",
    "fps_log_file": "bot_fps_log.csv",
    "combo_log_file": "bot_combo_log.csv",
    "player_colors": [((0, 120, 70), (10, 255, 255)),
                      ((170, 120, 70), (180, 255, 255))],
    "opponent_color": ((100, 150, 50), (140, 255, 255)),
    "movement_keys": ["a", "d", "s", "w"],
    "session_update_interval": 10,
    "show_live_dashboard": False,
    "debug": False,
    "bottom_attack_keys": ["i", "j"],
    "defense_reward_multiplier": 7.0,
    "knockdown_reward_multiplier": 6.0,
    "attack_detection_threshold": 100,
    "round_win_multiplier": 100.0,
    "loss_penalty_multiplier": 300.0,
    "airborne_base_multiplier": 15.0,
    "damage_taken_penalty_multiplier": 3.0,
    "aggressive_mode": True,
    "risk_caution_hp": 50,
    "ferocity_hp": 30,
    "probe_distance_enabled": False,
    "probe_cooldown": 3.0,
    "simultaneous_ju_enabled": True,
    "wall_margin": 60,
    "corner_pressure_chance": 1.0,
    "corner_pressure_aggressiveness": 1.0,
    "counter_window": 0.5,
    "lighted_counter_window": 0.7,
    "lighted_exposure_grace": 0.25,
    "counter_response_delay": 0.7,
    "counter_followup_window": 0.9,
    "counter_requires_successful_defense": True,
    "proactive_attack_independence": 1.0,
    "base_aggression": 1.0,
    "prediction_weight": 0.65,
    "interrupt_confidence_threshold": 0.25,
    "adaptive_anticipation_enabled": True,
    "anticipation_learning_rate": 0.25,
    "combo_min_length": 5,
    "max_combo_length": 8,
    "full_combo_mode": True,
    "full_combo_length": 12,
    "new_combo_min_hits": 3,
    "new_combo_discovery_points": 400,
    "crouch_defense_bias": 0.8,
    "stuck_check_frames": 15,
    "stuck_position_delta": 7,
    "unstuck_y_interval": 0.05,
    "unstuck_max_presses": 16,
    "unstuck_cooldown": 1.2,
    "fast_mode": True,
    "monitor_refresh_interval": 0.35,
    "loop_sleep": 0.005,
    "fps_log_interval": 12,
    "airborne_tracking_enabled": False,
    "simultaneous_combo_chance": 0.75,
    "motion_attack_chance": 0.7,
    "rapid_chain_chance": 1.0,
    "whiff_penalty": 1.0,
    "record_only_mode": False,  # If True, bot will only record and not press any keys
}

COMBOS = {
    "close": ["u", "i", "u"],
    "medium": ["j", "u", "k"],
    "long": ["i", "j", "k"]
}

ATTACK_KEYS = ["u", "i", "j", "k"]  # left hand, right hand, left foot, right foot
ATTACK_UNITS = {
    "u": "left_hand",
    "i": "right_hand",
    "j": "left_foot",
    "k": "right_foot",
}

# Simultaneous button combos (multiple keys held at the same time)
SIMULTANEOUS_COMBOS = [
    ("u", "i"),        # 1+2  throw / grab
    ("j", "k"),        # 3+4  special
    ("u", "k"),        # 1+4  special
    ("i", "j"),        # 2+3  special
    ("i", "k"),        # 2+4  rage-art startup
    ("u", "j"),        # 1+3  ground throw
    ("u", "i", "j"),   # 1+2+3 combo starter
    ("i", "j", "k"),   # 2+3+4 combo starter
]

RAPID_CHAIN_PATTERNS = [
    ["j", "i", "u", "k"],
    ["j", "i", "u", "k", "j"],
    ["u", "i", "j", "k"],
    ["i", "u", "j", "k"],
    ["j", "u", "i", "k"],
    ["j", "i", ("u", "k"), "j"],
    ["u", ("i", "j"), "k", "j"],
]


def _normalize_input_unit(key):
    """Normalize input so u/U, i/I, j/J, k/K map to the same attack limb."""
    if not isinstance(key, str):
        return key
    k = key.lower()
    return k if k in ATTACK_UNITS else key


def _flatten_sequence_units(sequence):
    """Yield single input units from a sequence item (supports simultaneous tuples)."""
    for item in sequence:
        if isinstance(item, (tuple, list)):
            for sub in item:
                yield _normalize_input_unit(sub)
        else:
            yield _normalize_input_unit(item)


def _get_combo_length_bounds(default_min=4, default_max=6):
    """Return combo min/max lengths, optionally forcing fixed full-combo mode."""
    if CONFIG.get("full_combo_mode", False):
        full_len = max(2, int(CONFIG.get("full_combo_length", default_max)))
        return full_len, full_len
    min_len = max(2, int(CONFIG.get("combo_min_length", default_min)))
    max_len = max(min_len, int(CONFIG.get("max_combo_length", default_max)))
    return min_len, max_len


# ================================================================
# CLASS 1: HealthBar
# ================================================================
class HealthBar:
    """
    Handles health state for both the player and opponent.
    Provides OCR/memory read placeholders and delta calculations.
    """

    def __init__(self):                          # FIX 1: was def init
        self.player_health = 100
        self.opponent_health = 100

    def read_player(self, frame):
        """Placeholder: replace with real OCR or memory read."""
        return self.player_health

    def read_opponent(self, frame):
        """Placeholder: replace with real OCR or memory read."""
        return self.opponent_health

    def get_deltas(self, frame):
        prev_player = self.player_health
        prev_opponent = self.opponent_health
        self.player_health = max(0, min(100, self.read_player(frame)))
        self.opponent_health = max(0, min(100, self.read_opponent(frame)))
        damage_taken = max(0, prev_player - self.player_health)
        damage_done = max(0, prev_opponent - self.opponent_health)
        return damage_done, damage_taken

    def is_low(self):
        return self.player_health <= CONFIG["safe_health_threshold"]

    def can_finish(self):
        return self.opponent_health <= CONFIG["finish_health_threshold"]


# ================================================================
# CLASS 2: Logger
# ================================================================
class Logger:
    """
    Handles all file-based logging: FPS records and combo/hit records.
    Ensures log files exist with correct headers on init.
    """

    def __init__(self):                          # FIX 2: was def init
        self._ensure_file(CONFIG["fps_log_file"], ["timestamp", "fps"])
        self._ensure_file(CONFIG["combo_log_file"], ["timestamp"] + list(COMBOS.keys()))

    def _ensure_file(self, path, headers):
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(headers)

    def log_fps(self, timestamp, fps):
        with open(CONFIG["fps_log_file"], "a", newline="") as f:
            csv.writer(f).writerow([timestamp, fps])

    def log_combo(self, timestamp, combo_counts):
        row = [timestamp] + [combo_counts.get(dtype, 0) for dtype in COMBOS.keys()]
        with open(CONFIG["combo_log_file"], "a", newline="") as f:
            csv.writer(f).writerow(row)

    def debug(self, msg):
        if CONFIG.get("debug", False):
            print(msg)


def _seq_to_str(seq):
    """Encode a sequence (possibly with simultaneous-press tuples) to a string."""
    parts = []
    for item in seq:
        if isinstance(item, (tuple, list)):
            parts.append("+".join(str(_normalize_input_unit(k)) for k in item))
        else:
            parts.append(str(_normalize_input_unit(item)))
    return "|".join(parts)


def _str_to_seq(s):
    """Decode a _seq_to_str-encoded string back to a sequence tuple (backward-compatible)."""
    items = []
    for p in str(s).split("|"):
        if not p:
            continue
        if "+" in p:
            items.append(tuple(_normalize_input_unit(x) for x in p.split("+")))
        else:
            items.append(_normalize_input_unit(p))
    return tuple(items)


# ================================================================
# CLASS 3: ComboManager
# ================================================================
class ComboManager:
    """
    Manages attack key learning and execution.
    Tracks per-key scores, attempt/hit counts, and combo history.
    """

    def __init__(self):                          # FIX 3: was def init
        self.all_keys = sorted(set(k for combo_list in COMBOS.values() for k in combo_list))
        self.key_scores = {key: 1.0 for key in self.all_keys}
        self.combo_history = deque(maxlen=20)
        self.distance_combo_history = {dtype: deque(maxlen=10) for dtype in COMBOS.keys()}
        self.distance_hits = {dtype: deque(maxlen=20) for dtype in COMBOS.keys()}
        self.key_attempt_counts = {dtype: {key: 0 for key in self.all_keys} for dtype in COMBOS}
        self.key_hit_counts = {dtype: {key: 0 for key in self.all_keys} for dtype in COMBOS}
        self.combo_memory = {}   # {tuple(sequence): score}
        self.best_combos = deque(maxlen=20)
        self.current_sequence = []
        self.key_exec_times = {key: deque(maxlen=30) for key in self.all_keys}
        self.counter_scores = {}  # {(defense_type, distance_type, key): [speed_reward]}
        self.first_time_long_combo_rewards = set()
        self.total_combo_discovery_points = 0.0
        self.high_damage_moves = {dtype: [] for dtype in COMBOS.keys()}
        self.best_damage_by_distance = {dtype: 0.0 for dtype in COMBOS.keys()}

    def sample_input_unit(self, allow_simultaneous=True):
        """Sample either a single key or simultaneous keys for richer move discovery."""
        if allow_simultaneous and random.random() < CONFIG.get("simultaneous_combo_chance", 0.30):
            return tuple(random.choice(SIMULTANEOUS_COMBOS))
        return random.choices(ATTACK_KEYS, weights=[1.0, 1.1, 1.2, 1.2], k=1)[0]

    def generate_rapid_chain_pattern(self, min_len, max_len):
        """Prefer fast chained J/I/U/K-oriented sequences for pressure."""
        seq = list(random.choice(RAPID_CHAIN_PATTERNS))
        while len(seq) < min_len:
            seq.append(self.sample_input_unit())
        while len(seq) < max_len and random.random() < CONFIG.get("motion_attack_chance", 0.35):
            seq.append(self.sample_input_unit())
        if len(seq) > max_len:
            seq = seq[:max_len]
        return seq

    def _record_high_damage_move(self, distance_type, sequence, damage_done, reward):
        if distance_type not in self.high_damage_moves:
            return
        if damage_done <= 0:
            return

        seq_key = tuple(sequence)
        score = float(damage_done) + max(0.0, float(reward) * 0.15)
        improved = score > self.best_damage_by_distance.get(distance_type, 0.0)
        known = any(entry.get("sequence") == seq_key for entry in self.high_damage_moves[distance_type])

        if improved and not known:
            self.best_damage_by_distance[distance_type] = score
            self.high_damage_moves[distance_type].append({
                "sequence": seq_key,
                "damage": float(damage_done),
                "score": score,
                "saved_at": time.time(),
            })
            self.high_damage_moves[distance_type] = sorted(
                self.high_damage_moves[distance_type],
                key=lambda x: x["score"],
                reverse=True
            )[:20]

    def _build_upon_power_move(self, distance_type, min_len, max_len):
        pool = self.high_damage_moves.get(distance_type, [])
        if not pool:
            return None
        seed = list(random.choice(pool)["sequence"])
        while len(seed) < min_len:
            seed.append(self.sample_input_unit())
        while len(seed) < max_len and random.random() < CONFIG.get("motion_attack_chance", 0.25):
            seed.append(self.sample_input_unit())
        if len(seed) > max_len:
            seed = seed[:max_len]
        return seed

    def choose_key(self, distance_type):
        weights = []
        for key in self.all_keys:
            base_score = self.key_scores.get(key, 1.0)
            streak = sum(
                1 for k, reward in list(self.combo_history)[-10:]
                if k == key and reward > 0
            )
            weight = max(0.1, base_score + 0.2 * streak)
            weights.append(weight)
        return random.choices(self.all_keys, weights=weights, k=1)[0]

    def execute_key(self, key, active_check_fn=None):
        """Press a single attack key. Can optionally check if active before pressing."""
        if active_check_fn is not None and not active_check_fn():
            return
        key = _normalize_input_unit(key)
        if isinstance(key, (tuple, list)):
            for k in key:
                pydirectinput.keyDown(_normalize_input_unit(k))
            time.sleep(CONFIG["action_delay"])
            for k in reversed(key):
                pydirectinput.keyUp(_normalize_input_unit(k))
            return
        pydirectinput.press(key)
        time.sleep(CONFIG["action_delay"])

    def execute_sequence(self, sequence):
        start_time = time.time()

        for key in sequence:
            if isinstance(key, (tuple, list)):
                for k in key:
                    pydirectinput.keyDown(_normalize_input_unit(k))
                time.sleep(0.015)
                for k in reversed(key):
                    pydirectinput.keyUp(_normalize_input_unit(k))
            else:
                k = _normalize_input_unit(key)
                pydirectinput.keyDown(k)
                time.sleep(0.015)
                pydirectinput.keyUp(k)
            time.sleep(0.015)

        exec_time = time.time() - start_time
        return exec_time

    def generate_sequence(self, distance_type=None):
        min_len, max_len = _get_combo_length_bounds(4, 6)
        length = random.randint(min_len, max_len)

        if random.random() < CONFIG.get("rapid_chain_chance", 0.70):
            return self.generate_rapid_chain_pattern(min_len, max_len)

        power_candidate = self._build_upon_power_move(distance_type, min_len, max_len)
        if power_candidate and random.random() < 0.7:
            return power_candidate

        # Prefer learned combos
        if self.best_combos and random.random() < 0.85:
            base = list(random.choice(self.best_combos))

            # Distance-aware adjustment
            if distance_type == "close":
                base = base[:2]  # faster combos
            elif distance_type == "long":
                base.append(self.sample_input_unit())  # extend reach

            if random.random() < 0.5:
                base.append(self.sample_input_unit())

            from tekken_8_bot.input_handler import is_escape_pressed, is_hotkey_pressed, disable_quick_edit
            from tekken_8_bot.command_listener import listen_for_record_commands

        # 🔥 remove consistently bad combos
        if self.combo_memory[seq_key] < -5:
            if seq_key in self.best_combos:
                self.best_combos.remove(seq_key)

        for key in _flatten_sequence_units(seq_key):
            self.key_scores[key] = max(0.1, self.key_scores.get(key, 1.0) + reward)
            self.combo_history.append((key, reward))

    def export_state(self):
        """Export combo learning state for persistence across runs."""
        return {
            "key_scores": self.key_scores,
            "combo_memory": {
                _seq_to_str(seq): score for seq, score in self.combo_memory.items()
            },
            "best_combos": [_seq_to_str(seq) for seq in self.best_combos],
            "distance_hits": {
                d: list(v) for d, v in self.distance_hits.items()
            },
            "key_attempt_counts": self.key_attempt_counts,
            "key_hit_counts": self.key_hit_counts,
            "first_time_long_combo_rewards": [
                _seq_to_str(seq) for seq in self.first_time_long_combo_rewards
            ],
            "total_combo_discovery_points": self.total_combo_discovery_points,
            "high_damage_moves": {
                d: [
                    {
                        "sequence": _seq_to_str(entry.get("sequence", [])),
                        "damage": entry.get("damage", 0.0),
                        "score": entry.get("score", 0.0),
                        "saved_at": entry.get("saved_at", 0.0),
                    }
                    for entry in moves
                ]
                for d, moves in self.high_damage_moves.items()
            },
            "best_damage_by_distance": self.best_damage_by_distance,
        }

    def import_state(self, data):
        """Import combo learning state from previous runs."""
        if not data:
            return

        in_scores = data.get("key_scores", {})
        for key in self.all_keys:
            if key in in_scores:
                self.key_scores[key] = float(in_scores[key])

        self.combo_memory = {}
        for k, v in data.get("combo_memory", {}).items():
            parts = _str_to_seq(k)
            if parts:
                self.combo_memory[parts] = float(v)

        self.best_combos.clear()
        for seq in data.get("best_combos", []):
            seq_t = _str_to_seq(seq) if isinstance(seq, str) else tuple(seq)
            if seq_t:
                self.best_combos.append(seq_t)

        for d in ["close", "medium", "long"]:
            vals = data.get("distance_hits", {}).get(d, [])
            self.distance_hits[d].clear()
            self.distance_hits[d].extend(list(vals)[-self.distance_hits[d].maxlen:])

            if d in data.get("key_attempt_counts", {}):
                for key, val in data["key_attempt_counts"][d].items():
                    if key in self.key_attempt_counts[d]:
                        self.key_attempt_counts[d][key] = int(val)

            if d in data.get("key_hit_counts", {}):
                for key, val in data["key_hit_counts"][d].items():
                    if key in self.key_hit_counts[d]:
                        self.key_hit_counts[d][key] = int(val)

        self.first_time_long_combo_rewards = {
            _str_to_seq(s)
            for s in data.get("first_time_long_combo_rewards", [])
        }
        self.total_combo_discovery_points = float(data.get("total_combo_discovery_points", 0.0))

        self.high_damage_moves = {dtype: [] for dtype in COMBOS.keys()}
        for d, moves in data.get("high_damage_moves", {}).items():
            if d not in self.high_damage_moves:
                continue
            for entry in moves:
                seq = _str_to_seq(entry.get("sequence", ""))
                if not seq:
                    continue
                self.high_damage_moves[d].append({
                    "sequence": seq,
                    "damage": float(entry.get("damage", 0.0)),
                    "score": float(entry.get("score", 0.0)),
                    "saved_at": float(entry.get("saved_at", 0.0)),
                })
        for d in self.high_damage_moves:
            self.high_damage_moves[d] = sorted(self.high_damage_moves[d], key=lambda x: x["score"], reverse=True)[:20]
        for d in ["close", "medium", "long"]:
            if d in data.get("best_damage_by_distance", {}):
                self.best_damage_by_distance[d] = float(data["best_damage_by_distance"][d])

    def detect_hit(self, frame, prev_frame, opponent_pos):
        if prev_frame is None or opponent_pos is None:
            return False
        x, y = opponent_pos
        size = 50
        x1, y1 = max(0, x - size), max(0, y - size)
        x2, y2 = x + size, y + size
        cur = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        prev = cv2.cvtColor(prev_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(cur, prev)
        return cv2.countNonZero(diff) > 250

    def get_fastest_counterattack(self, distance_type, defense_type="any"):
        """Return the single attack key with the best speed-weighted score as a counterattack.

        Checks learned (defense_type, distance_type, key) scores first.
        Falls back to the key with the lowest recorded average execution time.
        """
        best_key = None
        best_score = -float("inf")
        for key in self.all_keys:
            scores = self.counter_scores.get(
                (defense_type, distance_type, key),
                self.counter_scores.get(("any", distance_type, key), [])
            )
            if scores:
                avg = sum(scores) / len(scores)
                if avg > best_score:
                    best_score = avg
                    best_key = key
        if best_key:
            return best_key
        # Fallback: key with lowest average recorded execution time
        avg_times = {
            key: sum(self.key_exec_times[key]) / len(self.key_exec_times[key])
            for key in self.all_keys
            if self.key_exec_times[key]
        }
        if avg_times:
            return min(avg_times, key=lambda k: avg_times[k])
        return self.all_keys[0]

    def update_counter_score(self, defense_type, distance_type, key, damage_done, exec_time):
        """Record speed-weighted counterattack result: damage_done / exec_time.

        Faster hits that deal damage earn higher scores, driving selection
        toward the fastest effective counterattack for each (defense, distance) context.
        """
        speed_reward = float(damage_done) / max(float(exec_time), 0.01)
        counter_key = (defense_type, distance_type, key)
        if counter_key not in self.counter_scores:
            self.counter_scores[counter_key] = []
        self.counter_scores[counter_key].append(speed_reward)
        if len(self.counter_scores[counter_key]) > 30:
            self.counter_scores[counter_key] = self.counter_scores[counter_key][-30:]
        self.key_exec_times[key].append(float(exec_time))


# ================================================================
# CLASS 4: OpponentTracker
# ================================================================
class OpponentTracker:
    """
    Tracks opponent positions over time and provides trajectory
    prediction and pressure detection.
    """

    def __init__(self):                          # FIX 4: was def init
        self.positions = deque(maxlen=CONFIG["history_length"])

    def update(self, pos):
        self.positions.append(pos)

    def predict_direction(self):
        if len(self.positions) < 2:
            return 0, 0
        (x0, y0), (x1, y1) = self.positions[-2], self.positions[-1]
        return x1 - x0, y1 - y0

    def predict_trajectory(self, lookahead=3):   # FIX 5: kept inside class
        if len(self.positions) < 2:
            return None
        positions = list(self.positions)[-lookahead:]
        dx = positions[-1][0] - positions[0][0]
        dy = positions[-1][1] - positions[0][1]
        steps = len(positions) - 1 or 1
        pred_x = positions[-1][0] + dx / steps
        pred_y = positions[-1][1] + dy / steps
        return int(pred_x), int(pred_y)

    def is_applying_pressure(self, player_pos, opponent_pos):
        if len(self.positions) < 2:
            return False
        prev_opp = self.positions[-2]
        prev_dist = self._dist(player_pos, prev_opp)
        curr_dist = self._dist(player_pos, opponent_pos)
        return (prev_dist - curr_dist) > (CONFIG["danger_threshold"] * 0.5)

    @staticmethod
    def _dist(p1, p2):
        return int(((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5)  # FIX 6: ** 2 restored


# ================================================================
# CLASS 5: OpponentMoveMemory
# ================================================================
class OpponentMoveMemory:
    """
    Learns and memorizes opponent attack patterns at different distances.
    Tracks attack frequency, predicts likely next moves, and identifies patterns.
    """

    def __init__(self):
        # Track attacks by distance type and attack characteristics
        self.moves_by_distance = {
            "close": deque(maxlen=50),
            "medium": deque(maxlen=50),
            "long": deque(maxlen=50)
        }
        
        # Full attack history with timestamps
        self.attack_history = deque(maxlen=180)
        
        # Attack frequency counters by distance
        self.attack_frequency = {
            "close": {},
            "medium": {},
            "long": {}
        }
        
        # Learned patterns: sequences of attacks
        self.learned_patterns = {}
        self.pattern_success_rate = {}
        
        # Context-based learning
        self.attacks_when_player_low_health = deque(maxlen=20)
        self.attacks_when_player_retreating = deque(maxlen=20)
        
        # Statistics
        self.total_attacks = 0
        self.attack_damage_by_distance = {"close": [], "medium": [], "long": []}
        
        # Sequence-based prediction system
        self.move_sequences = deque(maxlen=80)  # Store recent sequences
        self.transition_matrix = {}  # {(distance, intensity_key): {next_intensity_key: count}}
        self.sequence_history = deque(maxlen=180)  # Full sequence history
        self.move_transition_by_distance = {
            "close": {},
            "medium": {},
            "long": {}
        }  # Track transitions per distance

        # Input anticipation: track per-frame intensity to detect opponent wind-up
        self.intensity_samples = deque(maxlen=40)
        self.anticipation_threshold = 45  # Rising above this (below attack threshold) = wind-up

    def record_attack(self, distance_type, intensity, damage_dealt=0):
        """Record an opponent attack at a specific distance.
        
        Args:
            distance_type: "close", "medium", or "long"
            intensity: Attack intensity (frame difference count)
            damage_dealt: Damage dealt to player (0 if blocked/dodged)
        """
        attack_data = {
            "timestamp": time.time(),
            "distance": distance_type,
            "intensity": intensity,
            "damage": damage_dealt,
            "successful": damage_dealt > 0
        }
        
        self.moves_by_distance[distance_type].append(attack_data)
        self.attack_history.append(attack_data)
        self.total_attacks += 1
        
        # Track damage by distance
        if distance_type in self.attack_damage_by_distance:
            self.attack_damage_by_distance[distance_type].append(damage_dealt)
        
        # Update frequency
        intensity_key = f"intensity_{intensity // 50}"  # Bucket by intensity ranges
        self.attack_frequency[distance_type][intensity_key] = \
            self.attack_frequency[distance_type].get(intensity_key, 0) + 1

    def record_context_attack(self, distance_type, intensity, player_health_low=False, player_retreating=False):
        """Record attack with contextual information."""
        if player_health_low:
            self.attacks_when_player_low_health.append({
                "distance": distance_type,
                "intensity": intensity
            })
        if player_retreating:
            self.attacks_when_player_retreating.append({
                "distance": distance_type,
                "intensity": intensity
            })

    def get_most_common_attack(self, distance_type):
        """Get the most frequently used attack at a given distance."""
        if not self.moves_by_distance[distance_type]:
            return None
        
        freq = self.attack_frequency.get(distance_type, {})
        if not freq:
            return None
        
        most_common = max(freq.items(), key=lambda x: x[1])
        return most_common[0]  # Return the intensity bucket

    def get_attack_probability(self, distance_type):
        """Get probability distribution of attacks at a distance.
        
        Returns dict mapping intensity_bucket -> probability (0.0 to 1.0)
        """
        freq = self.attack_frequency.get(distance_type, {})
        if not freq:
            return {}
        
        total = sum(freq.values())
        if total == 0:
            return {}
        
        return {k: v / total for k, v in freq.items()}

    def get_avg_damage_at_distance(self, distance_type):
        """Get average damage opponent deals at this distance."""
        damages = self.attack_damage_by_distance.get(distance_type, [])
        if not damages:
            return 0.0
        return sum(damages) / len(damages)

    def get_predicted_next_move(self, distance_type):
        """Predict opponent's next move based on learned patterns.
        
        Returns:
            dict with predicted intensity, probability, and recommended defense
        """
        # Get most likely attack
        common_attack = self.get_most_common_attack(distance_type)
        if not common_attack:
            return None
        
        # Get probability
        probs = self.get_attack_probability(distance_type)
        intensity_bucket = float(common_attack.split("_")[1])
        intensity_value = intensity_bucket * 50.0 + 25.0
        probability = probs.get(common_attack, 0.5)
        
        # Get average damage
        avg_damage = self.get_avg_damage_at_distance(distance_type)
        
        return {
            "predicted_attack": common_attack,
            "intensity": intensity_value,
            "probability": probability,
            "avg_damage": avg_damage,
            "confidence": min(1.0, len(self.moves_by_distance[distance_type]) / 15.0)
        }

    def get_prediction_signal(self, distance_type):
        """Fuse sequence and frequency predictions into one intent signal."""
        seq_pred = self.predict_next_move_from_sequence(distance_type)
        single_pred = self.get_predicted_next_move(distance_type)

        seq_score = 0.0
        seq_intensity = 0.0
        if seq_pred:
            seq_score = seq_pred["probability"] * seq_pred["confidence"]
            try:
                seq_bucket = float(seq_pred["predicted_next_move"].split("_")[1])
                seq_intensity = seq_bucket * 50.0 + 25.0
            except Exception:
                seq_intensity = 0.0

        single_score = 0.0
        single_intensity = 0.0
        if single_pred:
            single_score = single_pred["probability"] * single_pred["confidence"]
            single_intensity = single_pred["intensity"]

        weight = CONFIG.get("prediction_weight", 0.65)
        commitment = weight * seq_score + (1.0 - weight) * single_score

        expected_intensity = 0.0
        if seq_intensity > 0 and single_intensity > 0:
            expected_intensity = weight * seq_intensity + (1.0 - weight) * single_intensity
        elif seq_intensity > 0:
            expected_intensity = seq_intensity
        else:
            expected_intensity = single_intensity

        return {
            "commitment_score": commitment,
            "expected_intensity": expected_intensity,
            "seq_prediction": seq_pred,
            "single_prediction": single_pred,
            "aggression_pattern": self.identify_aggression_pattern()
        }

    def get_high_damage_distance(self):
        """Identify which distance the opponent deals most damage."""
        distances_damage = {
            dtype: self.get_avg_damage_at_distance(dtype)
            for dtype in ["close", "medium", "long"]
        }
        if not distances_damage:
            return None
        return max(distances_damage.items(), key=lambda x: x[1])[0]

    def get_weak_distance(self):
        """Identify which distance the opponent attacks least at."""
        distances_attacks = {
            dtype: len(self.moves_by_distance[dtype])
            for dtype in ["close", "medium", "long"]
        }
        if not distances_attacks:
            return None
        return min(distances_attacks.items(), key=lambda x: x[1])[0]

    def identify_aggression_pattern(self):
        """Determine if opponent is aggressive or passive."""
        if self.total_attacks < 5:
            return "unknown"
        
        # Count consecutive attacks
        if len(self.attack_history) < 2:
            return "unknown"
        
        recent = list(self.attack_history)[-20:]
        time_gaps = []
        for i in range(1, len(recent)):
            gap = recent[i]["timestamp"] - recent[i-1]["timestamp"]
            time_gaps.append(gap)
        
        if not time_gaps:
            return "unknown"
        
        avg_gap = sum(time_gaps) / len(time_gaps)
        # If attacks are closer than 0.5 seconds apart on average, opponent is aggressive
        if avg_gap < 0.5:
            return "aggressive"
        elif avg_gap < 1.0:
            return "balanced"
        else:
            return "passive"

    def get_learning_progress(self):
        """Return learning statistics."""
        return {
            "total_attacks_observed": self.total_attacks,
            "close_attacks": len(self.moves_by_distance["close"]),
            "medium_attacks": len(self.moves_by_distance["medium"]),
            "long_attacks": len(self.moves_by_distance["long"]),
            "most_dangerous_distance": self.get_high_damage_distance(),
            "weakest_distance": self.get_weak_distance(),
            "aggression_pattern": self.identify_aggression_pattern()
        }

    def record_move_sequence(self, distance_type, intensity):
        """Record current move and update transition probabilities.
        
        This builds a Markov chain of opponent moves to predict future actions.
        """
        intensity_key = f"intensity_{intensity // 50}"
        
        # Store the sequence
        sequence_data = {
            "timestamp": time.time(),
            "distance": distance_type,
            "intensity_key": intensity_key,
            "intensity": intensity
        }
        self.move_sequences.append(sequence_data)
        self.sequence_history.append(sequence_data)
        
        # Update transition matrix for this distance
        if len(self.sequence_history) >= 2:
            prev_move = list(self.sequence_history)[-2]
            curr_move = list(self.sequence_history)[-1]
            
            # Only track transitions within same distance
            if prev_move["distance"] == curr_move["distance"]:
                distance = prev_move["distance"]
                prev_key = prev_move["intensity_key"]
                curr_key = curr_move["intensity_key"]
                
                # Initialize if needed
                if prev_key not in self.move_transition_by_distance[distance]:
                    self.move_transition_by_distance[distance][prev_key] = {}
                
                # Increment transition count
                if curr_key not in self.move_transition_by_distance[distance][prev_key]:
                    self.move_transition_by_distance[distance][prev_key][curr_key] = 0
                self.move_transition_by_distance[distance][prev_key][curr_key] += 1

    def predict_next_move_from_sequence(self, distance_type):
        """Predict opponent's next move based on move sequence history.
        
        Uses Markov chain: looks at the last move and predicts what typically follows.
        
        Returns:
            dict with predicted move, probability, and confidence
            or None if not enough data
        """
        if not self.move_sequences or len(self.sequence_history) < 2:
            return None
        
        # Get the last move
        recent = list(self.sequence_history)[-1]
        if recent["distance"] != distance_type:
            return None  # Not at this distance
        
        last_intensity_key = recent["intensity_key"]
        
        # Get transition probabilities from last move
        transitions = self.move_transition_by_distance[distance_type].get(last_intensity_key, {})
        
        if not transitions:
            return None  # No known transitions from this move
        
        # Find most likely next move
        total_transitions = sum(transitions.values())
        next_move = max(transitions.items(), key=lambda x: x[1])
        next_intensity_key, count = next_move
        probability = count / total_transitions
        
        # Calculate confidence based on sample size
        confidence = min(1.0, count / 5.0)  # Higher confidence with more observations
        
        return {
            "predicted_next_move": next_intensity_key,
            "probability": probability,
            "confidence": confidence,
            "sample_size": count,
            "from_move": last_intensity_key,
            "distance": distance_type
        }

    def get_sequence_pattern(self, distance_type, window_size=3):
        """Get the most recent move sequence pattern.
        
        Returns the last N moves at this distance to understand current pattern.
        """
        recent_at_distance = [m for m in list(self.sequence_history)[-10:] 
                             if m["distance"] == distance_type]
        
        if len(recent_at_distance) < window_size:
            return None
        
        pattern = [m["intensity_key"] for m in recent_at_distance[-window_size:]]
        return pattern

    def predict_sequence_combo(self, distance_type, prediction_depth=2):
        """Predict a sequence of opponent moves (combo) based on patterns.
        
        Projects multiple moves ahead by following the Markov chain.
        
        Args:
            distance_type: "close", "medium", or "long"
            prediction_depth: How many moves ahead to predict (1-4)
        
        Returns:
            list of predicted moves with probabilities
        """
        predictions = []
        current_key = None
        
        if self.sequence_history:
            recent = list(self.sequence_history)[-1]
            if recent["distance"] == distance_type:
                current_key = recent["intensity_key"]
        
        if not current_key:
            return None
        
        # Predict forward
        for _ in range(min(prediction_depth, 4)):
            transitions = self.move_transition_by_distance[distance_type].get(current_key, {})
            if not transitions:
                break
            
            total = sum(transitions.values())
            next_key = max(transitions.items(), key=lambda x: x[1])[0]
            probability = transitions[next_key] / total
            
            predictions.append({
                "move": next_key,
                "probability": probability,
                "step": len(predictions) + 1
            })
            
            current_key = next_key
        
        return predictions if predictions else None

    def export_learned_sequences(self):
        """Export all learned sequences and transition matrices.
        
        Returns dict suitable for saving to file.
        """
        return {
            "total_attacks": self.total_attacks,
            "transition_matrix": {
                dist: {k: dict(v) for k, v in trans.items()}
                for dist, trans in self.move_transition_by_distance.items()
            },
            "sequence_history": [
                {
                    "timestamp": s["timestamp"],
                    "distance": s["distance"],
                    "intensity_key": s["intensity_key"],
                    "intensity": s["intensity"]
                }
                for s in list(self.sequence_history)
            ],
            "attack_frequency": self.attack_frequency,
            "attack_damage_by_distance": self.attack_damage_by_distance,
            "anticipation_threshold": self.anticipation_threshold
        }

    def import_learned_sequences(self, data):
        """Import previously learned sequences and transition matrices.
        
        Args:
            data: dict from export_learned_sequences()
        """
        self.total_attacks = data.get("total_attacks", 0)
        
        # Restore transition matrices
        for distance in ["close", "medium", "long"]:
            trans_data = data.get("transition_matrix", {}).get(distance, {})
            for from_key, to_dict in trans_data.items():
                self.move_transition_by_distance[distance][from_key] = dict(to_dict)
        
        # Restore attack frequency
        self.attack_frequency = data.get("attack_frequency", self.attack_frequency)
        
        # Restore damage history
        self.attack_damage_by_distance = data.get("attack_damage_by_distance", self.attack_damage_by_distance)

        # Restore sequence history for immediate next-run prediction continuity
        restored_seq = data.get("sequence_history", [])
        self.sequence_history.clear()
        self.move_sequences.clear()
        for s in restored_seq[-self.sequence_history.maxlen:]:
            if "distance" in s and "intensity_key" in s and "intensity" in s:
                item = {
                    "timestamp": s.get("timestamp", time.time()),
                    "distance": s["distance"],
                    "intensity_key": s["intensity_key"],
                    "intensity": s["intensity"],
                }
                self.sequence_history.append(item)
                self.move_sequences.append(item)

        self.anticipation_threshold = float(data.get("anticipation_threshold", self.anticipation_threshold))

    def record_intensity_sample(self, distance_type, intensity):
        """Record raw per-frame intensity for input anticipation learning."""
        self.intensity_samples.append({
            "distance": distance_type,
            "intensity": intensity,
            "timestamp": time.time()
        })
        self.update_adaptive_anticipation_threshold(distance_type)

    def update_adaptive_anticipation_threshold(self, distance_type):
        """Adapt anticipation threshold from recent intensity behavior."""
        if not CONFIG.get("adaptive_anticipation_enabled", True):
            return

        recent = [
            s["intensity"] for s in self.intensity_samples
            if s["distance"] == distance_type
        ]
        if len(recent) < 6:
            return

        recent = recent[-12:]
        sorted_vals = sorted(recent)
        idx = int((len(sorted_vals) - 1) * 0.65)
        target = sorted_vals[idx]

        upper = CONFIG["attack_detection_threshold"] - 15
        target = max(25, min(upper, target))

        lr = CONFIG.get("anticipation_learning_rate", 0.25)
        self.anticipation_threshold = (1.0 - lr) * self.anticipation_threshold + lr * target

    def detect_anticipation_signal(self, distance_type, threshold_override=None):
        """Detect if the opponent is winding up for an attack based on rising frame-diff intensity.

        Returns True when the last 3 samples at this distance show a rising trend
        and the latest value is between the effective threshold and
        attack_detection_threshold — the opponent's input is registering
        before the full attack fires, giving the bot time to pre-empt it.
        threshold_override: if set, overrides self.anticipation_threshold (used for risk scaling).
        """
        relevant = [s for s in self.intensity_samples if s["distance"] == distance_type]
        if len(relevant) < 3:
            return False
        recent = relevant[-3:]
        intensities = [s["intensity"] for s in recent]
        rising = intensities[0] < intensities[1] < intensities[2]
        meaningful_rise = (intensities[-1] - intensities[0]) >= 10
        effective_threshold = threshold_override if threshold_override is not None else self.anticipation_threshold
        in_range = (
            effective_threshold < intensities[-1] < CONFIG["attack_detection_threshold"]
        )
        return rising and meaningful_rise and in_range


# ================================================================


class TekkenBot:
        self.opponent_attacking = False
    """
    Main bot controller. Composes HealthBar, Logger, ComboManager,
    and OpponentTracker to run the full game loop.
    """
    def is_record_only(self):
        return CONFIG.get("record_only_mode", False)

    def __init__(self):
        self.bot_running = True
        self.logger = Logger()
        self.waiting_for_block_outcome = False
        self.last_block_success = None
        self.action_mode_scores = {"attack": 1.0, "block": 1.0}
        self.last_action_mode = None
        self.movement_mode_scores = {key: {"hold": 1.0, "tap": 1.0} for key in CONFIG["movement_keys"]}
        self.movement_mode_history = deque(maxlen=30)
        self.human_game_recorder = HumanGameRecorder()
        self.health_bar = HealthBar()
        self.combo_manager = ComboManager()
        self.tracker = OpponentTracker()
        self.opponent_memory = OpponentMoveMemory()
        self.all_keys = self.combo_manager.all_keys
        self.movement_scores = {key: 1.0 for key in CONFIG["movement_keys"]}
        self.movement_history = deque(maxlen=20)
        self.frame_times = deque(maxlen=30)
        self.fps_history = deque(maxlen=100)
        self.last_frame = None
        self.last_action_time = 0
        self.player_position_history = deque(maxlen=30)
        if CONFIG.get("aggressive_mode", False):
            self.action_cooldown = 0.05
        else:
            self.action_cooldown = 0.08 if CONFIG.get("fast_mode", True) else 0.15
        self.frame_counter = 0
        self.last_monitor_refresh = 0.0
        self.monitor_refresh_interval = CONFIG.get("monitor_refresh_interval", 0.35)
        self.sct = mss.mss()
        self.player_hsv_bounds = CONFIG["player_colors"]
        self.opponent_hsv_bounds = [CONFIG["opponent_color"]]

    def record_human_game_step(self, frame, player_action, player_health, opponent_health, distance, outcome=None):
        self.human_game_recorder.record(frame, player_action, player_health, opponent_health, distance, outcome)

    def analyze_and_learn_from_human_games(self):
        self.human_game_recorder.analyze_and_learn(self.combo_manager, self.opponent_memory)

        # Defense tracking
        self.opponent_attacking = False
        self.last_attack_intensity = 0
        self.defense_action_taken = None

        # Airborne combo tracking
        self.opponent_airborne = False
        self.airborne_start_time = 0.0
        self.airborne_hit_count = 0

        # Counter-attack state
        self.last_defense_time = 0.0
        self.pending_counter_defense = None
        self.pending_counter_distance = None
        self.counter_window = CONFIG.get("counter_window", 0.5)  # seconds after defense to fire fastest counter
        self.last_opponent_exposed_time = 0.0
        self.last_successful_defense_time = 0.0
        self.last_attack_end_time = 0.0

        # Distance probe state
        self.last_probe_time = 0.0
        self.probe_history = deque(maxlen=10)  # {before_dist, after_dist, delta, triggered_attack}

        # Simultaneous J+U (throw) state
        self.last_ju_time = 0.0

        # Wall / corner pressure state
        self.prev_opponent_attacking = False

        # Stuck detection / recovery state
        self.player_position_history = deque(maxlen=max(10, CONFIG.get("stuck_check_frames", 15)))
        self.last_unstuck_time = 0.0
        self.last_move = None

        # Combo continuation state
        self.current_combo = []
        self.combo_step = 0
        self.combo_active = False
        self.current_combo_start_time = 0.0

        # Menu guard: B toggles input suspension so bot won't press buttons in menus
        self.menu_active = False
        keyboard.on_press_key("b", lambda _: self._toggle_menu())

        # Load previously saved opponent memory if available
        _mem_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opponent_memory.json")
        if os.path.exists(_mem_path):
            try:
                with open(_mem_path, "r") as _f:
                    self.opponent_memory.import_learned_sequences(json.load(_f))
                print("Loaded opponent memory from opponent_memory.json")
            except Exception:
                pass

        # Load bot state (counter scores, key exec times) if available
        _state_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot_state.json")
        if os.path.exists(_state_path):
            try:
                with open(_state_path, "r") as _f:
                    _state = json.load(_f)
                    for _str_key, _scores in _state.get("counter_scores", {}).items():
                        _parts = _str_key.split("|")
                        if len(_parts) == 3:
                            self.combo_manager.counter_scores[tuple(_parts)] = _scores
                    for _key, _avg in _state.get("key_exec_time_avgs", {}).items():
                        if _key in self.combo_manager.key_exec_times:
                            self.combo_manager.key_exec_times[_key].append(_avg)
                    self.combo_manager.import_state(_state.get("combo_manager_state", {}))

                    in_move_scores = _state.get("movement_scores", {})
                    for _mv in self.movement_scores:
                        if _mv in in_move_scores:
                            self.movement_scores[_mv] = float(in_move_scores[_mv])

                    opp_state = _state.get("opponent_memory_state", {})
                    if opp_state:
                        self.opponent_memory.import_learned_sequences(opp_state)

                    runtime_profile = _state.get("runtime_profile", {})
                    for _k, _v in runtime_profile.items():
                        if _k in CONFIG:
                            CONFIG[_k] = _v
                    if CONFIG.get("aggressive_mode", False):
                        self.action_cooldown = 0.05
                    else:
                        self.action_cooldown = 0.08 if CONFIG.get("fast_mode", True) else 0.15
                    self.monitor_refresh_interval = CONFIG.get("monitor_refresh_interval", 0.35)
                print("Loaded bot state from bot_state.json")
            except Exception:
                pass

        if CONFIG.get("debug", True):
            self.fig, (self.ax_combos, self.ax_fps) = plt.subplots(2, 1, figsize=(8, 6))
            if CONFIG.get("show_live_dashboard", False):
                plt.ion()
                self.fig.show()
            else:
                plt.close(self.fig)
                self.fig = None
                self.ax_combos = None
                self.ax_fps = None
        else:
            self.fig = None
            self.ax_combos = None
            self.ax_fps = None

    # ---------------- WINDOW & SCREEN ---------------- #
    def update_monitor_from_window(self):
        now = time.time()
        if now - self.last_monitor_refresh < self.monitor_refresh_interval:
            return
        try:
            win = gw.getWindowsWithTitle(CONFIG["tekken_window_title"])[0]
            CONFIG["monitor"]["top"] = win.top
            CONFIG["monitor"]["left"] = win.left
            CONFIG["monitor"]["width"] = win.width
            CONFIG["monitor"]["height"] = win.height
            self.last_monitor_refresh = now
        except IndexError:
            pass

    def capture_frame(self):
        self.update_monitor_from_window()
        try:
            img = np.array(self.sct.grab(CONFIG["monitor"]))
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            img = cv2.resize(img, CONFIG["resize_dim"])
            return img
        except Exception as e:
            self.logger.debug(f"Frame capture error: {e}")
            return None

    def is_tekken_active(self):
        try:
            win = gw.getActiveWindow()
            return win and CONFIG["tekken_window_title"] in win.title
        except:
            return False

    # ---------------- MASKS & POSITIONS ---------------- #
    def get_masks(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        player_mask = None                       # FIX 8: correctly indented inside method
        for lower, upper in self.player_hsv_bounds:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            player_mask = mask if player_mask is None else cv2.bitwise_or(player_mask, mask)

        lower, upper = self.opponent_hsv_bounds[0]
        opponent_mask = cv2.inRange(hsv, np.array(lower), np.array(upper))

        return player_mask, opponent_mask

    def find_center(self, mask):
        pts = cv2.findNonZero(mask)
        if pts is not None:
            avg = np.mean(pts, axis=0)[0]
            return int(avg[0]), int(avg[1])
        return None

    def get_distance(self, p1, p2):
        return int(((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5)  # FIX 9: ** 2 restored

    def get_distance_type(self, dist):
        if dist < CONFIG["punch_distance"]:
            return "close"
        elif dist < CONFIG["kick_distance"]:
            return "medium"
        return "long"

    # ---------------- MOVEMENT ---------------- #
    def get_movement_streak(self, key):
        return sum(
            1 for k, reward in list(self.movement_history)[-10:]
            if k == key and reward > 0
        )

    def choose_movement(self):
        # Choose key and mode (hold/tap) based on learned scores
        key_weights = []
        mode_weights = {}
        for key in CONFIG["movement_keys"]:
            base_score = self.movement_scores.get(key, 1.0)
            streak = self.get_movement_streak(key)
            w = max(0.1, base_score + 0.2 * streak)
            if self.health_bar.is_low() and key in ["s", "a", "d"]:
                w *= 1.5
            key_weights.append(w)
            # Normalize mode scores for this key
            total = sum(self.movement_mode_scores[key].values())
            if total == 0:
                total = 1.0
            mode_weights[key] = {mode: score / total for mode, score in self.movement_mode_scores[key].items()}
        chosen_key = random.choices(CONFIG["movement_keys"], weights=key_weights, k=1)[0]
        chosen_mode = random.choices(["hold", "tap"], weights=[mode_weights[chosen_key]["hold"], mode_weights[chosen_key]["tap"]], k=1)[0]
        return chosen_key, chosen_mode

    # ---------------- MENU GUARD ---------------- #
    def _toggle_menu(self):
        """Suspend or resume bot inputs when the in-game / main menu is opened with B."""
        if not self.is_tekken_active():
            return
        self.menu_active = not self.menu_active
        state = "OPEN" if self.menu_active else "CLOSED"
        print(f"[Menu] {state} — bot inputs {'suspended' if self.menu_active else 'resumed'}")

    # ---------------- SAFE INPUTS ---------------- #
    def safe_key_press(self, key, duration=0.05):
        """Press key only if Tekken is active and no menu is open, and not in record-only mode."""
        if self.is_record_only():
            return
        if self.is_tekken_active() and not self.menu_active:
            pydirectinput.keyDown(key)
            time.sleep(duration)
            pydirectinput.keyUp(key)

    def tap_key(self, key, duration=0.05):
        self.safe_key_press(key, duration)

    def hold_key(self, key, duration=0.3):
        self.safe_key_press(key, duration)

    def double_tap(self, key):
        self.safe_key_press(key)
        time.sleep(0.05)
        self.safe_key_press(key)

    def triple_tap_run(self, key):
        self.safe_key_press(key)
        time.sleep(0.05)
        self.safe_key_press(key)
        time.sleep(0.05)
        self.safe_key_press(key, 0.3)

    def update_player_position_history(self, player_pos):
        if player_pos is not None:
            self.player_position_history.append((player_pos[0], player_pos[1], time.time()))

    def is_player_stuck(self):
        needed = CONFIG.get("stuck_check_frames", 15)
        if len(self.player_position_history) < needed:
            return False
        recent = list(self.player_position_history)[-needed:]
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        delta = CONFIG.get("stuck_position_delta", 7)
        return (max(xs) - min(xs) <= delta) and (max(ys) - min(ys) <= delta)

    def spam_y_until_freed(self):
        if not self.is_tekken_active():
            return False
        if self.menu_active:
            return False
        if time.time() - self.last_unstuck_time < CONFIG.get("unstuck_cooldown", 1.2):
            return False

        presses = CONFIG.get("unstuck_max_presses", 16)
        interval = CONFIG.get("unstuck_y_interval", 0.05)
        self.logger.debug("⚠️ STUCK detected — spamming Y until movement is restored")

        for _ in range(presses):
            self.tap_key("y")
            time.sleep(interval)

            frame = self.capture_frame()
            if frame is None:
                continue
            player_mask, _ = self.get_masks(frame)
            new_player = self.find_center(player_mask)
            if new_player is None:
                continue

            self.update_player_position_history(new_player)
            if not self.is_player_stuck():
                self.last_unstuck_time = time.time()
                self.logger.debug("✅ Unstuck successful after Y spam")
                return True

        self.last_unstuck_time = time.time()
        self.logger.debug("⚠️ Y spam executed but bot may still be constrained")
        return False

    def get_direction_keys(self, player_pos, opponent_pos):
        if opponent_pos[0] > player_pos[0]:
            return "d", "a"  # toward, away
        return "a", "d"

    def get_stable_move_key(self, key):
        # prevent immediate opposite direction spam
        if self.last_move:
            if (self.last_move == "a" and key == "d") or (self.last_move == "d" and key == "a"):
                if random.random() < 0.7:
                    key = random.choice(["w", "s"])  # override
        self.last_move = key
        return key

    def special_move(self, toward):
        if self.is_record_only():
            return
        self.tap_key(toward)
        self.tap_key("s")
        self.tap_key(toward)

    def is_bottom_attack(self, attack_key):
        """Check if a key is a bottom attack (kicks)."""
        return attack_key in CONFIG["bottom_attack_keys"]

    def detect_opponent_attack(self, frame, prev_frame, opponent_pos):
        """Detect if opponent is attacking based on frame difference intensity.
        Returns (is_attacking, intensity).
        """
        if prev_frame is None or opponent_pos is None:
            return False, 0
        x, y = opponent_pos
        size = 50
        x1, y1 = max(0, x - size), max(0, y - size)
        x2, y2 = min(frame.shape[1], x + size), min(frame.shape[0], y + size)
        if x2 <= x1 or y2 <= y1:
            return False, 0
        try:
            cur = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            prev = cv2.cvtColor(prev_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(cur, prev)
            intensity = cv2.countNonZero(diff)
            is_attacking = intensity > CONFIG["attack_detection_threshold"]
            return is_attacking, intensity
        except:
            return False, 0

    def detect_opponent_airborne(self, opponent_pos):
        """Detect if opponent is airborne based on vertical position change.

        Uses the tracker's position history to establish a baseline Y (ground level).
        If current Y is significantly above the baseline, opponent is considered airborne.
        In screen coordinates, smaller Y = higher on screen (jumped up).
        """
        if len(self.tracker.positions) < 4 or opponent_pos is None:
            return False
        older_positions = list(self.tracker.positions)[:-1]
        baseline_y = sum(p[1] for p in older_positions) / len(older_positions)
        # Smaller Y = higher up on screen — a launched opponent moves clearly above baseline
        return opponent_pos[1] < (baseline_y - 20)

    def calculate_airborne_multiplier(self):
        """Calculate reward multiplier for hitting an airborne opponent.

        Formula: 15 * 2^floor(seconds_airborne) * 2^(hit_count - 1)
        # Base 15x reward for the first airborne hit
        - Each additional full second airborne: multiplier doubles
        - Each additional hit while airborne: multiplier doubles
        """
        if not self.opponent_airborne:
            return 1.0
        elapsed = time.time() - self.airborne_start_time
        time_doublings = int(elapsed)                    # +1 doubling per full second
        hit_doublings = max(0, self.airborne_hit_count - 1)  # first hit = 2^0 baseline
        multiplier = (
            CONFIG["airborne_base_multiplier"]
            * (2 ** time_doublings)
            * (2 ** hit_doublings)
        )
        return multiplier

    def execute_defense(self, player_pos, opponent_pos, defense_type):
        """Execute a specific defense move.
        defense_type: "move_away", "duck_block", or "duck_toward"
        """
        if self.is_record_only():
            return False
        if not self.is_tekken_active() or self.menu_active:
            return False
        toward, away = self.get_direction_keys(player_pos, opponent_pos)
        # Determine screen side: if opponent is to the right, block with 'a'/'A'; if to the left, block with 'd'/'D'
        if opponent_pos and player_pos:
            if opponent_pos[0] > player_pos[0]:
                # Opponent is on the right
                block_keys = ["a", "A"]
            else:
                # Opponent is on the left
                block_keys = ["d", "D"]
        else:
            block_keys = ["a", "A", "d", "D"]  # fallback

        if defense_type == "move_away":
            self.double_tap(away)
            return True
        elif defense_type == "duck_block":
            for key in block_keys:
                self.hold_key(key, 0.4)
            return True
        elif defense_type == "duck_toward":
            # Duck while moving toward opponent + simultaneous attack for knockdown
            self.tap_key("s")
            self.tap_key(toward)
            attack_key = self.combo_manager.choose_key("close")
            self.combo_manager.execute_key(attack_key, self.is_tekken_active)
            return True
        return False

    def get_predicted_defense(self, distance_type):
        """Get recommended defense based on opponent move memory and sequence predictions.

        Combines single-move predictions with sequence predictions for better accuracy.
        At higher risk levels, confidence thresholds are lowered so the bot acts on
        weaker signals rather than waiting for certainty. At high risk with no data,
        always returns a safe defensive action.
        """
        risk = self.get_risk_level()
        # Confidence thresholds relax as risk rises: react earlier on lower certainty
        # Lowered thresholds for more aggressive blocking
        seq_conf_needed  = max(0.05, 0.25 - risk * 0.15)
        seq_prob_needed  = max(0.1, 0.3 - risk * 0.15)
        single_conf_needed = max(0.1, 0.3 - risk * 0.15)

        # Get single-move prediction
        prediction = self.opponent_memory.get_predicted_next_move(distance_type)

        # Get sequence-based prediction (more advanced)
        sequence_prediction = self.opponent_memory.predict_next_move_from_sequence(distance_type)

        # Use sequence prediction if available and sufficiently confident
        if sequence_prediction and sequence_prediction["confidence"] > seq_conf_needed:
            avg_damage = self.opponent_memory.get_avg_damage_at_distance(distance_type)
            if sequence_prediction["probability"] > seq_prob_needed:
                if avg_damage > 2.0:
                    return random.choice(["move_away", "move_away", "duck_toward"])
                else:
                    return random.choice(["move_away", "duck_block", "duck_toward"])

        # Fall back to single-move prediction
        if prediction and prediction["confidence"] > single_conf_needed:
            avg_damage = prediction["avg_damage"]
            if avg_damage > 2.0:
                prob = random.random()
                if prob < 0.7:
                    return "move_away"
                else:
                    return "duck_toward"
            else:
                prob = random.random()
                if prob < 0.25:
                    return "duck_block"
                else:
                    return "move_away"

        # At high risk: always return a safe defense even without learned data
        if risk > 0.6:
            return random.choice(["move_away", "move_away", "duck_block"])

        return None

    def should_maneuver(self, distance, opponent_pressure, opponent_attacking=False, wall_state=None):
        if CONFIG.get("aggressive_mode", False):
            # All-in mode: maneuver only at critical HP while actively threatened.
            return bool(opponent_attacking and self.health_bar.player_health <= 5)

        risk = self.get_risk_level()
        ferocity = self.get_ferocity_level()
        base_aggression = CONFIG.get("base_aggression", 0.7)

        # Aggression bias: higher values encourage offense and reduce passive movement loops.
        aggression_bias = base_aggression + (ferocity * 0.25) - (risk * 0.2)

        # Ferocity override: when opponent is at finish threshold, never maneuver — always attack
        if ferocity >= 1.0 and self.health_bar.opponent_health <= CONFIG["finish_health_threshold"]:
            return False

        if aggression_bias > 0.8 and not opponent_attacking and not opponent_pressure:
            return False

        # Cornered play: prefer defense only when pressure is real.
        if wall_state == "player_cornered":
            if opponent_attacking or opponent_pressure:
                return True
            if risk > 0.55 and distance < CONFIG["kick_distance"]:
                return True

        # Direct attack signal always allows defensive maneuvering.
        if opponent_attacking:
            return True

        # Standard low-health caution only when the enemy is close or pressing.
        if self.health_bar.is_low() and (opponent_pressure or distance < CONFIG["punch_distance"]):
            return True

        # Moderate/high risk should not force permanent defense without real pressure.
        if risk > 0.75 and opponent_pressure and distance < CONFIG["punch_distance"]:
            return True

        if risk > 0.45 and opponent_pressure and distance < CONFIG["punch_distance"]:
            return True

        if opponent_pressure and distance < max(35, int(CONFIG["punch_distance"] * 0.7)):
            return True

        return False   # default = ATTACK

    def get_offensive_strategy(self, distance_type):
        """Determine optimal offensive strategy based on opponent patterns.
        
        Uses opponent predictions to choose:
        - Attack distance (move closer/away)
        - Attack type (combo vs simple)
        - Timing (aggressive vs patient)
        
        Returns dict with strategy recommendations.
        """
        if not distance_type:
            return None
        
        # Get opponent analysis
        weak_distance = self.opponent_memory.get_weak_distance()
        dangerous_distance = self.opponent_memory.get_high_damage_distance()
        
        # Get blended prediction signal
        pred_signal = self.opponent_memory.get_prediction_signal(distance_type)
        seq_pred = pred_signal["seq_prediction"] if pred_signal else None
        next_move_pred = pred_signal["single_prediction"] if pred_signal else None
        commitment = pred_signal["commitment_score"] if pred_signal else 0.0
        opp_pattern = pred_signal["aggression_pattern"] if pred_signal else "unknown"
        
        strategy = {
            "attack_intensity": "aggressive",
            "distance_target": distance_type,
            "combo_type": "learned",
            "timing": "proactive",
            "confidence": 0.35
        }
        
        # If opponent is weak at this distance, exploit it
        if weak_distance and distance_type == weak_distance and self.opponent_memory.total_attacks > 5:
            strategy["attack_intensity"] = "aggressive"
            strategy["timing"] = "immediate"
            strategy["confidence"] = 0.8
        
        # If at dangerous distance, use complex combos to overwhelm
        if dangerous_distance and distance_type == dangerous_distance:
            strategy["combo_type"] = "extended"
            strategy["attack_intensity"] = "sustained"
            strategy["confidence"] = 0.7
        
        # If sequence prediction available, attack before opponent combos
        if seq_pred and seq_pred["confidence"] > 0.6:
            # Interrupt opponent combo with preemptive attack
            strategy["timing"] = "preemptive"
            strategy["confidence"] = seq_pred["confidence"]

        if commitment > CONFIG.get("interrupt_confidence_threshold", 0.55):
            strategy["timing"] = "preemptive"
            strategy["attack_intensity"] = "burst"
            strategy["confidence"] = max(strategy["confidence"], commitment)

        if opp_pattern == "passive":
            strategy["attack_intensity"] = "sustained"
            strategy["timing"] = "immediate"
            strategy["confidence"] = max(strategy["confidence"], 0.75)
        elif opp_pattern == "aggressive" and commitment < 0.45:
            strategy["combo_type"] = "learned"
            strategy["timing"] = "balanced"
        
        return strategy

    def generate_adaptive_sequence(self, distance_type, opponent_attacking=False):
        """Generate attack sequence adapted to opponent patterns and ferocity level.

        Complements opponent learning by choosing better combos based on:
        - Opponent patterns at this distance
        - What the opponent is likely to do next
        - Current offensive strategy
        - Ferocity level: maximises length and injects bottom attacks as opponent nears death

        Returns sequence of attack keys.
        """
        ferocity = self.get_ferocity_level()
        bottom_keys = CONFIG["bottom_attack_keys"]
        min_len, max_len = _get_combo_length_bounds(3, 6)
        aggressive_full_start = CONFIG.get("aggressive_mode", False)

        # Maximum ferocity: always a max-length combo ending with a bottom attack
        if ferocity >= 1.0:
            seq = [self.combo_manager.sample_input_unit() for _ in range(max_len - 1)]
            seq.append(random.choice(bottom_keys))
            return seq

        # Aggressive mode and high ferocity both force a full opening combo.
        length = max_len if (aggressive_full_start or ferocity > 0.7) else random.randint(min_len, max_len)

        # Get strategy
        strategy = self.get_offensive_strategy(distance_type)
        if not strategy:
            base = list(COMBOS.get(distance_type or "medium", COMBOS["medium"]))
            if ferocity > 0.5 and base and not any(k in bottom_keys for k in _flatten_sequence_units(base)):
                base[-1] = random.choice(bottom_keys)
            while len(base) < length:
                base.append(self.combo_manager.sample_input_unit())
            if len(base) > max_len:
                base = base[:max_len]
            return base

        # If opponent is heavily attacking, use shorter combos (harder to interrupt)
        if (not CONFIG.get("full_combo_mode", False)
            and opponent_attacking and strategy["timing"] == "preemptive"):
            length = max(min_len, length - 1)

        # At moderate ferocity, bump minimum length to 3
        if ferocity > 0.5 and length < 3:
            length = 3

        # Prefer learned combos when we have high confidence
        if self.combo_manager.best_combos and strategy["confidence"] > 0.6:
            base = list(random.choice(self.combo_manager.best_combos))

            # Extend combos for aggressive strategy or ferocity
            if strategy["attack_intensity"] in ("aggressive", "sustained") or ferocity > 0.4:
                while len(base) < length and random.random() < 0.6:
                    base.append(self.combo_manager.sample_input_unit())

            while len(base) < length:
                base.append(self.combo_manager.sample_input_unit())

            # Ferocity: inject a bottom attack if none present
            if ferocity > 0.4 and not any(k in bottom_keys for k in _flatten_sequence_units(base)):
                base.append(random.choice(bottom_keys))

            # Prioritize keys that perform well at this distance
            if distance_type in self.combo_manager.distance_hits:
                hits = self.combo_manager.distance_hits[distance_type]
                if len(hits) > 5:
                    high_hit_keys = [
                        k for k, hit_rate in self.combo_manager.key_hit_counts.get(distance_type, {}).items()
                        if hit_rate > 2
                    ]
                    if high_hit_keys:
                        base.append(random.choice(high_hit_keys))

            if len(base) > max_len:
                base = base[:max_len]
            return base

        # Random exploration: inject bottom attack at ferocity
        seq = [self.combo_manager.sample_input_unit() for _ in range(length)]
        if ferocity > 0.4 and seq:
            seq[-1] = random.choice(bottom_keys)
        while len(seq) < length:
            seq.append(self.combo_manager.sample_input_unit())
        if len(seq) > max_len:
            seq = seq[:max_len]
        return seq

    def enhanced_maneuver(self, player_pos, opponent_pos, opponent_attacking=False, distance_type=None):
        """Enhanced movement that uses predictions and risk awareness to time defenses optimally.

        At higher risk levels the bot is more likely to escape a predicted combo
        rather than stand and counter it.
        """
        risk = self.get_risk_level()

        if not opponent_attacking:
            return self.maneuver(player_pos, opponent_pos, opponent_attacking, distance_type)

        # Get predicted combo
        combo_pred = self.opponent_memory.predict_sequence_combo(distance_type, prediction_depth=2) if distance_type else None

        # If strong combo incoming, decide whether to escape
        if combo_pred and len(combo_pred) > 1:
            # escape_threshold drops to 0.0 at max risk → always escape when near death
            escape_threshold = max(0.0, 0.6 - risk * 0.6)
            if random.random() > escape_threshold:
                if not self.is_tekken_active():
                    return "idle"
                self.execute_defense(player_pos, opponent_pos, "move_away")
                return "move_away"

        # Standard maneuver for single attack
        return self.maneuver(player_pos, opponent_pos, opponent_attacking, distance_type)

    def maneuver(self, player_pos, opponent_pos, opponent_attacking=False, distance_type=None):
        # If waiting for block outcome, do not make a new decision until outcome is known
        if self.waiting_for_block_outcome:
            return "waiting_for_block_outcome"

        # ALGORITHM: Always block first if opponent is attacking or about to attack, only attack when safe
        if not self.is_tekken_active():
            return "idle"

        now = time.time()
        if now - self.last_action_time < self.action_cooldown:
            return "idle"
        self.last_action_time = now

        toward, away = self.get_direction_keys(player_pos, opponent_pos)
        dist = self.get_distance(player_pos, opponent_pos)

        risk = self.get_risk_level()
        ferocity = self.get_ferocity_level()
        crouch_bias = max(0.0, min(1.0, CONFIG.get("crouch_defense_bias", 0.2)))

        # Always block first if opponent is attacking or about to attack
        if opponent_attacking:
            predicted_defense = self.get_predicted_defense(distance_type) if distance_type else None
            if predicted_defense:
                action_type = predicted_defense
            else:
                if risk > 0.5:
                    action_pool = ["duck_block", "duck_block", "move_away", "duck_toward", "duck_block"]
                else:
                    action_pool = ["duck_block", "move_away", "duck_block", "duck_toward", "duck_block"]
                action_type = random.choice(action_pool)
            # Force block mode when opponent is attacking
            chosen_mode = "block"
        else:
            # --- ATTACK VS BLOCK DECISION --- #
            # Choose between attack and block based on learned scores
            import random
            total = self.action_mode_scores["attack"] + self.action_mode_scores["block"]
            attack_prob = self.action_mode_scores["attack"] / total
            block_prob = self.action_mode_scores["block"] / total
            chosen_mode = random.choices(["attack", "block"], weights=[attack_prob, block_prob], k=1)[0]
            self.last_action_mode = chosen_mode

            # Select action_type for attack mode
            if self.health_bar.is_low():
                action_pool = ["hold", "sidestep", "jump_out", "tap", "dash"]
                action_type = random.choice(action_pool)
            elif dist > CONFIG["kick_distance"]:
                if ferocity > 0.5:
                    action_pool = ["run", "dash", "run", "dash"]
                else:
                    action_pool = ["run", "dash", "jump_in", "tap"]
                action_type = random.choice(action_pool)
            elif opponent_pos and self.tracker.is_applying_pressure(player_pos, opponent_pos):
                if risk > 0.4:
                    action_pool = ["move_away", "sidestep", "jump_out", "hold", "dash"]
                else:
                    action_pool = ["sidestep", "jump_out", "hold", "dash", "tap"]
                action_type = random.choice(action_pool)
            else:
                if ferocity > 0.5:
                    action_pool = ["dash", "special", "dash", "tap", "run", "special"]
                elif risk > 0.4:
                    action_pool = ["tap", "hold", "sidestep", "dash", "special"]
                else:
                    action_pool = ["tap", "dash", "special", "run", "hold", "special"]
                action_type = random.choice(action_pool)

        if action_type in ["duck_toward", "duck_block"] and random.random() > crouch_bias:
            action_type = "move_away"

        if chosen_mode == "block":
            if action_type == "duck_toward":
                self.execute_defense(player_pos, opponent_pos, "duck_toward")
                self.defense_action_taken = "duck_toward"
                self.waiting_for_block_outcome = True
            elif action_type == "duck_block":
                self.execute_defense(player_pos, opponent_pos, "duck_block")
                self.defense_action_taken = "duck_block"
                self.waiting_for_block_outcome = True
            elif action_type == "move_away":
                self.execute_defense(player_pos, opponent_pos, "move_away")
                self.defense_action_taken = "move_away"
                self.waiting_for_block_outcome = True
        else:
            # --- BASIC MOVES (ATTACK) --- #
            if action_type in ["tap", "hold"]:
                key, mode = self.choose_movement()
                key = self.get_stable_move_key(key)
                if mode == "tap":
                    self.tap_key(key)
                else:
                    self.hold_key(key, 0.3)
                self.last_movement_action = (key, mode)
            # ...existing code for other actions...

        return action_type

    def update_after_block(self, success):
        # Call this after block outcome is known (e.g., after a frame or event)
        self.last_block_success = success
        self.waiting_for_block_outcome = False
            # ALGORITHM: Always block first if opponent is attacking or about to attack, only attack when safe
        if not self.is_tekken_active():
            return "idle"

        now = time.time()
        if now - self.last_action_time < self.action_cooldown:
            return "idle"
        self.last_action_time = now

        toward, away = self.get_direction_keys(player_pos, opponent_pos)
        dist = self.get_distance(player_pos, opponent_pos)

        risk = self.get_risk_level()
        ferocity = self.get_ferocity_level()
        crouch_bias = max(0.0, min(1.0, CONFIG.get("crouch_defense_bias", 0.2)))

        # Always block first if opponent is attacking or about to attack
        if opponent_attacking:
            predicted_defense = self.get_predicted_defense(distance_type) if distance_type else None
            if predicted_defense:
                action_type = predicted_defense
            else:
                if risk > 0.5:
                    action_pool = ["duck_block", "duck_block", "move_away", "duck_toward", "duck_block"]
                else:
                    action_pool = ["duck_block", "move_away", "duck_block", "duck_toward", "duck_block"]
                action_type = random.choice(action_pool)
            # Force block mode when opponent is attacking
            chosen_mode = "block"
        else:
            # --- ATTACK VS BLOCK DECISION --- #
            # Choose between attack and block based on learned scores
            import random
            total = self.action_mode_scores["attack"] + self.action_mode_scores["block"]
            attack_prob = self.action_mode_scores["attack"] / total
            block_prob = self.action_mode_scores["block"] / total
            chosen_mode = random.choices(["attack", "block"], weights=[attack_prob, block_prob], k=1)[0]
            self.last_action_mode = chosen_mode

            # Select action_type for attack mode
            if self.health_bar.is_low():
                action_pool = ["hold", "sidestep", "jump_out", "tap", "dash"]
                action_type = random.choice(action_pool)
            elif dist > CONFIG["kick_distance"]:
                if ferocity > 0.5:
                    action_pool = ["run", "dash", "run", "dash"]
                else:
                    action_pool = ["run", "dash", "jump_in", "tap"]
                action_type = random.choice(action_pool)
            elif opponent_pos and self.tracker.is_applying_pressure(player_pos, opponent_pos):
                if risk > 0.4:
                    action_pool = ["move_away", "sidestep", "jump_out", "hold", "dash"]
                else:
                    action_pool = ["sidestep", "jump_out", "hold", "dash", "tap"]
                action_type = random.choice(action_pool)
            else:
                if ferocity > 0.5:
                    action_pool = ["dash", "special", "dash", "tap", "run", "special"]
                elif risk > 0.4:
                    action_pool = ["tap", "hold", "sidestep", "dash", "special"]
                else:
                    action_pool = ["tap", "dash", "special", "run", "hold", "special"]
                action_type = random.choice(action_pool)

        if action_type in ["duck_toward", "duck_block"] and random.random() > crouch_bias:
            action_type = "move_away"

        # --- ATTACK VS BLOCK DECISION --- #
        # Choose between attack and block based on learned scores
        import random
        total = self.action_mode_scores["attack"] + self.action_mode_scores["block"]
        attack_prob = self.action_mode_scores["attack"] / total
        block_prob = self.action_mode_scores["block"] / total
        chosen_mode = random.choices(["attack", "block"], weights=[attack_prob, block_prob], k=1)[0]
        self.last_action_mode = chosen_mode

        if chosen_mode == "block":
            if action_type == "duck_toward":
                self.execute_defense(player_pos, opponent_pos, "duck_toward")
                self.defense_action_taken = "duck_toward"
            elif action_type == "duck_block":
                self.execute_defense(player_pos, opponent_pos, "duck_block")
                self.defense_action_taken = "duck_block"
            elif action_type == "move_away":
                self.execute_defense(player_pos, opponent_pos, "move_away")
                self.defense_action_taken = "move_away"
        else:
            # --- BASIC MOVES (ATTACK) --- #
            if action_type in ["tap", "hold"]:
                key, mode = self.choose_movement()
                key = self.get_stable_move_key(key)
                if mode == "tap":
                    self.tap_key(key)
                else:
                    self.hold_key(key, 0.3)
                self.last_movement_action = (key, mode)

    def update_action_mode_score(self, mode, reward):
        # Update the score for attack or block based on reward
        if mode in self.action_mode_scores:
            self.action_mode_scores[mode] = max(0.1, self.action_mode_scores[mode] + reward)

    def update_movement_mode_score(self, key, mode, reward):
        # Update the score for (key, mode) based on reward
        if key in self.movement_mode_scores and mode in self.movement_mode_scores[key]:
            self.movement_mode_scores[key][mode] = max(0.1, self.movement_mode_scores[key][mode] + reward)
            self.movement_mode_history.append((key, mode, reward))

        # --- DASH / RUN --- #
        elif action_type == "dash":
            toward = self.get_stable_move_key(toward)
            self.double_tap(toward)

        elif action_type == "run":
            toward = self.get_stable_move_key(toward)
            self.triple_tap_run(toward)

        # --- JUMP LOGIC --- #
        elif action_type == "jump_in":
            self.tap_key("w")
            toward = self.get_stable_move_key(toward)
            self.tap_key(toward)

        elif action_type == "jump_out":
            self.tap_key("w")
            away = self.get_stable_move_key(away)
            self.tap_key(away)

        # --- CROUCH / DEFENSE --- #
        elif action_type == "crouch":
            self.hold_key("s", 0.4)

        # --- SIDESTEP --- #
        elif action_type == "sidestep":
            self.tap_key("w")

        elif action_type == "special":
            self.special_move(toward)

        if action_type in ["sidestep", "jump_out"] and random.random() < 0.5:
            attack_key = self.combo_manager.choose_key("close")
            self.combo_manager.execute_key(
                attack_key, lambda: self.is_tekken_active() and not self.menu_active
            )

        return action_type

    def is_match_lost(self):
        """Check if player's health has reached zero (match lost)."""
        return self.health_bar.player_health <= 0

    def is_round_won(self):
        """Check if opponent's health has reached zero (round won)."""
        return self.health_bar.opponent_health <= 0

    # ---------------- RISK & FEROCITY ---------------- #
    def get_risk_level(self):
        """Risk level: 0.0 (full health) → 1.0 (near death), based on player health.

        Rises linearly from 0 at risk_caution_hp down to 1.0 at 0 HP.
        Always 0.0 when player HP is at or above risk_caution_hp.
        """
        hp = self.health_bar.player_health
        threshold = CONFIG["risk_caution_hp"]
        if hp >= threshold:
            return 0.0
        return round(1.0 - hp / threshold, 3)

    def get_ferocity_level(self):
        """Ferocity level: 0.0 (opponent at full health) → 1.0 (opponent near zero).

        Rises linearly from 0 at ferocity_hp down to 1.0 at 0 opponent HP.
        Always 0.0 when opponent HP is at or above ferocity_hp.
        """
        if CONFIG.get("aggressive_mode", False):
            return 1.0

        hp = self.health_bar.opponent_health
        threshold = CONFIG["ferocity_hp"]
        if hp >= threshold:
            return 0.0
        return round(1.0 - hp / threshold, 3)

    def update_movement_score(self, action_type, damage_done, damage_taken, opponent_attacking=False, defense_knockdown=False, round_won=False, match_lost=False, airborne_multiplier=1.0):
        """Update movement score with reward multipliers for defense actions and penalties for losses.
        
        Reward Multipliers:
        - Match lost: -300x base reward penalty (player health = 0)
        - Round won: 100x base reward (opponent health = 0)
        - Airborne hit: 15x base, doubles per second airborne + per additional hit
        - duck_toward with simultaneous attack + knockdown: 6x base defense reward
        - successful defense against attack: 3x base defense reward
        - normal offensive action: base damage calculation (damage_done - damage_taken)
        """
        base_reward = float(damage_done) - float(damage_taken)
        reward = base_reward
        
        # Apply match-loss penalty first (300x NEGATIVE multiplier for losing move)
        if match_lost:
            reward = -CONFIG["loss_penalty_multiplier"]
            self.movement_scores[action_type] = max(0.1, self.movement_scores.get(action_type, 1.0) + reward)
            self.movement_history.append((action_type, reward))
            self.logger.debug(f"💀 MATCH LOST! Movement action '{action_type}' penalized {reward:.1f} reward (300x penalty)")
            return  # Skip other multipliers for match loss
        
        # Apply round-win multiplier (100x base reward for winning move)
        if round_won:
            reward = base_reward * CONFIG["round_win_multiplier"]
            self.movement_scores[action_type] = max(0.1, self.movement_scores.get(action_type, 1.0) + reward)
            self.movement_history.append((action_type, reward))
            self.logger.debug(f"🏆 ROUND WON! Movement action '{action_type}' awarded {reward:.1f} reward (100x multiplier)")
            return  # Skip other multipliers for round win

        # Penalize for damage taken: 3x what the same damage would have been worth as a hit
        if damage_taken > 0:
            reward -= CONFIG["damage_taken_penalty_multiplier"] * float(damage_taken)

        # Apply defense multipliers for defense actions against attacking opponent
        if opponent_attacking and action_type in ["duck_toward", "duck_block", "move_away"]:
            if action_type == "duck_toward" and defense_knockdown:
                # Knockdown while defending with simultaneous attack = 6x multiplier
                # Base reward is the defense_reward_multiplier, then multiply by knockdown factor
                reward = CONFIG["defense_reward_multiplier"] * (CONFIG["knockdown_reward_multiplier"] / 3.0)
            else:
                # Successful defense against attack = 3x base defense reward
                # Minimum reward of 3.0 even if no damage dealt
                reward = max(CONFIG["defense_reward_multiplier"], base_reward * CONFIG["defense_reward_multiplier"])
        
        # Apply airborne combo multiplier for hitting airborne opponent
        if airborne_multiplier > 1.0 and damage_done > 0:
            reward *= airborne_multiplier

        # Additional multiplier if player health is low (defensive play is riskier)
        if self.health_bar.is_low():
            reward *= 1.5
        
        self.movement_scores[action_type] = max(0.1, self.movement_scores.get(action_type, 1.0) + reward)
        self.movement_history.append((action_type, reward))

    def get_wall_state(self, player_pos, opponent_pos):
        """Return wall proximity state for the bot or enemy based on arena edges."""
        frame_w = CONFIG["resize_dim"][0]
        margin = CONFIG.get("wall_margin", 60)

        def _near(x):
            return x < margin or x > frame_w - margin

        if _near(opponent_pos[0]):
            return "opponent_cornered"
        if _near(player_pos[0]):
            return "player_cornered"
        return None

    def get_corner_pressure_profile(self):
        """Return tunable wall-pressure settings from a single aggressiveness value."""
        aggression = max(0.0, min(1.0, CONFIG.get("corner_pressure_aggressiveness", 0.65)))
        base_chance = CONFIG.get("corner_pressure_chance", 0.85)
        pressure_chance = max(0.2, min(0.98, base_chance * (0.65 + aggression * 0.55)))
        risk_limit = 0.35 + aggression * 0.55
        allow_long_pressure = aggression >= 0.75
        sequence_length = 2 if aggression < 0.3 else 3 if aggression < 0.75 else 4
        return {
            "aggression": aggression,
            "pressure_chance": pressure_chance,
            "risk_limit": risk_limit,
            "allow_long_pressure": allow_long_pressure,
            "sequence_length": sequence_length,
        }

    def generate_corner_pressure_sequence(self, dtype):
        """Generate a short high-tempo sequence when the enemy is pinned at the wall."""
        profile = self.get_corner_pressure_profile()
        all_keys = list(ATTACK_KEYS)
        all_keys.sort(
            key=lambda k: self.combo_manager.key_scores.get(k, 1.0),
            reverse=True
        )
        top_keys = all_keys[:2]
        fill_pool = all_keys[:max(2, len(all_keys) // 2)]
        sequence = [top_keys[0]]

        while len(sequence) < profile["sequence_length"]:
            if profile["aggression"] > 0.8 and random.random() < 0.6:
                sequence.append(top_keys[0])
            else:
                sequence.append(random.choice(fill_pool))

        if (
            (self.get_ferocity_level() >= 0.5 or profile["aggression"] > 0.7)
            and CONFIG["bottom_attack_keys"]
            and len(sequence) < 4
        ):
            sequence.append(random.choice(CONFIG["bottom_attack_keys"]))
        return sequence

    def probe_distance(self, player_pos, opponent_pos, opponent_attacking, dtype):
        """Move twice toward then twice away to measure distance and optionally lure opponent.

        Only fires when:
        - CONFIG["probe_distance_enabled"] is True
        - opponent is NOT attacking or winding up
        - cooldown since last probe has elapsed

        If the probe triggers an opponent attack (detected via anticipation signal after
        moving forward), the pending counter state is armed so the counter-attack window
        applies on the next iteration.

        Returns the action label used ("probe_forward", "probe_backward") or None if skipped.
        """
        if not CONFIG.get("probe_distance_enabled", True):
            return None
        if opponent_attacking:
            return None
        now = time.time()
        if now - self.last_probe_time < CONFIG["probe_cooldown"]:
            return None

        toward, away = self.get_direction_keys(player_pos, opponent_pos)
        dist_before = self.get_distance(player_pos, opponent_pos)

        # Move forward twice, then back twice to return to roughly original position
        self.double_tap(toward)
        time.sleep(0.06)
        self.double_tap(away)

        self.last_probe_time = now

        # Check if probing forward triggered opponent into attacking (wind-up signal)
        triggered_attack = self.opponent_memory.detect_anticipation_signal(dtype)
        if triggered_attack:
            # Arm counter-attack window: the next frame's defense check will fire counter
            self.last_defense_time = time.time()
            self.pending_counter_defense = "move_away"
            self.pending_counter_distance = dtype
            self.logger.debug(
                f"🔍 PROBE triggered opponent attack! dist_before={dist_before:.0f}"
                f" | dtype={dtype} — counter armed"
            )

        self.probe_history.append({
            "dist_before": dist_before,
            "triggered_attack": triggered_attack,
            "timestamp": now,
        })
        self.logger.debug(
            f"🔍 PROBE: dist={dist_before:.0f} | dtype={dtype}"
            f" | triggered={triggered_attack}"
        )
        return "probe_forward"

    def execute_simultaneous_ju(self):
        """Press J and U simultaneously — Tekken throw/grab at very close range.

        Only fires when:
        - CONFIG["simultaneous_ju_enabled"] is True
        - game window is active

        Both keys are held down together for 0.05 s then released together.
        """
        if not self.is_tekken_active() or self.menu_active:
            return
        pydirectinput.keyDown("j")
        pydirectinput.keyDown("u")
        time.sleep(0.05)
        pydirectinput.keyUp("j")
        pydirectinput.keyUp("u")
        self.last_ju_time = time.time()
        self.logger.debug("🤜 SIMULTANEOUS J+U (throw attempt)")

    def execute_counter_attack(self, distance_type, defense_type):
        """Execute the fastest learned counterattack immediately after a defense.

        Selects the key with the best speed-weighted score (damage / exec_time).
        Records the result to refine future counterattack selection.
        """
        if not self.is_tekken_active() or self.menu_active:
            return
        key = self.combo_manager.get_fastest_counterattack(distance_type, defense_type)
        start = time.time()
        self.combo_manager.execute_key(key, self.is_tekken_active)
        exec_time = time.time() - start
        # Detect hit by comparing current frame against last known frame
        damage_done = 0
        if self.last_frame is not None:
            frame = self.capture_frame()
            if frame is not None:
                _, opp_mask = self.get_masks(frame)
                opponent_pos = self.find_center(opp_mask)
                if self.combo_manager.detect_hit(frame, self.last_frame, opponent_pos):
                    damage_done = 1
                self.last_frame = frame
        self.combo_manager.update_counter_score(defense_type, distance_type, key, damage_done, exec_time)
        self.logger.debug(
            f"⚡ COUNTER: {defense_type} → '{key}' | exec={exec_time * 1000:.0f}ms"
            f" | dist={distance_type} | hit={bool(damage_done)}"
        )

    def execute_combo_step(self, seq):
        """Execute ONE step of a combo (not full combo)."""
        if self.combo_step >= len(seq):
            return

        key = seq[self.combo_step]
        if isinstance(key, (tuple, list)):
            for k in key:
                pydirectinput.keyDown(_normalize_input_unit(k))
            time.sleep(CONFIG["action_delay"])
            for k in reversed(key):
                pydirectinput.keyUp(_normalize_input_unit(k))
        else:
            pydirectinput.press(_normalize_input_unit(key))
            time.sleep(CONFIG["action_delay"])

        self.combo_step += 1

    def do_attack(self, dtype, frame, prev_frame, opponent):
        # ── CONTINUE EXISTING COMBO ──
        if self.combo_active and self.current_combo:
            self.execute_combo_step(self.current_combo)

            hit = self.combo_manager.detect_hit(frame, prev_frame, opponent)
            dd, dt = self.health_bar.get_deltas(frame)

            # ✅ If hit → continue combo
            reward = float(dd) - float(dt)
            if hit:
                reward += 1.5  # bonus for chaining

                # 🔥 extend combo dynamically
                extend_chance = 0.75 if CONFIG.get("aggressive_mode", False) else 0.4
                if random.random() < extend_chance:
                    extra = self.combo_manager.sample_input_unit()
                    self.current_combo.append(extra)

                # 🎯 finisher when enemy low
                if self.health_bar.can_finish() and len(self.current_combo) < 12:
                    if len(self.current_combo) < 2 or self.current_combo[-2:] != ["k", "k"]:
                        self.current_combo += ["k", "k"]
            else:
                # ❌ combo dropped → punish
                reward = -2.0
                if not CONFIG.get("full_combo_mode", False):
                    self.combo_active = False
                    self.combo_step = 0
                    self.current_combo = []

            # combo finished naturally
            if self.combo_step >= len(self.current_combo):
                self.combo_active = False
                self.combo_step = 0

            seq_used = list(self.current_combo) if self.current_combo else [self.combo_manager.choose_key(dtype)]
            exec_time = max(0.01, time.time() - self.current_combo_start_time)
            airborne_multiplier = self.calculate_airborne_multiplier() if self.opponent_airborne and dd > 0 else 1.0
            self.combo_manager.update_sequence(
                seq_used,
                dd,
                dt,
                exec_time,
                self.is_round_won(),
                self.is_match_lost(),
                airborne_multiplier,
                hits_landed=1 if hit else 0,
                distance_type=dtype,
            )
            return dd, dt

        # ── START NEW COMBO ──
        force_chain = CONFIG.get("aggressive_mode", False)
        if force_chain:
            seq = self.generate_adaptive_sequence(dtype, False)
        elif random.random() < CONFIG.get("rapid_chain_chance", 0.70):
            min_len, max_len = _get_combo_length_bounds(4, 6)
            seq = self.combo_manager.generate_rapid_chain_pattern(min_len, max_len)
        else:
            seq = self.generate_adaptive_sequence(dtype, False)
        self.current_combo = list(seq)
        self.combo_step = 0
        self.combo_active = True
        self.current_combo_start_time = time.time()

        return 0, 0

    # ---------------- SHUTDOWN REVIEW ---------------- #
    def shutdown_review(self):
        """Perform post-session review and performance optimization using existing algorithms."""
        self.logger.debug("\n" + "=" * 60)
        self.logger.debug("🔍 SHUTDOWN REVIEW & OPTIMIZATION")
        self.logger.debug("=" * 60)

        # --- 1. Prune combo memory: remove noise entries with near-zero signal ---
        before_count = len(self.combo_manager.combo_memory)
        self.combo_manager.combo_memory = {
            k: v for k, v in self.combo_manager.combo_memory.items()
            if abs(v) > 0.5
        }
        pruned_combos = before_count - len(self.combo_manager.combo_memory)
        self.logger.debug(f"  Combos pruned: {before_count} → {len(self.combo_manager.combo_memory)} ({pruned_combos} removed)")

        # --- 2. Validate best_combos against updated combo_memory ---
        before_best = len(self.combo_manager.best_combos)
        self.combo_manager.best_combos = deque(
            (seq for seq in self.combo_manager.best_combos
             if seq in self.combo_manager.combo_memory
             and self.combo_manager.combo_memory[seq] > 2),
            maxlen=20
        )
        self.logger.debug(f"  Best combos validated: {before_best} → {len(self.combo_manager.best_combos)}")

        # --- 3. Normalize key scores (soft decay toward 1.0 to prevent score inflation) ---
        for key in self.combo_manager.key_scores:
            self.combo_manager.key_scores[key] = max(0.1, self.combo_manager.key_scores[key] * 0.9 + 0.1)

        # --- 4. Normalize movement scores (same soft decay) ---
        for key in self.movement_scores:
            self.movement_scores[key] = max(0.1, self.movement_scores[key] * 0.9 + 0.1)

        # --- 5. Prune weak Markov transitions (noise: fewer than 2 observations) ---
        pruned_transitions = 0
        for distance in ["close", "medium", "long"]:
            trans = self.opponent_memory.move_transition_by_distance[distance]
            empty_from_keys = []
            for from_key in list(trans.keys()):
                weak_keys = [k for k, count in trans[from_key].items() if count < 2]
                for k in weak_keys:
                    del trans[from_key][k]
                    pruned_transitions += 1
                if not trans[from_key]:
                    empty_from_keys.append(from_key)
            for k in empty_from_keys:
                del trans[k]
        self.logger.debug(f"  Weak Markov transitions pruned: {pruned_transitions}")

        # --- 6. Export learned opponent sequences to JSON for next session ---
        export_data = self.opponent_memory.export_learned_sequences()
        export_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opponent_memory.json")
        try:
            with open(export_path, "w") as f:
                json.dump(export_data, f, indent=2)
            self.logger.debug("  Opponent memory saved → opponent_memory.json")
        except Exception as e:
            self.logger.debug(f"  Failed to save opponent memory: {e}")

        # --- 7. Print final optimization summary ---
        opp_stats = self.opponent_memory.get_learning_progress()
        best_attack_key = max(self.combo_manager.key_scores, key=lambda k: self.combo_manager.key_scores[k])
        best_move_key = max(self.movement_scores, key=lambda k: self.movement_scores[k])
        self.logger.debug(f"\n  OPTIMIZATION SUMMARY")
        self.logger.debug(f"  Best attack key:       {best_attack_key}  (score={self.combo_manager.key_scores[best_attack_key]:.2f})")
        self.logger.debug(f"  Best movement key:     {best_move_key}  (score={self.movement_scores[best_move_key]:.2f})")
        self.logger.debug(f"  Best combos retained:  {len(self.combo_manager.best_combos)}")
        self.logger.debug(f"  New long combos found: {len(self.combo_manager.first_time_long_combo_rewards)}")
        self.logger.debug(f"  Discovery points:      {self.combo_manager.total_combo_discovery_points:.0f}")
        self.logger.debug(f"  Opponent attacks seen: {opp_stats['total_attacks_observed']}")
        self.logger.debug(f"  Opponent pattern:      {opp_stats['aggression_pattern']}")
        self.logger.debug(f"  Exploit at distance:   {opp_stats['weakest_distance']}")
        self.logger.debug(f"  Dangerous distance:    {opp_stats['most_dangerous_distance']}")

        # --- 8. Save counter scores and key exec times to bot_state.json ---
        state_data = {
            "counter_scores": {
                "|".join(k): v
                for k, v in self.combo_manager.counter_scores.items()
            },
            "key_exec_time_avgs": {
                key: (sum(times) / len(times)) if times else 0.05
                for key, times in self.combo_manager.key_exec_times.items()
            },
            "combo_manager_state": self.combo_manager.export_state(),
            "movement_scores": self.movement_scores,
            "opponent_memory_state": self.opponent_memory.export_learned_sequences(),
            "runtime_profile": {
                "base_aggression": CONFIG.get("base_aggression"),
                "prediction_weight": CONFIG.get("prediction_weight"),
                "interrupt_confidence_threshold": CONFIG.get("interrupt_confidence_threshold"),
                "anticipation_learning_rate": CONFIG.get("anticipation_learning_rate"),
                "combo_min_length": CONFIG.get("combo_min_length"),
                "max_combo_length": CONFIG.get("max_combo_length"),
                "new_combo_min_hits": CONFIG.get("new_combo_min_hits"),
                "new_combo_discovery_points": CONFIG.get("new_combo_discovery_points"),
            }
        }
        state_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot_state.json")
        try:
            with open(state_path, "w") as f:
                json.dump(state_data, f, indent=2)
            self.logger.debug("  Counter scores saved → bot_state.json")
        except Exception as e:
            self.logger.debug(f"  Failed to save bot state: {e}")

        self.logger.debug("=" * 60)
        self.logger.debug("✅ Optimization complete.")
        self.logger.debug("=" * 60 + "\n")

    # ---------------- DASHBOARD ---------------- #
    def update_dashboard(self):
        if self.fig is None:
            return

        self.ax_combos.cla()
        self.ax_fps.cla()

        labels = []
        scores = []
        colors = []

        for dtype in COMBOS:
            dtype_keys = self.all_keys
            dtype_scores = []

            for key in dtype_keys:              # FIX 10: correctly indented inside for-dtype loop
                score = self.combo_manager.key_scores.get(key, 1.0)
                dtype_scores.append(score)
                labels.append(f"{dtype}:{key}")
                scores.append(score)

            if dtype_scores:
                max_idx = dtype_scores.index(max(dtype_scores))
                for i in range(len(dtype_keys)):
                    colors.append("green" if i == max_idx else "blue")
            else:
                colors.extend(["blue"] * len(dtype_keys))

        for key in CONFIG["movement_keys"]:
            labels.append(f"move:{key}")
            scores.append(self.movement_scores.get(key, 1.0))
            colors.append("orange")

        self.ax_combos.bar(labels, scores, color=colors)
        self.ax_combos.set_ylabel("Score")
        self.ax_combos.set_title("Damage and Movement Key Learning")
        self.ax_combos.tick_params(axis="x", rotation=45)

        if self.fps_history:
            self.ax_fps.plot(list(self.fps_history), color="orange")
        self.ax_fps.set_ylabel("FPS")
        self.ax_fps.set_ylim(0, 200)
        self.ax_fps.set_title("FPS History")

        plt.tight_layout()
        plt.pause(0.001)

    # ---------------- MAIN LOOP ---------------- #
    def bot_loop(self):
        prev_frame = None
        last_time = time.time()
        training_sessions = 0

        while self.bot_running:
            if not self.is_tekken_active():
                print("[Bot] Waiting for Tekken window... (title:", CONFIG["tekken_window_title"], ")")
                self.logger.debug("Waiting for Tekken window...")
                time.sleep(1)
                continue

            frame = self.capture_frame()
            if frame is None:
                continue

            player_mask, opponent_mask = self.get_masks(frame)
            player = self.find_center(player_mask)
            opponent = self.find_center(opponent_mask)

            # Still update health tracking regardless of position detection
            damage_done, damage_taken = self.health_bar.get_deltas(frame)

            # Only execute actions if valid positions detected
            if player is not None and opponent is not None:
                self.update_player_position_history(player)
                if self.is_player_stuck():
                    self.spam_y_until_freed()
                    prev_frame = frame
                    self.last_frame = frame
                    time.sleep(0.02)
                    continue

                training_sessions += 1
                self.tracker.update(opponent)
                dx, dy = self.tracker.predict_direction()
                predicted_opponent = (opponent[0] + dx, opponent[1] + dy)
                dist = self.get_distance(player, predicted_opponent)
                dtype = self.get_distance_type(dist)
                wall_state = self.get_wall_state(player, opponent)
                self.prev_opponent_attacking = self.opponent_attacking
                opponent_pressure = self.tracker.is_applying_pressure(player, opponent)
                
                # Detect if opponent is attacking
                opponent_attacking, attack_intensity = self.detect_opponent_attack(frame, prev_frame, opponent)

                # Record raw intensity every frame for input anticipation learning
                self.opponent_memory.record_intensity_sample(dtype, attack_intensity)

                # Anticipate attack: rising intensity below full threshold = opponent winding up
                # Risk scaling: lower effective threshold so wind-up is detected earlier at high risk
                _risk_now = self.get_risk_level()
                _eff_ant = max(10, int(
                    self.opponent_memory.anticipation_threshold * (1.0 - _risk_now * 0.7)
                ))
                if (not opponent_attacking and
                        (opponent_pressure or dist < CONFIG["kick_distance"] or wall_state == "player_cornered") and
                        self.opponent_memory.detect_anticipation_signal(dtype, threshold_override=_eff_ant)):
                    opponent_attacking = True
                    self.logger.debug(
                        f"⚠️ ANTICIPATE: wind-up at {dtype}"
                        f" | risk={_risk_now:.2f} | eff_threshold={_eff_ant}"
                    )

                if opponent_attacking:
                    self.last_attack_intensity = attack_intensity
                    self.opponent_attacking = True
                    
                    # Record this attack in opponent memory
                    self.opponent_memory.record_attack(dtype, attack_intensity, damage_taken)
                    self.opponent_memory.record_context_attack(
                        dtype,
                        attack_intensity,
                        player_health_low=self.health_bar.is_low(),
                        player_retreating=(dx < 0)  # Moving away from opponent
                    )
                    
                    # Record move sequence for prediction
                    self.opponent_memory.record_move_sequence(dtype, attack_intensity)
                else:
                    self.opponent_attacking = False

                # Detect and update opponent airborne state (optional: disabled in fast mode)
                if CONFIG.get("airborne_tracking_enabled", False):
                    is_airborne_now = self.detect_opponent_airborne(opponent)
                    if is_airborne_now and not self.opponent_airborne:
                        self.opponent_airborne = True
                        self.airborne_start_time = time.time()
                        self.airborne_hit_count = 0
                    elif not is_airborne_now and self.opponent_airborne:
                        self.opponent_airborne = False
                        self.airborne_hit_count = 0
                        self.airborne_start_time = 0.0
                else:
                    self.opponent_airborne = False
                    self.airborne_hit_count = 0
                    self.airborne_start_time = 0.0

                opponent_exposed = (
                    self.prev_opponent_attacking
                    and not opponent_attacking
                    and damage_taken == 0
                )
                if opponent_exposed:
                    self.last_opponent_exposed_time = time.time()
                    self.last_successful_defense_time = self.last_opponent_exposed_time
                    self.last_attack_end_time = self.last_opponent_exposed_time

                # Menu open: keep observing but skip all key inputs
                if self.menu_active:
                    prev_frame = frame
                    self.last_frame = frame
                    continue

                now_ts = time.time()
                counter_age = now_ts - self.last_defense_time if self.pending_counter_defense is not None else 0.0
                lighted_window = CONFIG.get("lighted_counter_window", self.counter_window)
                exposure_grace = CONFIG.get("lighted_exposure_grace", 0.25)
                response_delay = CONFIG.get("counter_response_delay", 0.18)
                followup_window = CONFIG.get("counter_followup_window", 0.9)
                max_counter_window = max(self.counter_window, lighted_window, response_delay + followup_window)
                requires_success = CONFIG.get("counter_requires_successful_defense", True)
                defense_success_window_open = (
                    (not requires_success)
                    or (
                        self.last_successful_defense_time > 0.0
                        and (now_ts - self.last_successful_defense_time) <= followup_window
                    )
                )
                counter_wait_ready = counter_age >= response_delay and defense_success_window_open
                corner_profile = self.get_corner_pressure_profile()
                lighted_attack_ready = (
                    wall_state == "player_cornered"
                    and self.pending_counter_defense is not None
                    and not opponent_attacking
                    and counter_wait_ready
                    and counter_age <= lighted_window
                    and (
                        opponent_exposed
                        or (now_ts - self.last_opponent_exposed_time) <= exposure_grace
                    )
                )

                proactive_attack_mode = (
                    not opponent_attacking
                    and self.pending_counter_defense is None
                    and wall_state != "player_cornered"
                    and self.get_risk_level() < 0.85
                    and random.random() < CONFIG.get("proactive_attack_independence", 0.8)
                )
                if CONFIG.get("aggressive_mode", False):
                    proactive_attack_mode = not opponent_attacking and self.pending_counter_defense is None

                # Distance probe: skip in fast mode to reduce latency
                if (not CONFIG.get("fast_mode", True)
                    and CONFIG.get("probe_distance_enabled", True)
                        and not opponent_attacking
                        and self.pending_counter_defense is None
                        and random.random() < 0.15):
                    self.probe_distance(player, opponent, opponent_attacking, dtype)

                # Counter-attack window: fire fastest learned counter right after defense clears
                if lighted_attack_ready:
                    counter_distance = self.pending_counter_distance or dtype
                    self.execute_counter_attack(counter_distance, self.pending_counter_defense)
                    self.logger.debug(
                        f"💡 LIGHTED ATTACK: defended successfully | enemy exposed | dist={counter_distance}"
                    )
                    self.pending_counter_defense = None
                    self.pending_counter_distance = None
                elif (self.pending_counter_defense is not None
                        and not opponent_attacking
                        and wall_state != "player_cornered"
                    and counter_wait_ready
                        and counter_age <= self.counter_window):
                    self.execute_counter_attack(self.pending_counter_distance, self.pending_counter_defense)
                    self.pending_counter_defense = None
                    self.pending_counter_distance = None
                elif (self.pending_counter_defense is not None
                        and counter_age >= max_counter_window):
                    self.pending_counter_defense = None
                    self.pending_counter_distance = None
                elif (wall_state == "opponent_cornered"
                        and self.pending_counter_defense is None
                        and not opponent_attacking
                        and self.get_risk_level() <= corner_profile["risk_limit"]
                        and (corner_profile["allow_long_pressure"] or dtype != "long")
                        and random.random() < corner_profile["pressure_chance"]):
                    sequence = self.generate_corner_pressure_sequence(dtype)
                    exec_time = self.combo_manager.execute_sequence(sequence)
                    if self.combo_manager.detect_hit(frame, prev_frame, opponent):
                        damage_done += 1
                    airborne_multiplier = 1.0
                    if self.opponent_airborne and damage_done > 0:
                        self.airborne_hit_count += 1
                        airborne_multiplier = self.calculate_airborne_multiplier()
                        self.logger.debug(
                            f"🚀 AIRBORNE HIT (corner)! Hit #{self.airborne_hit_count} "
                            f"| t={time.time()-self.airborne_start_time:.1f}s | multiplier={airborne_multiplier:.0f}x"
                        )
                    match_lost = self.is_match_lost()
                    round_won = self.is_round_won()
                    
                    self.combo_manager.update_sequence(sequence, damage_done, damage_taken, exec_time, round_won, match_lost, airborne_multiplier, hits_landed=hits_landed)
                    self.logger.debug(
                        f"🏙️ CORNER PRESS: {'-'.join(sequence)} | enemy=cornered | dist={dtype}"
                        f" | aggr={corner_profile['aggression']:.2f}"
                    )
                elif (not proactive_attack_mode) and self.should_maneuver(dist, opponent_pressure, opponent_attacking, wall_state):
                    action = self.enhanced_maneuver(player, opponent, opponent_attacking, dtype)

                    # Track defense action: arm pending counter for next iteration
                    if action in ["duck_toward", "duck_block", "move_away"]:
                        self.last_defense_time = time.time()
                        self.pending_counter_defense = action
                        self.pending_counter_distance = dtype

                    # Detect knockdown (health drop when defending with duck_toward)
                    defense_knockdown = False
                    if action in ["duck_toward", "duck_block", "move_away"] and opponent_attacking:
                        # Knockdown detected if opponent health drops significantly
                        defense_knockdown = damage_done > 0
                    
                    # Calculate airborne combo reward multiplier
                    airborne_multiplier = 1.0
                    if self.opponent_airborne and damage_done > 0:
                        self.airborne_hit_count += 1
                        airborne_multiplier = self.calculate_airborne_multiplier()
                        self.logger.debug(
                            f"🚀 AIRBORNE HIT (move)! Hit #{self.airborne_hit_count} "
                            f"| t={time.time()-self.airborne_start_time:.1f}s | multiplier={airborne_multiplier:.0f}x"
                        )

                    # Check if match was lost or round was won
                    match_lost = self.is_match_lost()
                    round_won = self.is_round_won()
                    
                    self.update_movement_score(action, damage_done, damage_taken, opponent_attacking, defense_knockdown, round_won, match_lost, airborne_multiplier)
                    self.logger.debug(
                        f"action=move:{action} | dist={dist} | pressure={opponent_pressure} "
                        f"| reward={damage_done - damage_taken} | dx={dx}"
                        + (f" | wall={wall_state}" if wall_state else "")
                    )
                else:
                    # Simultaneous J+U throw: ~30% chance at close range vs passive/retreating opponent
                    ju_conditions = (
                        CONFIG.get("simultaneous_ju_enabled", True)
                        and dtype == "close"
                        and not opponent_attacking
                        and not opponent_pressure
                        and dx > 0  # opponent moving away (retreating)
                        and random.random() < 0.30
                        and time.time() - self.last_ju_time > 1.5
                    )
                    if ju_conditions:
                        self.execute_simultaneous_ju()
                        # Score the throw attempt as an opportunistic attack key press
                        ju_hits = 2 if damage_done > 0 else 0
                        self.combo_manager.update_sequence(["j", "u"], damage_done, damage_taken, 0.05, False, False, 1.0, hits_landed=ju_hits)
                    else:
                        pred_signal = self.opponent_memory.get_prediction_signal(dtype)
                        interrupt_ready = (
                            pred_signal
                            and pred_signal["commitment_score"] >= CONFIG.get("interrupt_confidence_threshold", 0.55)
                            and not opponent_attacking
                        )

                        # Keep combo pressure active: continue confirmed strings instead of full random reset each loop.
                        if interrupt_ready and not self.combo_active and random.random() < 0.35:
                            self.current_combo = self.generate_adaptive_sequence(dtype, True)
                            self.combo_step = 0
                            self.combo_active = True
                            self.current_combo_start_time = time.time()

                        dd_step, dt_step = self.do_attack(dtype, frame, prev_frame, opponent)
                        damage_done += dd_step
                        damage_taken += dt_step
                        
                        # Calculate airborne combo reward multiplier
                        airborne_multiplier = 1.0
                        if self.opponent_airborne and damage_done > 0:
                            self.airborne_hit_count += 1
                            airborne_multiplier = self.calculate_airborne_multiplier()
                            self.logger.debug(
                                f"🚀 AIRBORNE HIT (attack)! Hit #{self.airborne_hit_count} "
                                f"| t={time.time()-self.airborne_start_time:.1f}s | multiplier={airborne_multiplier:.0f}x"
                            )

                        self.logger.debug(
                            f"action=attack:chain step={self.combo_step} active={self.combo_active} | dist={dist} | pressure={opponent_pressure} "
                            f"| reward={damage_done - damage_taken} | dx={dx}"
                            + (f" | pred={pred_signal['commitment_score']:.2f}" if pred_signal else "")
                        )

                if training_sessions % CONFIG["session_update_interval"] == 0:
                    opp_stats = self.opponent_memory.get_learning_progress()
                    seq_pred = self.opponent_memory.predict_next_move_from_sequence(dtype) if dtype else None
                    strategy = self.get_offensive_strategy(dtype) if dtype else None
                    
                    seq_info = f" seq_pred={seq_pred['predicted_next_move']}" if seq_pred else ""
                    strategy_info = f" strat={strategy['attack_intensity']}" if strategy else ""
                    weak_dist = opp_stats.get('weakest_distance', '?')
                    airborne_info = f" airborne=yes(hits={self.airborne_hit_count},t={time.time()-self.airborne_start_time:.1f}s)" if self.opponent_airborne else ""
                    risk_info = f" risk={self.get_risk_level():.2f} ferocity={self.get_ferocity_level():.2f}"
                    wall_info = f" wall={wall_state}" if wall_state else ""

                    self.logger.debug(
                        f"[Session {training_sessions}] periodic update | hp={self.health_bar.player_health} "
                        f"| opp_hp={self.health_bar.opponent_health} | combos_learned={len(self.combo_manager.best_combos)} "
                        f"| opp_attacks_seen={opp_stats['total_attacks_observed']} "
                        f"| opp_pattern={opp_stats['aggression_pattern']} | exploit={weak_dist}{seq_info}{strategy_info}{airborne_info}{risk_info}{wall_info}"
                    )

            now = time.time()
            dt = now - last_time
            last_time = now
            fps = 1 / dt if dt > 0 else 0
            self.fps_history.append(fps)
            self.frame_counter += 1
            if self.frame_counter % max(1, CONFIG.get("fps_log_interval", 12)) == 0:
                self.logger.log_fps(now, fps)

            if CONFIG.get("show_live_dashboard", False):
                self.update_dashboard()

            prev_frame = frame
            self.last_frame = frame

            time.sleep(CONFIG.get("loop_sleep", 0.005))

        self.shutdown_review()


# ---------------- RUN ---------------- #
if __name__ == "__main__":               # FIX 11: was if name == "main"
    bot = TekkenBot()
    threading.Thread(target=listen_for_record_commands, args=(bot,), daemon=True).start()
    keyboard.add_hotkey("esc", lambda: setattr(bot, "bot_running", False))
    print("Starting bot... Press ESC to stop")
    bot.bot_loop()
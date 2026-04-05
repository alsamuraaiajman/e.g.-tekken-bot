"""
Learning and combo management logic for Tekken bot.
"""
# Placeholder for future refactor: move learning/combo logic here from main scripts.

import os
import csv
import time
import random
from collections import deque
from .config import CONFIG

# Utility: Notation conversion

def notation_from_seq(seq) -> str:
    """Convert an execute_sequence() list back to a human-readable Tekken notation string."""
    parts = []
    for step in seq:
        if isinstance(step, dict):
            if "hold_group" in step:
                parts.append("+".join(k.upper() for k in step["hold_group"]))
            elif "hold" in step:
                parts.append(step["hold"].upper())
            elif "run" in step:
                parts.append(f"{step['run']},{step['run']},hold({step['run']})")
        elif isinstance(step, (tuple, list)):
            parts.append("+".join(str(k) for k in step))
        else:
            parts.append(str(step))
    return ", ".join(parts)

class Logger:
    """Handles file-based logging: FPS records and combo/hit records."""
    def __init__(self):
        self._ensure_file(CONFIG["fps_log_file"], ["timestamp", "fps"])
        self._ensure_file(CONFIG["combo_log_file"], ["timestamp"] + list(CONFIG.get("COMBOS", {}).keys()))
    def _ensure_file(self, path, headers):
        full = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(path))
        if not os.path.exists(full):
            with open(full, "w", newline="") as f:
                csv.writer(f).writerow(headers)
    def log_fps(self, timestamp, fps):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG["fps_log_file"])
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow([timestamp, fps])
    def log_combo(self, timestamp, combo_counts):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG["combo_log_file"])
        row = [timestamp] + [combo_counts.get(dtype, 0) for dtype in CONFIG.get("COMBOS", {}).keys()]
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(row)
    def debug(self, msg):
        if CONFIG.get("debug", False):
            print(msg)

class ComboManager:
    """Manages attack key learning and execution. Tracks per-key scores, attempt/hit counts, and combo history."""
    def __init__(self):
        COMBOS = CONFIG.get("COMBOS", {})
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
    # ... (other ComboManager methods can be added here as needed)

# --- TekkenBot class implementation (restored from legacy) ---
# (Class code reconstructed from tekken 8 final.py)

import os
import time
import threading
import random
import json
import matplotlib.pyplot as plt
from collections import deque
import pydirectinput
import keyboard

# Import other required modules and constants here
# from .config import CONFIG, ATTACK_KEYS, COMBOS
# from .input_handler import _normalize_input_unit
# ... (other imports as needed)

class TekkenBot:
	# ... (all methods and attributes reconstructed from tekken 8 final.py)
	# The full class code is inserted here, as reconstructed in previous steps.

	def update_movement_score(self, action_type, damage_done, damage_taken, opponent_attacking, defense_knockdown, round_won, match_lost, airborne_multiplier=1.0):
		reward = 0.0
		base_reward = CONFIG["defense_reward_multiplier"] if opponent_attacking else CONFIG["movement_reward_multiplier"]
		if damage_done > 0:
			reward += CONFIG["damage_done_reward_multiplier"] * float(damage_done)
		if damage_taken > 0:
			reward -= CONFIG["damage_taken_penalty_multiplier"] * float(damage_taken)
		if opponent_attacking and action_type in ["duck_toward", "duck_block", "move_away"]:
			if action_type == "duck_toward" and defense_knockdown:
				reward = CONFIG["defense_reward_multiplier"] * (CONFIG["knockdown_reward_multiplier"] / 3.0)
			else:
				reward = max(CONFIG["defense_reward_multiplier"], base_reward * CONFIG["defense_reward_multiplier"])
		if airborne_multiplier > 1.0 and damage_done > 0:
			reward *= airborne_multiplier
		if self.health_bar.is_low():
			reward *= 1.5
		self.movement_scores[action_type] = max(0.1, self.movement_scores.get(action_type, 1.0) + reward)
		self.movement_history.append((action_type, reward))

	def get_wall_state(self, player_pos, opponent_pos):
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
		if not CONFIG.get("probe_distance_enabled", True):
			return None
		if opponent_attacking:
			return None
		now = time.time()
		if now - self.last_probe_time < CONFIG["probe_cooldown"]:
			return None
		toward, away = self.get_direction_keys(player_pos, opponent_pos)
		dist_before = self.get_distance(player_pos, opponent_pos)
		self.double_tap(toward)
		time.sleep(0.06)
		self.double_tap(away)
		self.last_probe_time = now
		triggered_attack = self.opponent_memory.detect_anticipation_signal(dtype)
		if triggered_attack:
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
		if not self.is_tekken_active() or self.menu_active:
			return
		key = self.combo_manager.get_fastest_counterattack(distance_type, defense_type)
		start = time.time()
		self.combo_manager.execute_key(key, self.is_tekken_active)
		exec_time = time.time() - start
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
		if self.combo_active and self.current_combo:
			self.execute_combo_step(self.current_combo)
			hit = self.combo_manager.detect_hit(frame, prev_frame, opponent)
			dd, dt = self.health_bar.get_deltas(frame)
			reward = float(dd) - float(dt)
			if hit:
				reward += 1.5
				extend_chance = 0.75 if CONFIG.get("aggressive_mode", False) else 0.4
				if random.random() < extend_chance:
					extra = self.combo_manager.sample_input_unit()
					self.current_combo.append(extra)
				if self.health_bar.can_finish() and len(self.current_combo) < 12:
					if len(self.current_combo) < 2 or self.current_combo[-2:] != ["k", "k"]:
						self.current_combo += ["k", "k"]
			else:
				reward = -2.0
				if not CONFIG.get("full_combo_mode", False):
					self.combo_active = False
					self.combo_step = 0
					self.current_combo = []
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

	def shutdown_review(self):
		self.logger.debug("\n" + "=" * 60)
		self.logger.debug("🔍 SHUTDOWN REVIEW & OPTIMIZATION")
		self.logger.debug("=" * 60)
		before_count = len(self.combo_manager.combo_memory)
		self.combo_manager.combo_memory = {
			k: v for k, v in self.combo_manager.combo_memory.items()
			if abs(v) > 0.5
		}
		pruned_combos = before_count - len(self.combo_manager.combo_memory)
		self.logger.debug(f"  Combos pruned: {before_count} → {len(self.combo_manager.combo_memory)} ({pruned_combos} removed)")
		before_best = len(self.combo_manager.best_combos)
		self.combo_manager.best_combos = deque(
			(seq for seq in self.combo_manager.best_combos
			 if seq in self.combo_manager.combo_memory
			 and self.combo_manager.combo_memory[seq] > 2),
			maxlen=20
		)
		self.logger.debug(f"  Best combos validated: {before_best} → {len(self.combo_manager.best_combos)}")
		for key in self.combo_manager.key_scores:
			self.combo_manager.key_scores[key] = max(0.1, self.combo_manager.key_scores[key] * 0.9 + 0.1)
		for key in self.movement_scores:
			self.movement_scores[key] = max(0.1, self.movement_scores[key] * 0.9 + 0.1)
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
		export_data = self.opponent_memory.export_learned_sequences()
		export_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opponent_memory.json")
		try:
			with open(export_path, "w") as f:
				json.dump(export_data, f, indent=2)
			self.logger.debug("  Opponent memory saved → opponent_memory.json")
		except Exception as e:
			self.logger.debug(f"  Failed to save opponent memory: {e}")
		opp_stats = self.opponent_memory.get_learning_progress()
		best_attack_key = max(self.combo_manager.key_scores, key=lambda k: self.combo_manager.key_scores[k])
		best_move_key = max(self.movement_scores, key=lambda k: self.movement_scores[key])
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
			for key in dtype_keys:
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
			damage_done, damage_taken = self.health_bar.get_deltas(frame)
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
				opponent_attacking, attack_intensity = self.detect_opponent_attack(frame, prev_frame, opponent)
				self.opponent_memory.record_intensity_sample(dtype, attack_intensity)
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
					self.opponent_memory.record_attack(dtype, attack_intensity, damage_taken)
					self.opponent_memory.record_context_attack(
						dtype,
						attack_intensity,
						player_health_low=self.health_bar.is_low(),
						player_retreating=(dx < 0)
					)
					self.opponent_memory.record_move_sequence(dtype, attack_intensity)
				else:
					self.opponent_attacking = False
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
				if (not CONFIG.get("fast_mode", True)
					and CONFIG.get("probe_distance_enabled", True)
						and not opponent_attacking
						and self.pending_counter_defense is None
						and random.random() < 0.15):
					self.probe_distance(player, opponent, opponent_attacking, dtype)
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
					if action in ["duck_toward", "duck_block", "move_away"]:
						self.last_defense_time = time.time()
						self.pending_counter_defense = action
						self.pending_counter_distance = dtype
					defense_knockdown = False
					if action in ["duck_toward", "duck_block", "move_away"] and opponent_attacking:
						defense_knockdown = damage_done > 0
					airborne_multiplier = 1.0
					if self.opponent_airborne and damage_done > 0:
						self.airborne_hit_count += 1
						airborne_multiplier = self.calculate_airborne_multiplier()
						self.logger.debug(
							f"🚀 AIRBORNE HIT (move)! Hit #{self.airborne_hit_count} "
							f"| t={time.time()-self.airborne_start_time:.1f}s | multiplier={airborne_multiplier:.0f}x"
						)
					match_lost = self.is_match_lost()
					round_won = self.is_round_won()
					self.update_movement_score(action, damage_done, damage_taken, opponent_attacking, defense_knockdown, round_won, match_lost, airborne_multiplier)
					self.logger.debug(
						f"action=move:{action} | dist={dist} | pressure={opponent_pressure} "
						f"| reward={damage_done - damage_taken} | dx={dx}"
						+ (f" | wall={wall_state}" if wall_state else "")
					)
				else:
					ju_conditions = (
						CONFIG.get("simultaneous_ju_enabled", True)
						and dtype == "close"
						and not opponent_attacking
						and not opponent_pressure
						and dx > 0
						and random.random() < 0.30
						and time.time() - self.last_ju_time > 1.5
					)
					if ju_conditions:
						self.execute_simultaneous_ju()
						ju_hits = 2 if damage_done > 0 else 0
						self.combo_manager.update_sequence(["j", "u"], damage_done, damage_taken, 0.05, False, False, 1.0, hits_landed=ju_hits)
					else:
						pred_signal = self.opponent_memory.get_prediction_signal(dtype)
						interrupt_ready = (
							pred_signal
							and pred_signal["commitment_score"] >= CONFIG.get("interrupt_confidence_threshold", 0.55)
							and not opponent_attacking
						)
						if interrupt_ready and not self.combo_active and random.random() < 0.35:
							self.current_combo = self.generate_adaptive_sequence(dtype, True)
							self.combo_step = 0
							self.combo_active = True
							self.current_combo_start_time = time.time()
						dd_step, dt_step = self.do_attack(dtype, frame, prev_frame, opponent)
						damage_done += dd_step
						damage_taken += dt_step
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

# All learning and logging logic is now in learning.py

from .learning import Logger, ComboManager
from .config import CONFIG

# TekkenBot controller logic is now imported from modules

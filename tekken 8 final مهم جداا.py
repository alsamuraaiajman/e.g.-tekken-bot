
# Tekken 8 Bot main orchestration (all logic is now in modules)
from tekken_8_bot.input_handler import is_escape_pressed, is_hotkey_pressed, disable_quick_edit
from tekken_8_bot.command_listener import listen_for_record_commands

    print("[DEBUG] TekkenBot class body executing")
    """
    Main bot controller. Composes HealthBar, Logger, ComboManager,
    and OpponentTracker to run the full game loop.
    """

    def __init__(self):
        print("[DEBUG] TekkenBot __init__ called")
        self.bot_dir = os.path.dirname(os.path.abspath(__file__))
        self.bot_running = True
        self.waiting_for_block_outcome = False
        self.last_block_success = None
        # Attack vs block learning
        self.action_mode_scores = {"attack": 10.0, "block": 0.5}  # Strong attack bias
        self.last_action_mode = None
        # Movement hold/tap learning
        self.movement_mode_scores = {key: {"hold": 1.0, "tap": 1.0} for key in CONFIG["movement_keys"]}
        self.movement_mode_history = deque(maxlen=30)  # (key, mode, reward)

        # Human game recorder for learning from player games
        self.human_game_recorder = HumanGameRecorder()

        self.health_bar = HealthBar(CONFIG, self.bot_dir)
        self.logger = Logger()
        self.combo_manager = ComboManager()
        self.combo_manager.key_scores = {k: 2.0 for k in self.combo_manager.key_scores}  # Boost all attack key weights
        self.shared_state = RuntimeSharedState()
        self.combo_manager.shared_state = self.shared_state
        self.tracker = OpponentTracker()
        self.opponent_memory = OpponentMoveMemory()

        self.all_keys = self.combo_manager.all_keys

        self.movement_scores = {key: 1.0 for key in CONFIG["movement_keys"]}
        # Encourage forward movement
        if "d" in self.movement_scores:
            self.movement_scores["d"] = 2.0
        if "a" in self.movement_scores:
            self.movement_scores["a"] = 1.5
        self.movement_history = deque(maxlen=20)

        self.frame_times = deque(maxlen=30)
        self.fps_history = deque(maxlen=100)
        self.last_frame = None
        self.last_action_time = 0
        self.action_cooldown = 0.03  # Faster action rate for more pressure
        self.frame_counter = 0
        self.last_monitor_refresh = 0.0
        self.monitor_refresh_interval = CONFIG.get("monitor_refresh_interval", 0.35)
        self.player_hsv_bounds = CONFIG["player_colors"]
        self.opponent_hsv_bounds = [CONFIG["opponent_color"]]
        self.screen_reader = TekkenScreenReader(CONFIG, self.player_hsv_bounds, self.opponent_hsv_bounds)
        self.screen_reader.monitor_refresh_interval = self.monitor_refresh_interval

        # Defense tracking
        self.opponent_attacking = False
        self.last_attack_intensity = 0
        self.defense_action_taken = None

        # Airborne combo tracking
        self.opponent_airborne = False
        self.airborne_start_time = 0.0
        self.airborne_hit_count = 0

        # Juggle-combo flag: True while the current active combo was started while the
        # opponent was airborne (i.e. it is a juggle that only works mid-air).
        # The moment the opponent lands the combo must be aborted immediately.
        self._is_juggle_combo = False

        # Juggle window statistics: rolling history of how long each juggle lasted (seconds).
        # Used to cap combo length to what can actually be executed before the opponent lands.
        self._juggle_window_history: collections.deque = collections.deque(maxlen=20)
        self._avg_juggle_window_s: float = 1.5   # initial assumption: ~1.5 s window

        # Landing-recovery (okizeme) window: when the opponent hits the ground after a juggle
        # they have ~0.4 s of limited mobility.  Set to future time() when landing is detected.
        self._juggle_land_recovery_end: float = 0.0
        self._JUGGLE_RECOVERY_S: float = 0.4   # seconds of okizeme opportunity after landing

        # Stance state machine ─────────────────────────────────────────────────
        # Steve Fox has 11 stances (+neutral +heat) that gate which moves are valid.
        # The bot infers its current stance from the category of the last executed
        # combo and auto-resets to neutral after _STANCE_TIMEOUT_S seconds so stale
        # state never locks out normal attacks.
        self._current_stance:    str   = "neutral"  # current inferred stance
        self._stance_entry_time: float = 0.0        # time.time() when stance was entered
        self._STANCE_TIMEOUT_S:  float = 2.5        # stance expires after this many seconds
        self._heat_active:       bool  = False       # True while Heat mode is live

        # ── Crouch evasion learning ────────────────────────────────────────────
        # Crouching (holding S) EVADES high attacks and BLOCKS low attacks.
        # MID attacks are specifically designed to beat crouching — they will land.
        # The bot tracks crouch outcomes to dynamically decide how often to crouch
        # when the opponent is attacking. If the opponent favours mid attacks, the
        # crouch success rate drops and the bot switches to other defenses.
        self._crouch_successes:  int   = 0    # crouch → no damage taken (evaded HIGH or blocked LOW)
        self._crouch_failures:   int   = 0    # crouch → damage taken (opponent used MID)
        self._last_crouch_time:  float = 0.0  # time.time() of last crouch evasion
        self._CROUCH_COOLDOWN_S: float = 0.8  # min seconds between crouch evasion attempts
        self._CROUCH_HOLD_S:     float = 0.4  # how long to hold S for an evasion crouch

        # ── Side step learning ─────────────────────────────────────────────────
        # Side step = quick single tap of W (up axis) or S (down axis).
        # During the sidestep window the bot is VULNERABLE TO ALL ATTACKS.
        # Benefits: evades linear attacks, repositions in 3D, creates openings.
        # Risk: if the opponent attacks with a tracking or fast move the bot WILL
        # be hit. Track per-direction outcomes to prefer the safer axis adaptively.
        self._ss_w_hits:     int   = 0    # W-tap sidestep attempts where no damage was taken
        self._ss_w_misses:   int   = 0    # W-tap sidestep attempts where damage was taken
        self._ss_s_hits:     int   = 0    # S-tap sidestep attempts where no damage was taken
        self._ss_s_misses:   int   = 0    # S-tap sidestep attempts where damage was taken
        self._ss_dir:        str   = "w"  # direction used in the most recent sidestep
        self._last_ss_time:  float = 0.0  # time.time() of last sidestep attempt
        self._SS_COOLDOWN_S: float = 1.2  # min seconds between sidestep attempts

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

        # Rage art cooldown (single-use per rage activation; ~30s between uses)
        self._last_rage_art_time = 0.0
        self._rage_art_used_this_round = False

        # Opponent rage art evasion: when enemy fires rage art, back away and don't attack
        # until it fully resolves (~1.5s invincibility window).
        self._opp_rage_art_time = 0.0   # time.time() when we detected enemy rage art start
        self._OPP_RAGE_ART_EVADE_S = 1.8  # seconds to stay away after detecting it

        # Opponent rage art CUTSCENE block: when the cinematic dark-screen is detected,
        # hold block for the entire duration of the cutscene + first attack frames.
        # The cutscene runs ~1.0–1.5s; the actual hit lands ~0.5s later — block for 2.5s total.
        self._opp_rage_art_cutscene_active = False
        self._opp_rage_art_cutscene_start  = 0.0
        self._OPP_RAGE_ART_CUTSCENE_HOLD_S = 2.5  # seconds to hold block from cutscene start

        # Per-round diversity tracking — reset at the start of each new round
        self._round_used_combos = {}    # seq_key (tuple of str) -> times used this round
        self._prev_round_over = False   # edge detection: True while round-over screen visible

        # Knockdown tracking: True when opponent is down (low y-position, not attacking)
        self.opponent_knockdown = False
        self._knockdown_start_time = 0.0

        # Wall / corner pressure state
        self.prev_opponent_attacking = False

        # Stuck detection / recovery state
        self.player_position_history = deque(maxlen=max(10, CONFIG.get("stuck_check_frames", 15)))
        self.last_unstuck_time = 0.0
        self.last_move = None
        self.last_player_pos = None   # cached each frame for side-aware moves
        # True when bot is on the LEFT side of the screen (default / standard).
        # All move_list.json entries are defined in left-side notation.
        # Automatically updated each frame from player vs opponent X positions.
        self.player_on_left: bool = True

        # Combo continuation state
        self.current_combo = []
        self.combo_step = 0
        self.combo_active = False
        self.current_combo_start_time = 0.0

        # ── Real-time feedback stats (BehaviorAnalyzer / FeedbackGenerator in-bot) ──
        # These mirror the stats that external scripts compute post-session
        # but are updated every frame so the bot self-corrects during the run.
        self._fb_attacks            = 0     # times bot attacked this window
        self._fb_blocks             = 0     # times bot chose block/move_away
        self._fb_combos_attempted   = 0     # attack sequences executed
        self._fb_combos_hit         = 0     # attack sequences that dealt damage
        self._fb_damage_taken_total = 0.0   # total HP lost this window
        self._fb_frames_defended    = 0     # block actions where bot took 0 damage
        self._fb_last_apply_session = 0     # training_sessions index of last apply
        self._fb_apply_interval     = 50    # apply feedback every N loop iterations
        self._fb_last_reload_time   = 0.0   # wall clock of last profile hot-reload
        self._fb_reload_interval    = 300.0 # re-read recording_profile.json every 5 min
        # Discreet attack-variety monitor. When recent attack signatures become
        # too repetitive, it temporarily boosts directional-key usage.
        self._attack_signature_history = deque(maxlen=80)
        self._variety_direction_boost_active = False
        self._variety_direction_boost_until = 0

        # ── SESSION PERFORMANCE TRACKING (for summary generation) ──────────────────
        # Accumulate totals across the entire run; used by generate_session_summary()
        # and exported to analysis_summary.json via shutdown_review().
        self._session_damage_dealt   = 0.0   # total damage dealt to opponent
        self._session_rounds_won     = 0     # rounds won this session
        self._session_rounds_lost    = 0     # rounds/matches lost this session
        self._session_start_time     = time.time()
        # Periodic snapshots for trend analysis: [{t, combos, best_score, hits, dd}]
        # One snapshot per 60 seconds so generate_session_summary() can show
        # whether performance is improving, stable, or declining.
        self._score_snapshots: list  = []
        self._last_snapshot_time     = 0.0   # wall-clock time of last snapshot

        # ── SELF-GOVERNANCE ENGINE ──
        # Each behavior module has a running account of the damage/HP benefit and harm
        # it has produced. The bot autonomously disables any module whose net harm
        # persistently outweighs its benefit, and re-enables it on trial after recovery.
        #
        # Module names (also used as keys everywhere):
        #   "anticipation"    – early-attack-detection / wind-up interception
        #   "corner_pressure" – wall-carry pressure sequence when opponent is cornered
        #   "lighted_attack"  – precision counter after defending at wall
        #   "counter_attack"  – pending counter-attack window
        #   "rage_art"        – i+k reversal at critical HP
        #   "rage_defense"    – hold-back / backdash vs enemy in rage
        #   "simultaneous_ju" – j+u throw at close range
        #   "knockdown_run"   – dash-in while enemy is down
        #   "proactive_attack"– unprompted attacking when opponent is passive
        #   "long_range_gate" – hold-off on attacking from long distance
        _all_modules = [
            "anticipation", "corner_pressure", "lighted_attack",
            "counter_attack", "rage_art", "rage_defense",
            "simultaneous_ju", "knockdown_run", "proactive_attack", "long_range_gate",
        ]
        # Each entry: {benefit: float, harm: float, uses: int, enabled: bool,
        #              trial_uses: int, last_verdict_uses: int}
        self._module_stats: dict = {
            m: {"benefit": 0.0, "harm": 0.0, "uses": 0,
                "enabled": True, "trial_uses": 0, "last_verdict_uses": 0}
            for m in _all_modules
        }
        self._govern_interval = 100   # re-evaluate autonomy every N training_sessions
        self._trial_uses_needed = 10  # uses on trial before re-evaluation

        # Menu guard: B toggles input suspension so bot won't press buttons in menus
        # Disabled in training mode — bot should always fight freely
        self.menu_active = False
        if not CONFIG.get("training_mode", False):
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

                    # Restore module governance state
                    for _mn, _ms in _state.get("module_stats", {}).items():
                        if _mn in self._module_stats:
                            self._module_stats[_mn].update({
                                k: _ms[k] for k in ("benefit", "harm", "uses",
                                                     "enabled", "trial_uses", "last_verdict_uses")
                                if k in _ms
                            })

                    # Restore adaptive timing stats
                    for _ts, _sv in _state.get("timing_stats", {}).items():
                        if _ts in self.combo_manager.timing_style_stats and isinstance(_sv, list) and len(_sv) == 2:
                            self.combo_manager.timing_style_stats[_ts] = list(_sv)
                    _lgap = _state.get("learned_gap_s")
                    if _lgap and 0.008 <= float(_lgap) <= 0.040:
                        self.combo_manager.learned_gap_s = float(_lgap)
                    if CONFIG.get("aggressive_mode", False):
                        self.action_cooldown = 0.05
                    else:
                        self.action_cooldown = 0.08 if CONFIG.get("fast_mode", True) else 0.15
                    self.monitor_refresh_interval = CONFIG.get("monitor_refresh_interval", 0.35)
                    self.screen_reader.monitor_refresh_interval = self.monitor_refresh_interval
                print("Loaded bot state from bot_state.json")
            except Exception:
                pass

        # ── Seed combo pool with recorded player combos ──
        # Overwrite best_combos entirely — the saved state has bot-discovered mega-combos
        # which are 19+ keys long and completely unlike the player's style.
        _seeded = seed_player_style_combos(
            self.combo_manager,
            PLAYER_STYLE_COMBOS,
            _normalize_input_unit,
            _seq_to_str,
        )
        print(f"[PLAYER STYLE] Seeded {_seeded} recorded combos into combo pool")

        # ── ML Adaptation Engine ────────────────────────────────────────────────
        # CombatEventLog records every attack / defense / opp-attack event to JSONL.
        # MLAdaptationEngine reads the log and uses scikit-learn (or pure statistics)
        # to improve combo selection, defense choices, and module governance.
        _log_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            CONFIG.get("ml_log_path", "combat_log.jsonl")
        )
        self.combat_log    = CombatEventLog(_log_path)
        self.ml_engine     = MLAdaptationEngine(self.combat_log)
        self.ml_engine.shared_state = self.shared_state

        # ── Move List Manager ─────────────────────────────────────────────────
        self.move_list_manager = MoveListManager()
        self.move_list_manager.shared_state = self.shared_state
        _ml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "move_list.json")
        self.move_list_manager.load(_ml_path)
        self.move_list_manager.load_stats()
        print(
            f"[TAUGHT MOVES] Source={CONFIG.get('strict_move_source', 'move_list')} "
            f"| count={len(self.move_list_manager._moves)} "
            f"| strict_only={CONFIG.get('strict_curated_moves_only', False)}"
        )
        if self.move_list_manager._moves:
            print("[TAUGHT MOVES] Loaded move names:")
            for _mv_name in sorted(self.move_list_manager._moves.keys()):
                print(f"  - {_mv_name}")

        # ── Frame Advantage Brain ──────────────────────────────────────────────
        self.frame_brain = FrameAdvantageBrain()
        self.frame_brain.shared_state = self.shared_state

        # ── DQN Action Guidance Brain ──────────────────────────────────────────
        # Trained from CombatEventLog replay; suggests ATTACK / DEFEND / COUNTER
        # to bias high-level decisions in bot_loop.  No-ops gracefully if PyTorch
        # is not installed.
        self.dqn = TekkenDQN()
        self.dqn.shared_state = self.shared_state
        _dqn_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dqn_weights.pt")
        self.dqn.load(_dqn_path)
        self._dqn_weights_path = _dqn_path
        # Last recorded DQN transition (set each frame, consumed by training)
        self._dqn_last_state  = None
        self._dqn_last_action = None

        if CONFIG.get("ml_enabled", True):
            print(f"[ML] CombatEventLog → {_log_path}")
            if _SKLEARN_AVAILABLE:
                print("[ML] scikit-learn detected — RF + MLP models will be used")
            else:
                print("[ML] scikit-learn not available — statistics-only fallback active")

        # ── Also load any combos recorded by controller_combo_recorder.py ──
        try:
            _loaded = load_learned_combos(
                self.combo_manager,
                _normalize_input_unit,
                _seq_to_str,
                self.bot_dir,
            )
            if _loaded:
                print(f"[LEARNED COMBOS] Loaded {_loaded} controller-recorded combo(s) from learned_combos.json")
        except Exception as _e:
            print(f"[LEARNED COMBOS] Could not load learned_combos.json: {_e}")

        # ── Load C++ curated move list (cpp_combos.json) ──────────────────────────
        # Generated by compiling and running "C++ Tekken 8 move list.cpp".
        # Combos are seeded at score 90.0 (higher than player-style 50.0 and
        # learned 70.0) so the bot strongly prefers these hand-crafted sequences.
        try:
            _cpp_summary = load_cpp_combos(
                self.combo_manager,
                _normalize_input_unit,
                _seq_to_str,
                self.bot_dir,
            )
            if _cpp_summary["loaded"]:
                print(
                    f"[CPP COMBOS] Loaded {_cpp_summary['loaded']} {_cpp_summary['character']} combo(s) from C++ move list"
                )
        except Exception as _e:
            print(f"[CPP COMBOS] Could not load cpp_combos.json: {_e}")

        # Build transition table from all loaded combos so generate_sequence()
        # picks contextually correct follow-up moves instead of random key weights.
        self.combo_manager._rebuild_transition_table()
        print(f"[TRANSITION TABLE] Built {len(self.combo_manager.transition_table)} step-transition entries from {len(self.combo_manager.best_combos)} combos")

        # ── Load recording profile — auto-apply findings from analyze_recording.py ──
        # recording_profile.json is written every time analyze_recording.py is run.
        # It encodes key weights, optimal input timing, and top move patterns
        # derived directly from real gameplay, so we apply them without the need
        # for manual config edits.
        try:
            _profile_summary = apply_recording_profile_from_file(
                self.bot_dir,
                CONFIG,
                self.combo_manager,
                self.action_mode_scores,
                RAPID_CHAIN_PATTERNS,
                _normalize_input_unit,
                _seq_to_str,
                max_patterns=20,
                key_weight_mode="max",
            )
            print(
                f"[RECORDING PROFILE] Applied: gap={_profile_summary['gap_ms']}ms "
                f"| attack_prob={_profile_summary['attack_probability']} "
                f"| low_hp_skip={_profile_summary['low_hp_skip']} "
                f"| combo_threshold={_profile_summary['combo_threshold']} "
                f"| {_profile_summary['patterns']} rapid-chain patterns loaded"
            )
        except FileNotFoundError:
            pass
        except Exception as _pe:
            print(f"[RECORDING PROFILE] Could not load recording_profile.json: {_pe}")

        # Hard override: keep startup timing in the 1-2 frame window and force
        # pressure-oriented behavior even if recording_profile.json is passive.
        self._enforce_pressure_profile()

        # ── Load manual context-tagged combos from add_move.py ──
        self.manual_combos = {"close": [], "airborne": [], "combo": []}
        try:
            _manual_summary = load_manual_combos(_normalize_input_unit, self.bot_dir)
            self.manual_combos = _manual_summary["manual_combos"]
            if _manual_summary["entries"]:
                print(
                    f"[MANUAL COMBOS] Loaded {_manual_summary['entries']} moves ({_manual_summary['loaded_slots']} context slots) from manual_combos.json"
                )
        except Exception as _me2:
            print(f"[MANUAL COMBOS] Could not load manual_combos.json: {_me2}")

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

    def is_record_only(self):
        # Example hook: after each round, call after_round_update with recent player actions and outcome
        # This is a placeholder; integrate with your round-end logic as needed
        # Example: self.after_round_update(self.human_game_recorder.get_recent_actions(), 'loss' if bot_lost else 'win')
        return CONFIG.get("record_only_mode", False)

    def enable_full_aggression_mode(self):
        """Force max aggression profile for hotkey-started sessions."""
        self._enforce_pressure_profile()

    def _enforce_pressure_profile(self):
        """Apply hard pressure/timing settings requested by user.

        Goals:
        - input timing between 1 and 2 frames (16-33 ms)
        - execute as many inputs per round as possible
        - prioritize opponent-pressure tactics
        """
        CONFIG["aggressive_mode"] = True
        CONFIG["base_aggression"] = max(3.0, float(CONFIG.get("base_aggression", 2.0)))
        CONFIG["combo_min_length"] = max(8, int(CONFIG.get("combo_min_length", 8)))
        CONFIG["max_combo_length"] = max(12, int(CONFIG.get("max_combo_length", 12)))
        CONFIG["full_combo_mode"] = True
        CONFIG["full_combo_length"] = max(16, int(CONFIG.get("full_combo_length", 16)))
        CONFIG["max_combo_repeats_per_round"] = 999
        CONFIG["proactive_attack_independence"] = 1.0
        CONFIG["training_explore_chance"] = 0.0
        CONFIG["explore_boost_per_unique"] = 0.0

        # 1-2 frame timing envelope
        CONFIG["input_key_down_ms"] = max(16, min(33, int(CONFIG.get("input_key_down_ms", 16))))
        CONFIG["input_key_gap_ms"] = max(16, min(33, int(CONFIG.get("input_key_gap_ms", 16))))
        CONFIG["input_dir_settle_ms"] = max(16, min(33, int(CONFIG.get("input_dir_settle_ms", 16))))
        CONFIG["timing_min_ms"] = 16
        CONFIG["timing_max_ms"] = 33

        # Minimize defensive skipping so attack chains keep firing.
        CONFIG["low_hp_attack_skip_rate"] = 0.0
        CONFIG["jump_action_chance"] = 0.0

        # Strong attack bias and faster cadence.
        self.action_mode_scores["attack"] = max(15.0, self.action_mode_scores.get("attack", 1.0))
        self.action_mode_scores["block"] = max(0.1, min(0.5, self.action_mode_scores.get("block", 1.0)))
        self.action_cooldown = 0.05

        # Key weighting policy (keyboard-symbol based):
        # - attack keys are weighted higher than direction keys
        # - u and i are approximately 2x j and k
        # - w (up/jump direction) kept low to avoid non-preset jump behavior
        ks = self.combo_manager.key_scores
        for _dir in ("a", "d", "s", "w"):
            ks[_dir] = min(ks.get(_dir, 1.0), 0.6)
        ks["w"] = min(ks.get("w", 0.4), 0.4)
        ks["u"] = max(ks.get("u", 1.0), 2.0)
        ks["i"] = max(ks.get("i", 1.0), 2.0)
        ks["j"] = max(ks.get("j", 1.0), 1.0)
        ks["k"] = max(ks.get("k", 1.0), 1.0)

    def _get_curated_move_pool(self, dtype: str):
        """Return best move-list entries for the current context (taught moves only)."""
        if not getattr(self.move_list_manager, "_moves", None):
            return []
        _distance = dtype if dtype in ("close", "medium", "long") else "close"
        if self.opponent_airborne:
            _situation = "vs_airborne"
        elif self.opponent_knockdown:
            _situation = "vs_knockdown"
        else:
            _situation = "neutral"
        _top = self.move_list_manager.get_top_moves(
            situation=_situation,
            distance=_distance,
            top_n=max(1, len(self.move_list_manager._moves)),
        )
        _pool = [m for m in _top if m.category in ("attack", "combo", "special")]
        return _pool or _top

    def _get_curated_sequence(self, dtype: str):
        """Pick one taught move sequence from move_list.json and orient it by side."""
        _pool = self._get_curated_move_pool(dtype)
        if not _pool:
            return None
        if CONFIG.get("aggressive_mode", False):
            # Weight by damage so high-damage moves appear more often,
            # but still randomise across ALL 23 moves (never stuck on one).
            _weights = [max(1.0, m.damage_base) for m in _pool]
            _total   = sum(_weights)
            _weights = [w / _total for w in _weights]
            _picked  = random.choices(_pool, weights=_weights, k=1)[0]
        else:
            _picked = random.choice(_pool[:min(6, len(_pool))])
        _seq = self.move_list_manager.get_oriented_input(_picked, self.player_on_left)
        return list(_seq) if _seq else None

    # ---------------- WINDOW & SCREEN ---------------- #
    def update_monitor_from_window(self):
        self.screen_reader.monitor_refresh_interval = self.monitor_refresh_interval
        self.screen_reader.update_monitor_from_window()

    def capture_frame(self):
        self.screen_reader.monitor_refresh_interval = self.monitor_refresh_interval
        return self.screen_reader.capture_frame(self.logger.debug)

    def is_tekken_active(self):
        return self.screen_reader.is_tekken_active()

    # ---------------- MASKS & POSITIONS ---------------- #
    def get_masks(self, frame):
        return self.screen_reader.get_masks(frame, self.player_hsv_bounds, self.opponent_hsv_bounds)

    def find_center(self, mask):
        return self.screen_reader.find_center(mask)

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

    def execute_side_slam(self, player_pos=None, opponent_pos=None, spam_count: int = 1):
        """EWGF: f(1f) → N(1f) → d(1f) → df+u just-frame (Tekken 60fps = 16.67ms/frame)"""
        FRAME = 0.0167  # one frame

        _pl_pos  = player_pos or self.last_player_pos
        _opp_pos = opponent_pos

        if _pl_pos and _opp_pos and _opp_pos[0] < _pl_pos[0]:
            dir_key = "d"
        else:
            dir_key = "a"

        _dir = _normalize_input_unit(dir_key)
        _s   = "s"
        _u   = _normalize_input_unit("u")

        for _ in range(max(1, spam_count)):
            # 1. Forward — 1 frame
            pydirectinput.keyDown(_dir)
            time.sleep(FRAME)
            pydirectinput.keyUp(_dir)
            # 2. Neutral — 1 frame
            time.sleep(FRAME)
            # 3. Down — 1 frame
            pydirectinput.keyDown(_s)
            time.sleep(FRAME)
            # 4. Down-Forward + Punch simultaneously — just frame
            pydirectinput.keyDown(_dir)
            pydirectinput.keyDown(_u)
            time.sleep(FRAME * 3)
            pydirectinput.keyUp(_u)
            pydirectinput.keyUp(_dir)
            pydirectinput.keyUp(_s)
            time.sleep(FRAME * 4)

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
        return self.screen_reader.detect_motion_attack(
            frame,
            prev_frame,
            opponent_pos,
            CONFIG["attack_detection_threshold"],
        )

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

    def _update_stance_from_category(self, category: str):
        """Update _current_stance based on the category of the last-executed move.

        Steve Fox often stays in the same stance after executing a stance move
        (e.g., a Flicker move may keep you in Flicker).  Normal attacks return
        to neutral.  If more than _STANCE_TIMEOUT_S seconds have elapsed since
        the last stance-entry, we force a neutral reset first so stale state
        never blocks access to normal attacks.
        """
        now = time.time()
        # Auto-expire stale stance
        if now - self._stance_entry_time > self._STANCE_TIMEOUT_S:
            self._current_stance = "neutral"
        # Derive the stance this category leaves the bot in
        new_stance = CATEGORY_TO_STANCE.get(category, "neutral")
        if new_stance != self._current_stance:
            self._current_stance = new_stance
            self._stance_entry_time = now
            self.logger.debug(f"[STANCE] → {new_stance} (from category={category})")

    # ── Crouch / side-step helpers ─────────────────────────────────────────────

    def _crouch_success_rate(self) -> float:
        """Return crouch evasion success rate (0–1). Returns 0.5 when data < 5 samples."""
        total = self._crouch_successes + self._crouch_failures
        return self._crouch_successes / total if total >= 5 else 0.5

    def _sidestep_success_rate(self) -> float:
        """Return overall sidestep success rate (0–1). Returns 0.5 when data < 4 samples."""
        total = self._ss_w_hits + self._ss_w_misses + self._ss_s_hits + self._ss_s_misses
        hits  = self._ss_w_hits + self._ss_s_hits
        return hits / total if total >= 4 else 0.5

    def _best_ss_direction(self) -> str:
        """Return 'w' or 's' — the sidestep axis with the better recent success rate.

        Uses proportional random selection so both directions remain explored.
        Falls back to uniform random when fewer than 3 attempts exist per direction.
        """
        w_total = self._ss_w_hits + self._ss_w_misses
        s_total = self._ss_s_hits + self._ss_s_misses
        if w_total < 3 or s_total < 3:
            return random.choice(["w", "s"])
        w_rate = self._ss_w_hits / w_total
        s_rate = self._ss_s_hits / s_total
        denom  = w_rate + s_rate + 1e-9
        return "w" if random.random() < (w_rate / denom) else "s"

    def _sidestep_stats_summary(self) -> str:
        """Formatted sidestep + crouch learning summary for session reports."""
        w_tot  = self._ss_w_hits + self._ss_w_misses
        s_tot  = self._ss_s_hits + self._ss_s_misses
        cr_tot = self._crouch_successes + self._crouch_failures
        w_pct  = f"{self._ss_w_hits/max(1,w_tot)*100:.0f}%" if w_tot else "n/a"
        s_pct  = f"{self._ss_s_hits/max(1,s_tot)*100:.0f}%" if s_tot else "n/a"
        cr_pct = f"{self._crouch_successes/max(1,cr_tot)*100:.0f}%" if cr_tot else "n/a"
        return (
            f"[SIDESTEP] W={self._ss_w_hits}/{w_tot}({w_pct})"
            f"  S={self._ss_s_hits}/{s_tot}({s_pct})"
            f"  total={w_tot+s_tot}\n"
            f"[CROUCH]   evaded/blocked={self._crouch_successes}"
            f"  got-hit-by-mid={self._crouch_failures}"
            f"  success={cr_pct}"
            f"  (high/low→safe; MID beats crouch)"
        )

    def detect_rage_art_cutscene(self, frame):
        """Detect the Tekken 8 Rage Art cinematic cutscene by its screen-darkening signature.

        When a Rage Art activates the game fades the background to near-black while the
        two characters remain brightly lit — a cinematic spotlight effect.  The signature
        has two measurable properties:
          1. Dark ratio  — >55 % of all pixels are near-black (V < 35 in HSV).
                           Normal gameplay never reaches this fraction.
          2. Bright peak — at least 200 pixels remain very bright (V > 200).
                           This confirms the characters are still visible (not a plain fade).

        The check is short-circuited unless opponent HP ≤ 33 (rage zone) to eliminate
        false positives from legitimately dark stage backgrounds.

        Returns True if a Rage Art cutscene is likely in progress.
        """
        return self.screen_reader.detect_rage_art_cutscene(frame, self.health_bar.opponent_health)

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

        # ── ML-guided defense selection (when model is trained) ───────────────
        # If the ML engine has defense scores, pick the highest-success action
        # that fits the current context (skip crouch_evade if opponent is dangerous,
        # since dangerous opponents likely use mids that beat crouching).
        if CONFIG.get("ml_enabled", True) and self.ml_engine._def_scores:
            _atk_intensity = getattr(self, "last_attack_intensity", 0)
            _opp_danger    = self.ml_engine.opponent_danger_score(
                distance_type or "unknown", _atk_intensity
            )
            _candidates    = ["duck_block", "duck_toward", "move_away", "sidestep"]
            if _opp_danger < 0.55:
                _candidates.append("crouch_evade")
            _best_action = max(
                _candidates,
                key=lambda a: self.ml_engine.predict_defense_success(
                    a, distance_type or "unknown", _atk_intensity,
                    self.health_bar.player_health, self.health_bar.opponent_health
                )
            )
            _best_prob = self.ml_engine.predict_defense_success(
                _best_action, distance_type or "unknown", _atk_intensity,
                self.health_bar.player_health, self.health_bar.opponent_health
            )
            if _best_prob > 0.55:
                return _best_action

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
        - Attack level: HIGH (airborne), MID (punishable), LOW (neutral standing)

        Returns sequence of attack keys.
        """
        ferocity = self.get_ferocity_level()
        bottom_keys = CONFIG["bottom_attack_keys"]
        min_len, max_len = _get_combo_length_bounds(3, 6)
        aggressive_full_start = CONFIG.get("aggressive_mode", False)

        # ── Juggle-window length cap ──────────────────────────────────────────
        # When the opponent is currently airborne, we know roughly how long they
        # will stay up based on our rolling average of past juggle windows.
        # Subtract elapsed time from the window to get remaining time, then cap
        # max_len to how many steps can realistically be pressed in that time
        # (each step costs ~learned_gap_s + action_delay ≈ 0.08-0.15 s).
        if self.opponent_airborne and self.airborne_start_time > 0:
            _elapsed   = time.time() - self.airborne_start_time
            _remaining = max(0.1, self._avg_juggle_window_s - _elapsed)
            _step_time = self.combo_manager.learned_gap_s + CONFIG.get("action_delay", 0.05)
            _steps_fit = max(2, int(_remaining / max(_step_time, 0.01)))
            max_len    = min(max_len, _steps_fit)

        # ── Determine attack level from opponent state ─────────────────────
        # Map current opponent condition to a state key, then ask the ComboManager
        # which attack level has the best learned hit-rate for that state.
        # Falls back to the default mapping (high/mid/low) until enough data exists.
        # DEFAULT: HIGH=airborne, MID=punishable, LOW=neutral
        if self.opponent_airborne:
            _opp_state_key = "airborne"
        elif self.opponent_knockdown:
            _opp_state_key = "punishable"
        else:
            _opp_state_key = "neutral"
        _opp_level = self.combo_manager.get_best_level_for_state(_opp_state_key)

        # ── Frame Brain: filter unsafe moves at frame disadvantage ────────────
        _fb_action = self.frame_brain.decide_action()
        _fb_filter_unsafe = _fb_action in (
            FrameAdvantageBrain.ACTION_BLOCK, FrameAdvantageBrain.ACTION_RETREAT
        )

        # ── Stance-aware cpp combo selection ──────────────────────────────────
        # When the bot is in a non-neutral Steve Fox stance (Flicker, Peekaboo,
        # Ducking, etc.) prefer combos from that stance's valid categories so the
        # bot actually continues the stance string rather than randomly breaking
        # into a neutral move. Falls through to the level-aware block if no
        # stance-specific combos are available.
        if self.combo_manager._cpp_combo_keys and self._current_stance != "neutral":
            _best_cat = self.combo_manager.get_best_category_for_stance(
                self._current_stance, distance_type or "unknown"
            )
            _stance_pool = self.combo_manager.get_combos_for_category(_best_cat)
            if _stance_pool:
                _tc2 = self.combo_manager._cpp_combo_try_counts
                _weights2 = [1.0 / (1.0 + _tc2.get(x[2], 0)) for x in _stance_pool]
                _tw2 = sum(_weights2)
                _r2  = random.random() * _tw2
                _acc2, _pick2 = 0.0, _stance_pool[-1]
                for _entry2, _w2 in zip(_stance_pool, _weights2):
                    _acc2 += _w2
                    if _r2 <= _acc2:
                        _pick2 = _entry2
                        break
                _tc2[_pick2[2]] = _tc2.get(_pick2[2], 0) + 1
                _seq2 = list(_pick2[0])
                while len(_seq2) < min_len:
                    _seq2.append(self.combo_manager.next_step_from_transition(_seq2[-1] if _seq2 else None))
                return _seq2[:max_len]
        # ── End stance-aware selection ─────────────────────────────────────────

        # ── Steve Fox level-aware / juggle-aware cpp combo selection ──────────
        # When airborne, prefer combos ranked by past juggle hit-rate; otherwise
        # fall back to the best combo for the current attack level.
        _aggression = CONFIG.get("base_aggression", 1.0)
        if self.combo_manager._cpp_combo_keys:
            _cpp_pool = (
                self.combo_manager.get_best_juggle_combos()
                if self.opponent_airborne
                else self.combo_manager.get_cpp_combos_for_level(_opp_level)
            )
            if _cpp_pool:
                if _aggression >= 1.5:
                    # Full aggression: top-third highest-scored for this level
                    _cpp_pool.sort(key=lambda x: x[1], reverse=True)
                    _top_n = max(2, len(_cpp_pool) // 3)
                    _pick = random.choice(_cpp_pool[:_top_n])
                else:
                    # Exploration: weight by inverse try-count so all moves get practiced.
                    # ML boost: multiply weight by predicted hit probability when the ML
                    # model has been trained (gives higher-scoring combos more selection weight).
                    _tc = self.combo_manager._cpp_combo_try_counts
                    _ml_active = CONFIG.get("ml_enabled", True) and bool(
                        self.ml_engine._atk_scores or self.ml_engine._atk_model
                    )
                    _weights = []
                    for x in _cpp_pool:
                        _base_w = 1.0 / (1.0 + _tc.get(x[2], 0))
                        # Frame Brain safety gate: zero out unsafe/launch-punishable
                        # moves when the brain says to block or retreat so the bot
                        # never commits to a punishable move from disadvantage.
                        if _fb_filter_unsafe:
                            _fb_me = self.move_list_manager.find_by_input(x[2])
                            if _fb_me and _fb_me.is_launcher_punishable:
                                _base_w = 0.0
                            elif _fb_me and not _fb_me.is_safe:
                                _base_w *= 0.15  # heavily discourage unsafe options
                        if _ml_active:
                            _hp      = self.ml_engine.predict_attack_hit_prob(
                                combo_str = x[2],
                                distance  = distance_type or "unknown",
                                level     = self.combo_manager._cpp_combo_levels.get(x[2], "low"),
                                speed     = self.combo_manager._combo_speeds.get(x[2], "fast"),
                                category  = self.combo_manager._combo_categories.get(x[2], "attack"),
                                stance    = self._current_stance,
                                combo_len = len(x[0]),
                                player_hp = self.health_bar.player_health,
                                opp_hp    = self.health_bar.opponent_health,
                            )
                            _base_w *= max(0.1, 0.5 + _hp)  # 0.1 – 1.5 multiplier
                        _weights.append(_base_w)
                    _tw = sum(_weights)
                    _r = random.random() * _tw
                    _acc, _pick = 0.0, _cpp_pool[-1]
                    for _entry, _w in zip(_cpp_pool, _weights):
                        _acc += _w
                        if _r <= _acc:
                            _pick = _entry
                            break
                    _tc[_pick[2]] = _tc.get(_pick[2], 0) + 1
                _seq = list(_pick[0])
                while len(_seq) < min_len:
                    _seq.append(self.combo_manager.next_step_from_transition(_seq[-1] if _seq else None))
                return _seq[:max_len]
        # ── End Steve Fox level-aware selection ───────────────────────────

        # --- PLAYER STYLE BIAS ---
        # Player preferences: short combos (2-3 hits), rushdown when healthy.
        # 70% of the time at ≥76% HP: pick directly from player's recorded combos.
        player_hp = self.health_bar.player_health
        use_player_style = (player_hp >= 76 and random.random() < 0.70) or \
                           (player_hp >= 51 and random.random() < 0.40)
        if use_player_style and PLAYER_STYLE_COMBOS:
            seq = list(random.choice(PLAYER_STYLE_COMBOS))
            # Ferocity: cap length but add finisher if enemy is low
            if ferocity > 0.4 and not any(k in bottom_keys for k in seq):
                seq.append(random.choice(bottom_keys))
            return seq[:max_len]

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

        # Exploration: pick from direction+attack templates instead of bare attack keys.
        # This matches the real game requirement: direction held → attack sequence.
        _tmpl_pool = list(PLAYER_STYLE_COMBOS)
        if self.combo_manager.best_combos:
            _tmpl_pool = list(self.combo_manager.best_combos)[:20] + _tmpl_pool
        seq = list(random.choice(_tmpl_pool))
        if ferocity > 0.4 and not any(k in bottom_keys for k in _flatten_sequence_units(seq)):
            seq.append(random.choice(bottom_keys))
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
                # Weight defense types by learned movement_scores so the bot
                # learns which block style works best against this opponent.
                # crouch_evade (pure S-hold) is also offered: it evades HIGH and
                # blocks LOW but is beaten by MID attacks.  Its weight adapts to
                # the measured crouch success rate so the bot de-prioritises
                # crouching if the opponent prefers mid attacks.
                _def_types = ["duck_block", "duck_toward", "move_away", "crouch_evade"]
                _cr_w = max(0.1, self.movement_scores.get("crouch_evade", 1.0)) * (0.4 + self._crouch_success_rate())
                _def_weights = [max(0.1, self.movement_scores.get(a, 1.0)) for a in _def_types[:3]] + [_cr_w]
                # At high risk, move_away gets a bonus to prioritise escape
                if risk > 0.5:
                    _def_weights[2] *= 1.5
                action_type = random.choices(_def_types, weights=_def_weights, k=1)[0]
            # Force block mode when opponent is attacking
            chosen_mode = "block"
        else:
            # --- ATTACK VS BLOCK DECISION --- #
            # Choose between attack and block based on learned scores
            total = self.action_mode_scores["attack"] + self.action_mode_scores["block"]
            attack_prob = self.action_mode_scores["attack"] / total
            block_prob = self.action_mode_scores["block"] / total
            chosen_mode = random.choices(["attack", "block"], weights=[attack_prob, block_prob], k=1)[0]
            self.last_action_mode = chosen_mode

            # Select action_type for attack mode
            # Suppress sidestep when it has been tried enough times but keeps
            # resulting in the bot eating hits (success rate < 35 %).
            _ss_total = self._ss_w_hits + self._ss_w_misses + self._ss_s_hits + self._ss_s_misses
            _ss_allowed = (_ss_total < 6) or (self._sidestep_success_rate() >= 0.35)
            if self.health_bar.is_low():
                action_pool = ["hold", "tap", "dash", "move_away"]
                if _ss_allowed:
                    action_pool.append("sidestep")
                action_type = random.choice(action_pool)
            elif dist > CONFIG["kick_distance"]:
                if ferocity > 0.5:
                    action_pool = ["run", "dash", "run", "dash", "space_step"]
                else:
                    action_pool = ["run", "dash", "space_step", "space_step", "tap"]
                action_type = random.choice(action_pool)
            elif opponent_pos and self.tracker.is_applying_pressure(player_pos, opponent_pos):
                if risk > 0.4:
                    action_pool = ["move_away", "backdash", "hold"]
                else:
                    action_pool = ["backdash", "hold", "dash", "tap"]
                if _ss_allowed:
                    action_pool.append("sidestep")
                action_type = random.choice(action_pool)
            else:
                if ferocity > 0.5:
                    action_pool = ["dash", "special", "dash", "tap", "run", "special"]
                elif risk > 0.4:
                    action_pool = ["tap", "hold", "backdash", "dash", "special"]
                    if _ss_allowed:
                        action_pool.append("sidestep")
                else:
                    action_pool = ["tap", "dash", "space_step", "run", "hold", "special"]
                    if _ss_allowed:
                        action_pool.append("sidestep")
                action_type = random.choice(action_pool)

            # Jumping should be rare; only inject jump actions at a tiny probability.
            if action_type not in ("jump_in", "jump_out") and random.random() < CONFIG.get("jump_action_chance", 0.03):
                action_type = "jump_out" if risk > 0.5 else "jump_in"

            # Strict taught-moves mode: avoid random footsie actions and route attacks
            # to curated move execution whenever we are in range.
            if CONFIG.get("strict_curated_moves_only", False) and chosen_mode == "attack":
                if dist > CONFIG["kick_distance"]:
                    action_type = "run"
                else:
                    action_type = "special"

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
            elif action_type == "crouch_evade":
                # Pure crouch: hold S to evade HIGH or block LOW attacks.
                # MID attacks are specifically designed to beat this — they WILL land.
                # Enforce cooldown to avoid spamming crouch on every frame.
                _ce_now = time.time()
                if _ce_now - self._last_crouch_time >= self._CROUCH_COOLDOWN_S:
                    pydirectinput.keyDown("s")
                    time.sleep(self._CROUCH_HOLD_S)
                    pydirectinput.keyUp("s")
                    self._last_crouch_time = _ce_now
                else:
                    # Cooldown not expired — fall back to move_away
                    self.execute_defense(player_pos, opponent_pos, "move_away")
                    action_type = "move_away"
                self.defense_action_taken = action_type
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
            elif action_type == "dash":
                toward = self.get_stable_move_key(toward)
                self.double_tap(toward)
            elif action_type == "run":
                # Don't run/dash toward the opponent when already at close range
                if dist <= CONFIG.get("punch_distance", 100) and CONFIG.get("close_range_no_run", True):
                    # Too close to run — jab in place instead
                    key, mode = self.choose_movement()
                    self.tap_key(self.get_stable_move_key(key))
                else:
                    toward = self.get_stable_move_key(toward)
                    self.triple_tap_run(toward)
                    # After running in from far away, land a kick to punish distance
                    if dist > CONFIG.get("kick_distance", 200):
                        time.sleep(0.12)
                        kick_key = random.choice(["j", "k"])
                        self.safe_key_press(kick_key, 0.05)
            elif action_type == "jump_in":
                self.tap_key("w")
                toward = self.get_stable_move_key(toward)
                self.tap_key(toward)
            elif action_type == "jump_out":
                self.tap_key("w")
                away = self.get_stable_move_key(away)
                self.tap_key(away)
            elif action_type == "crouch":
                self.hold_key("s", 0.4)
            elif action_type == "sidestep":
                # Use learned best direction; enforce cooldown to avoid spamming.
                # While side-stepping the bot is OPEN TO ALL ATTACKS, so the bot
                # tracks hit/miss per direction and suppresses the sidestep when
                # the success rate drops below 35 % (opponent is tracking it).
                _ss_now = time.time()
                if _ss_now - self._last_ss_time >= self._SS_COOLDOWN_S:
                    ss_key = self._best_ss_direction()
                    self.tap_key(ss_key, 0.12)
                    self._ss_dir       = ss_key
                    self._last_ss_time = _ss_now
                else:
                    # Cooldown not expired — jab in place instead
                    self.tap_key(self.get_stable_move_key(away), 0.07)
                    action_type = "hold"   # reclassify for scoring
            elif action_type == "backdash":
                # Quick double-tap back + crouch cancel to create safe distance
                away_k = self.get_stable_move_key(away)
                self.safe_key_press(away_k, 0.05)
                time.sleep(0.06)
                self.safe_key_press(away_k, 0.05)
                time.sleep(0.04)
                self.tap_key("s")   # crouch cancel for recovery
            elif action_type == "space_step":
                # Footsie: walk in briefly then out to bait attacks and find range
                toward_k = self.get_stable_move_key(toward)
                away_k   = self.get_stable_move_key(away)
                self.safe_key_press(toward_k, 0.18)
                time.sleep(0.05)
                self.safe_key_press(away_k, 0.15)
            elif action_type == "special":
                self.special_move(toward)
            # After a sidestep or jump_out, optionally fire an immediate attack.
            # For sidestep: only attack if success rate is acceptable (≥ 40 %) so
            # the bot doesn't mindlessly attack during a risky/punished sidestep.
            if action_type in ["sidestep", "jump_out"] and random.random() < 0.5:
                _ss_attack_ok = (action_type != "sidestep") or (self._sidestep_success_rate() >= 0.40)
                if _ss_attack_ok:
                    attack_key = self.combo_manager.choose_key("close")
                    self.combo_manager.execute_key(
                        attack_key, lambda: self.is_tekken_active() and not self.menu_active
                    )

        return action_type

    def update_after_block(self, success):
        # Call this after block outcome is known (e.g., after a frame or event)
        self.last_block_success = success
        self.waiting_for_block_outcome = False

    def update_action_mode_score(self, mode, reward):
        # Update the score for attack or block based on reward
        if mode in self.action_mode_scores:
            self.action_mode_scores[mode] = max(0.1, self.action_mode_scores[mode] + reward)

    def update_movement_mode_score(self, key, mode, reward):
        # Update the score for (key, mode) based on reward
        if key in self.movement_mode_scores and mode in self.movement_mode_scores[key]:
            self.movement_mode_scores[key][mode] = max(0.1, self.movement_mode_scores[key][mode] + reward)
            self.movement_mode_history.append((key, mode, reward))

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

        # ── Crouch evasion outcome recording ──────────────────────────────────
        # crouch_evade holds S to evade HIGH or block LOW attacks.
        # MID attacks beat it: if damage was taken while crouching vs an attacker,
        # record a failure so the bot learns to crouch less against this opponent.
        if action_type == "crouch_evade" and opponent_attacking:
            if damage_taken == 0:
                self._crouch_successes += 1   # high or low — evaded / blocked safely
            else:
                self._crouch_failures  += 1   # mid attack landed through the crouch

        # ── Side step outcome recording ───────────────────────────────────────
        # Record whether the sidestep was safe (no damage) or costly (damage taken).
        # Track per direction (W vs S) so _best_ss_direction() can adapt.
        elif action_type == "sidestep":
            if self._ss_dir == "w":
                if damage_taken == 0: self._ss_w_hits   += 1
                else:                  self._ss_w_misses += 1
            else:
                if damage_taken == 0: self._ss_s_hits   += 1
                else:                  self._ss_s_misses += 1

        # Apply match-loss penalty first (300x NEGATIVE multiplier for losing move)
        if match_lost:
            reward = -CONFIG["loss_penalty_multiplier"]
            self.movement_scores[action_type] = max(0.1, self.movement_scores.get(action_type, 1.0) + reward)
            self.movement_history.append((action_type, reward))
            self.logger.debug(f"💀 MATCH LOST! Movement action '{action_type}' penalized {reward:.1f} reward (300x penalty)")
            return  # Skip other multipliers for match loss
        
        # Apply round-win multiplier (100x base reward for winning move)
        # Guard: if no damage was dealt this frame (opponent died from a prior hit),
        # grant a minimum 1.0 base so the winning action still receives credit.
        if round_won:
            effective_base = base_reward if base_reward > 0 else 1.0
            reward = effective_base * CONFIG["round_win_multiplier"]
            self.movement_scores[action_type] = max(0.1, self.movement_scores.get(action_type, 1.0) + reward)
            self.movement_history.append((action_type, reward))
            self.logger.debug(f"🏆 ROUND WON! Movement action '{action_type}' awarded {reward:.1f} reward (100x multiplier)")
            return  # Skip other multipliers for round win

        # Penalize for damage taken: 3x what the same damage would have been worth as a hit
        if damage_taken > 0:
            reward -= CONFIG["damage_taken_penalty_multiplier"] * float(damage_taken)

        # Apply defense multipliers for defense actions against attacking opponent
        if opponent_attacking and action_type in ["duck_toward", "duck_block", "move_away", "crouch_evade"]:
            if action_type == "duck_toward" and defense_knockdown:
                reward = CONFIG["defense_reward_multiplier"] * (CONFIG["knockdown_reward_multiplier"] / 3.0)
            else:
                # Reward only if the defense actually absorbed damage (damage_taken == 0)
                # Failed blocks (damage_taken > 0) should still be penalised, not floored at +7.
                if damage_taken == 0:
                    reward = max(CONFIG["defense_reward_multiplier"], base_reward * CONFIG["defense_reward_multiplier"])
                else:
                    # Partial credit: halved multiplier, minus damage taken penalty
                    reward = max(0.5, base_reward * (CONFIG["defense_reward_multiplier"] * 0.25))
        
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

        Player-style: wait ~1-2 frames (idle) before punishing, then use a
        short recorded combo rather than a single key.  This matches the
        observed pattern: idle→idle→attacking after 18% of block events.
        """
        if not self.is_tekken_active() or self.menu_active:
            return

        # ── Frame-data-aware punish from named move list (highest priority) ─────
        # Use the frame colour system to determine the exact punish tier:
        #
        #   defense_type = "counter"  → opponent used a launch-punishable move  (-15 or worse)
        #                               BOT COLOUR: GREEN  →  execute launcher punish
        #   defense_type = "block"    → opponent used an unsafe move  (-10 to -14)
        #                               BOT COLOUR: GREEN  →  execute strong punish
        #   defense_type = "move_away"→ opponent safe or near-safe (-1 to -9)
        #                               BOT COLOUR: YELLOW →  light punish (jab/poke only)
        #   other                     → neutral frame state
        #                               BOT COLOUR: WHITE/RED → no guaranteed punish
        #
        # The frame window passed to get_punish_move is derived from the color
        # tier so the move selection always fits inside the real punish window.
        if self.move_list_manager._moves:
            # Map defense_type to approximate punish window in frames
            _frame_map = {
                "counter":   -15,   # launcher punish — need startup <= 15
                "block":     -10,   # strong punish   — need startup <= 10
                "move_away": -7,    # light punish    — need startup <= 7
            }
            _opp_frame = _frame_map.get(defense_type, -10)
            _tier       = _punish_tier(_opp_frame)
            _bot_color  = _frame_color(-_opp_frame, "block")  # bot's advantage = positive

            _pmv = self.move_list_manager.get_punish_move(
                opponent_frame = _opp_frame,
                distance       = distance_type or "close",
                on_left        = self.player_on_left,
            )
            if _pmv and _pmv.input_seq:
                _reaction   = _pmv.post_move_reaction("on_block")
                _punish_seq = self.move_list_manager.get_oriented_input(
                    _pmv, self.player_on_left
                )
                _start_ml = time.time()
                for _step in _punish_seq:
                    if isinstance(_step, list):
                        for _k in _step:
                            pydirectinput.keyDown(str(_k))
                        time.sleep(0.033)
                        for _k in _step:
                            pydirectinput.keyUp(str(_k))
                    else:
                        self.combo_manager.execute_key(str(_step), self.is_tekken_active)
                _exec_ml = time.time() - _start_ml
                _dmg_ml  = 0
                if self.last_frame is not None:
                    _fr2 = self.capture_frame()
                    if _fr2 is not None:
                        _, _om2 = self.get_masks(_fr2)
                        _op2    = self.find_center(_om2)
                        if self.combo_manager.detect_hit(_fr2, self.last_frame, _op2):
                            _dmg_ml = 1
                        self.last_frame = _fr2
                _key_ml = str(_punish_seq[0]) if _punish_seq else "u"
                self.combo_manager.update_counter_score(
                    defense_type, distance_type, _key_ml, _dmg_ml, _exec_ml
                )
                self.logger.debug(
                    f"⚡ MOVELIST PUNISH: '{_pmv.name}' "
                    f"OB:{_pmv.on_block} "
                    f"[{_COLOR_SYMBOLS.get(_pmv.block_color,'?')}] "
                    f"tier={_tier} bot_color={_bot_color} hit={bool(_dmg_ml)}"
                )
                return

        # Player-style wait: short pause before punishing (mimics recorded behaviour)
        wait_frames = random.choice([0, 1, 2])   # 0 = immediate, 1-2 = patient
        if wait_frames > 0:
            time.sleep(wait_frames * (1.0 / 60.0))  # ~1-2 game frames at 60 fps

        # Use a short player-style combo as the punish (not just one key)
        if PLAYER_STYLE_COMBOS and random.random() < 0.65:
            punish_combo = list(random.choice([c for c in PLAYER_STYLE_COMBOS if len(c) <= 3]))
            start = time.time()
            for key in punish_combo:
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
            key_used = punish_combo[0] if punish_combo else "u"
            self.combo_manager.update_counter_score(defense_type, distance_type, key_used, damage_done, exec_time)
            self.logger.debug(
                f"⚡ PLAYER-STYLE COUNTER: wait={wait_frames}f combo={punish_combo} "
                f"| dist={distance_type} | hit={bool(damage_done)}"
            )
            return

        # Fallback: single fastest key (original behaviour)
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

    def use_rage_art(self):
        """Execute Steve's rage art from move_list.json and mark cooldown.

        Rage art is a powerful reversal / punish tool usable once per rage activation.
        In Tekken 8 rage activates at low HP and persists until used or health resets.
        The move is defined in move_list.json so the input stays consistent with
        the taught move data instead of drifting into a hardcoded mismatch.
        Keyboard-symbol input: S+D+u+i.
        """
        _rage_art_entry = self.move_list_manager.find_by_name("Steve Rage Art (S+D+u+i)")
        if _rage_art_entry is not None:
            _rage_art_seq = self.move_list_manager.get_oriented_input(
                _rage_art_entry, self.player_on_left
            )
        else:
            _rage_art_seq = [{"hold_group": ["s", "d", "u", "i"], "dur": 0.32}]
        self.combo_manager.execute_sequence(_rage_art_seq)
        self._last_rage_art_time = time.time()
        self._rage_art_used_this_round = True
        self.logger.debug(
            f"[RAGE ART] Executed | player_hp={self.health_bar.player_health} "
            f"| opp_hp={self.health_bar.opponent_health}"
        )

    def _execute_via_cpp_action(self, seq):
        """Execute a curated move through the C++ executor if available.

        Returns True when C++ execution succeeded and Python input should be skipped.
        Returns False to fall back to Python execute_sequence().
        """
        if not CONFIG.get("cpp_executor_enabled", False):
            return False

        try:
            _seq_str = _seq_to_str([
                _normalize_input_unit(s) if isinstance(s, str)
                else tuple(_normalize_input_unit(k) for k in s)
                for s in seq
            ])
            _lookup = _seq_str if self.player_on_left else _mirror_seq_str(_seq_str)
            _entry = self.move_list_manager.find_by_input(_lookup)
            if _entry is None:
                return False

            _exe = os.path.join(self.bot_dir, str(CONFIG.get("cpp_executor_path", "tekken_action_executor.exe")))
            if not os.path.exists(_exe):
                return False

            _side = "left" if self.player_on_left else "right"
            _notation = str(getattr(_entry, "keyboard_notation", "") or "")
            _timeout = max(500, int(CONFIG.get("cpp_executor_timeout_ms", 2500)))
            if _notation:
                _cmd = [_exe, "--notation", _notation, "--side", _side]
            else:
                _cmd = [_exe, "--action", str(_entry.name), "--side", _side]
            _res = subprocess.run(_cmd, capture_output=True, text=True, timeout=_timeout / 1000.0)
            if _res.returncode == 0:
                return True
            self.logger.debug(f"[CPP EXEC] Failed rc={_res.returncode}: {_res.stderr.strip()[:200]}")
            return False
        except Exception as _cpp_e:
            self.logger.debug(f"[CPP EXEC] Exception: {_cpp_e}")
            return False

    def do_attack(self, dtype, frame, prev_frame, opponent):
        # ── JUGGLE LANDING CHECK ───────────────────────────────────────────
        # A juggle combo only works while the opponent is suspended in the air after
        # a launcher hit.  The moment both feet touch the ground the combo window closes
        # and executing further inputs serves no purpose (and may leave the bot open).
        # If we entered this call mid-juggle but the opponent has already landed, abort
        # immediately without pressing any keys so the bot is free to act normally.
        if self._is_juggle_combo and not self.opponent_airborne:
            self.combo_active   = False
            self.combo_step     = 0
            self.current_combo  = []
            self._is_juggle_combo = False
            self.logger.debug("[JUGGLE] Opponent landed — juggle combo aborted before execution")
            return 0, 0

        player_hp = self.health_bar.player_health
        seq = self.generate_adaptive_sequence(dtype, False)

        # ── MANUAL COMBO PRIORITY (context-tagged moves from add_move.py) ──
        # Pick context: airborne > close > fallback to normal
        _manual_seq = None
        _manual_ctx = None
        if self.opponent_airborne and self.manual_combos.get("airborne"):
            _manual_ctx = "airborne"
        elif dtype == "close" and self.manual_combos.get("close"):
            _manual_ctx = "close"
        elif self.manual_combos.get("combo") and random.random() < 0.40:
            _manual_ctx = "combo"
        if _manual_ctx and random.random() < 0.80:
            _manual_seq = list(random.choice(self.manual_combos[_manual_ctx]))

        # Strict mode: always prefer only taught/curated move-list entries.
        _curated_seq = None
        if CONFIG.get("strict_curated_moves_only", False):
            _curated_seq = self._get_curated_sequence(dtype)
            if _curated_seq is not None:
                seq = _curated_seq
            elif _manual_seq is not None:
                seq = _manual_seq
            else:
                seq = self.generate_adaptive_sequence(dtype, False)

        if CONFIG.get("training_mode", False) and _curated_seq is None:
            # ── TRAINING MODE: no HP gating, free exploration ──
            # But still gate on distance: don't attack from long range unless
            # our attack hit-rate at that range clears the minimum threshold.
            if dtype == "long" and not self.opponent_knockdown and self._module_enabled("long_range_gate"):
                _long_hr = 0.0
                _long_attempts = sum(
                    self.combo_manager.key_attempt_counts.get("long", {}).get(k, 0)
                    for k in self.combo_manager.all_keys
                )
                _long_hits = sum(
                    self.combo_manager.key_hit_counts.get("long", {}).get(k, 0)
                    for k in self.combo_manager.all_keys
                )
                if _long_attempts >= 10:   # enough data to be meaningful
                    _long_hr = _long_hits / _long_attempts
                    if _long_hr < CONFIG.get("long_range_min_hit_rate", 0.40):
                        return 0, 0   # not confident enough — skip attack
            # 40% chance: generate a brand-new random combo the bot has never tried
            # 60% chance: use the best known combos (imitate player + learned)
            _atk_keys = ["u", "i", "j", "k"]
            _dir_keys = ["a", "d", "s", "w"] if self._variety_direction_boost_active else ["a", "d", "s"]
            # Dynamic explore chance: boost per unique combo already tried this round
            # so the bot naturally seeks new moves as a round progresses.
            _unique_tried = len(self._round_used_combos)
            _dynamic_explore = min(0.65, CONFIG.get("training_explore_chance", 0.40)
                                   + _unique_tried * CONFIG.get("explore_boost_per_unique", 0.05))
            if _manual_seq is not None:
                seq = _manual_seq
            elif random.random() < _dynamic_explore:
                # Exploration: bias toward unpracticed cpp combos so new moves are used.
                _cpp_seq = None
                if self.combo_manager._cpp_combo_keys and random.random() < 0.40:
                    if self.opponent_airborne:
                        _explore_level = "high"
                    elif self.opponent_knockdown:
                        _explore_level = "mid"
                    else:
                        _explore_level = "low"
                    _cpp_pool = self.combo_manager.get_cpp_combos_for_level(_explore_level)
                    if _cpp_pool:
                        _tc = self.combo_manager._cpp_combo_try_counts
                        _weights = [1.0 / (1.0 + _tc.get(x[2], 0)) for x in _cpp_pool]
                        _tw = sum(_weights)
                        _r = random.random() * _tw
                        _acc, _pick = 0.0, _cpp_pool[-1]
                        for _entry, _w in zip(_cpp_pool, _weights):
                            _acc += _w
                            if _r <= _acc:
                                _pick = _entry
                                break
                        _tc[_pick[2]] = _tc.get(_pick[2], 0) + 1
                        _cpp_seq = list(_pick[0])

                if _cpp_seq is not None:
                    seq = _cpp_seq
                else:
                    # Pure exploration fallback: build a real multi-hit combo.
                    _max = CONFIG.get("max_combo_length", 7)
                    _len = random.randint(3, max(3, _max))
                    seq = []
                    for _ in range(_len):
                        r = random.random()
                        if r < 0.40:   # single attack key — use learned key_scores (40%)
                            seq.append(self.combo_manager.sample_input_unit(allow_simultaneous=False))
                        elif r < 0.75:  # direction then attack (35%)
                            _dir = random.choice(_dir_keys)
                            _atk = self.combo_manager.sample_input_unit(allow_simultaneous=False)
                            if self._variety_direction_boost_active and random.random() < 0.40:
                                seq.append({"hold": _dir, "dur": 0.16})
                            else:
                                seq.append(_dir)
                            seq.append(_atk)
                        else:           # simultaneous direction + attack (25%)
                            _dir = random.choice(_dir_keys)
                            _atk = self.combo_manager.sample_input_unit(allow_simultaneous=False)
                            if self._variety_direction_boost_active and random.random() < 0.40:
                                seq.append({"hold_group": [_dir, _atk], "dur": 0.16})
                            else:
                                seq.append((_dir, _atk))
                    # Guarantee at least 3 attack keys in the combo
                    while sum(1 for x in seq if (isinstance(x, str) and x in _atk_keys) or
                              (isinstance(x, (tuple, list)) and any(k in _atk_keys for k in x))) < 3:
                        seq.append(random.choice(_atk_keys))
            else:
                # Imitation pool: controller-recorded first, then hardcoded style combos
                _pool = list(self.combo_manager.best_combos) if self.combo_manager.best_combos else []
                _pool.extend(list(c) for c in PLAYER_STYLE_COMBOS)
                # Prefer combos not yet over-used this round so the bot varies its moves
                _max_reps = CONFIG.get("max_combo_repeats_per_round", 2)
                _fresh = [c for c in _pool
                          if self._round_used_combos.get(tuple(str(s) for s in c), 0) < _max_reps]
                if _fresh:
                    _pool = _fresh
                seq = list(random.choice(_pool)) if _pool else self.generate_adaptive_sequence(dtype, False)
        elif _curated_seq is None:
            # ── NORMAL MODE: HP-gated aggression ──
            _skip_rate = CONFIG.get("low_hp_attack_skip_rate", 0.30)
            if player_hp < 40 and random.random() < _skip_rate:
                return 0, 0
            if _manual_seq is not None:
                seq = _manual_seq
            else:
                use_player_style = (player_hp >= 76 and random.random() < 0.70) or \
                                   (player_hp >= 51 and random.random() < 0.40)
                if use_player_style:
                    _pool = list(self.combo_manager.best_combos) if self.combo_manager.best_combos else []
                    _pool.extend(list(c) for c in PLAYER_STYLE_COMBOS)
                    seq = list(random.choice(_pool)) if _pool else self.generate_adaptive_sequence(dtype, False)
                else:
                    seq = self.generate_adaptive_sequence(dtype, False)

        # Cap to combo length: training = 7 (explore freely), normal = 4 (player avg is 2.1 hits)
        _max = CONFIG.get("max_combo_length", 7) if CONFIG.get("training_mode", False) else 4
        seq = seq[:_max]

        # Ferocity finisher: add one kick/foot key when enemy is almost dead
        if self.health_bar.can_finish() and seq and seq[-1] not in ("k", "j"):
            seq.append(random.choice(["k", "j"]))

        # ── EXECUTE THE FULL COMBO IN ONE CALL ──
        # execute_sequence presses every key in order using the learned timing gap.
        # Tag whether this combo runs while opponent is still airborne (juggle combo).
        # The flag is used by the next call to abort if the opponent lands mid-sequence.
        self._is_juggle_combo = self.opponent_airborne
        start_t = time.time()
        if self._execute_via_cpp_action(seq):
            exec_time = time.time() - start_t
        else:
            exec_time = self.combo_manager.execute_sequence(seq)

        # Track this combo for per-round diversity enforcement
        _ruc_key = tuple(str(s) for s in seq)
        self._round_used_combos[_ruc_key] = self._round_used_combos.get(_ruc_key, 0) + 1

        # Save compact attack signature for discreet variety monitoring.
        _atk_sig = []
        for _step in seq:
            if isinstance(_step, dict):
                if "hold_group" in _step:
                    _atk_sig.extend([k for k in _step["hold_group"] if k in ("u", "i", "j", "k")])
                elif "hold" in _step and _step["hold"] in ("u", "i", "j", "k"):
                    _atk_sig.append(_step["hold"])
            elif isinstance(_step, (tuple, list)):
                _atk_sig.extend([k for k in _step if k in ("u", "i", "j", "k")])
            elif isinstance(_step, str) and _step in ("u", "i", "j", "k"):
                _atk_sig.append(_step)
        if _atk_sig:
            self._attack_signature_history.append(tuple(_atk_sig))

        # Read HP delta after the full combo lands
        dd, dt = self.health_bar.get_deltas(frame)
        hit = dd > 0

        # ── AIRBORNE MISS GUARD ──
        # If the opponent was airborne but the combo dealt no damage, the sequence
        # is irrelevant — don't update learning memory with a false signal.
        if self.opponent_airborne and not hit:
            self.combo_active = False
            self.combo_step  = 0
            self.current_combo = []
            self._record_feedback_event(is_attack=True, damage_done=0, damage_taken=dt)
            return 0, dt

        # ── PLAYER-STYLE RETREAT (only outside training mode) ──
        if not CONFIG.get("training_mode", False) and random.random() < 0.80:
            try:
                _pl = self.last_player_pos
                if _pl and opponent:
                    _, _away = self.get_direction_keys(_pl, opponent)
                else:
                    _away = "a"
                pydirectinput.keyDown(_away)
                time.sleep(0.07)
                pydirectinput.keyUp(_away)
            except Exception:
                pass
        elif CONFIG.get("training_mode", False) and random.random() < 0.25:
            # Light spacing step in training mode — stops the bot standing
            # glued to the opponent after every combo.
            try:
                _pl = self.last_player_pos
                if _pl and opponent:
                    _, _away = self.get_direction_keys(_pl, opponent)
                else:
                    _away = "a"
                pydirectinput.keyDown(_away)
                time.sleep(0.05)
                pydirectinput.keyUp(_away)
            except Exception:
                pass

        # Adaptive timing: record whether this timing style produced a hit
        self.combo_manager.update_timing_stats(
            getattr(self.combo_manager, "_last_exec_style", "normal"), hit
        )

        # Update combo memory so the bot learns which combos work best
        airborne_multiplier = self.calculate_airborne_multiplier() if self.opponent_airborne and dd > 0 else 1.0
        # Determine what level was used and the opponent state at time of attack
        _atk_opp_state  = "airborne" if self.opponent_airborne else ("punishable" if self.opponent_knockdown else "neutral")
        _atk_seq_str    = _seq_to_str([_normalize_input_unit(s) if isinstance(s, str) else
                                       tuple(_normalize_input_unit(k) for k in s) for s in seq])
        # Human-readable Tekken notation for this sequence (logged + screen-recorder output)
        _atk_notation   = notation_from_seq(seq)
        _atk_level      = self.combo_manager._cpp_combo_levels.get(_atk_seq_str,
                           "high" if self.opponent_airborne else ("mid" if self.opponent_knockdown else "low"))
        # Determine speed context and what speed was used at time of attack
        _atk_context    = "attacking" if self.opponent_attacking else ("open" if self.opponent_knockdown else "neutral")
        _atk_speed      = self.combo_manager._combo_speeds.get(_atk_seq_str,
                           "charge" if self.opponent_attacking else ("medium" if self.opponent_knockdown else "fast"))
        # Derive move category from registry; default to "attack"
        _atk_category   = self.combo_manager._combo_categories.get(_atk_seq_str, "attack")
        # Update stance state machine based on what category was just executed
        self._update_stance_from_category(_atk_category)
        self.combo_manager.update_sequence(
            seq, dd, dt, exec_time,
            self.is_round_won(), self.is_match_lost(),
            airborne_multiplier,
            hits_landed=1 if hit else 0,
            distance_type=dtype,
            opp_state=_atk_opp_state,
            attack_level=_atk_level,
            opp_context=_atk_context,
            attack_speed=_atk_speed,
            is_juggle=self._is_juggle_combo,
            juggle_hits=self.airborne_hit_count if self._is_juggle_combo else 0,
            move_category=_atk_category,
        )
        # Juggle flag resets after results are recorded
        self._is_juggle_combo = False

        # ── ML event logging (attack) ─────────────────────────────────────────
        if CONFIG.get("ml_enabled", True):
            self.combat_log.log_attack(
                combo_str    = _atk_seq_str,
                distance     = dtype or "unknown",
                level        = _atk_level,
                speed        = _atk_speed,
                category     = _atk_category,
                stance       = self._current_stance,
                combo_len    = len(seq),
                player_hp    = self.health_bar.player_health,
                opp_hp       = self.health_bar.opponent_health,
                damage_done  = dd,
                damage_taken = dt,
                notation     = _atk_notation,
                round_won    = self.is_round_won(),
                match_lost   = self.is_match_lost(),
            )

        # ── Move list result attribution ───────────────────────────────────────
        # Determine the current combat situation using bot state flags so the
        # move list manager can track which situations each move succeeds in.
        _atk_situation = (
            "vs_airborne"  if self.opponent_airborne  else
            "vs_knockdown" if self.opponent_knockdown else
            "vs_attacking" if self.opponent_attacking else
            "punish"       if (time.time() - self.last_opponent_exposed_time) < 0.5 else
            "neutral"
        )
        self.move_list_manager.record(
            seq_str   = _atk_seq_str,
            hit       = dd > 0,
            damage    = float(dd),
            situation = _atk_situation,
            distance  = dtype or "unknown",
            on_left   = self.player_on_left,
        )

        # ── Frame Advantage Brain: update after every executed move ───────────
        _fa_lookup = _atk_seq_str if self.player_on_left else _mirror_seq_str(_atk_seq_str)
        _fa_entry  = self.move_list_manager.find_by_input(_fa_lookup)
        if _fa_entry:
            _was_blocked = (dd == 0 and dt == 0 and not self.opponent_attacking)
            self.frame_brain.update(_fa_entry, was_blocked=_was_blocked)
            if dd > 0 and getattr(self, "_last_ch", False):
                self.frame_brain.update_ch(_fa_entry)

        # ── Body Blow Cross (u+i / 1+2) post-execution react ─────────────────
        # When the last move was Body Blow Cross, evaluate its frame outcome and
        # immediately execute the correct follow-up as described by the Tekken
        # frame-color system:
        #   ON BLOCK (-12f RED)  → backdash away (opponent's punish is incoming)
        #   ON HIT   (+6f GREEN) → jab (u) — you act 6 frames before they can block
        #   ON CH   (+10f GREEN) → 1,1,2 string — large window for combo extension
        _seq_is_bbc = (len(seq) == 1 and
                       isinstance(seq[0], (tuple, list)) and
                       set(seq[0]) == {"u", "i"})
        if _seq_is_bbc:
            self._body_blow_cross_postreact(dd, dt)

        # ── Step-In Rush (F+k+j, i, u / F+3+4, 2, 1) post-execution react ─────────
        # Detect when the executed sequence starts with hold_group [d,k,j] and
        # is followed by i and u (full string) or just starts that way.
        # Frame color system drives the immediate follow-up:
        #   ON BLOCK (-15f RED)  → backdash NOW (launch-punishable — their combo is coming)
        #   ON HIT   (+8f GREEN) → jab (u) — 8f advantage means we act first
        #   ON CH   (+14f GREEN) → 1,1,2 string — large CH window for full combo
        _seq_is_sir = (
            len(seq) >= 3 and
            isinstance(seq[0], dict) and
            sorted(seq[0].get("hold_group", [])) == ["d", "j", "k"] and
            seq[1] == "i" and
            seq[2] == "u"
        )
        if _seq_is_sir:
            self._step_in_rush_postreact(dd, dt)

        # ── Up Right Punch (W+i / u+2) launch punish react ─────────────────────────
        # Detect hold_group [w, i] only — no forward (d) key; distinguishes from uf+2.
        #   ON BLOCK (-13f RED)  → backdash immediately
        #   ON HIT   (LAUNCH)    → juggle combo with fast attacks (u,u,i)
        _seq_is_wi = (
            len(seq) >= 1 and
            isinstance(seq[0], dict) and
            sorted(seq[0].get("hold_group", [])) == ["i", "w"]
        )
        if _seq_is_wi:
            self._wi_up_right_punch_postreact(dd, dt)

        # ── Down-Forward Right Punch (S+D+i / df+2) launcher react ─────────────
        # Detect hold_group [s, d, i] — down + forward + RP simultaneously.
        #   ON BLOCK (-12f RED)  → backdash immediately
        #   ON HIT   (LAUNCH)    → juggle combo with fast attacks
        _seq_is_sdri = (
            len(seq) >= 1 and
            isinstance(seq[0], dict) and
            sorted(seq[0].get("hold_group", [])) == ["d", "i", "s"]
        )
        if _seq_is_sdri:
            self._sdri_df_right_punch_postreact(dd, dt)

        # ── Down-Forward Kick Cross launcher (D+S+j,i / df+3,2) react ─────────
        # Detect hold_group [d, s] as first step, then j, then i.
        #   ON BLOCK (-15f RED)  → backdash (launch-punishable)
        #   ON HIT   (LAUNCH)    → juggle combo
        _seq_is_dsj = (
            len(seq) >= 3 and
            isinstance(seq[0], dict) and
            sorted(seq[0].get("hold_group", [])) == ["d", "s"] and
            seq[1] == "j" and
            seq[2] == "i"
        )
        if _seq_is_dsj:
            self._dsj_df_kick_cross_postreact(dd, dt)

        # ── Up-Forward Right Punch (W+D+i / uf+2) post-execution react ────────────
        # Detect the hold_group [w, d, i] as the first (and usually only) step.
        # Frame color drives the immediate follow-up:
        #   ON BLOCK (-13f RED)  → backdash (opponent’s i10 jab is coming)
        #   ON HIT   (+8f GREEN) → jab (u) to continue the combo string
        #   ON CH   (+12f GREEN) → 1,1,2 (u,u,i) combo extension
        _seq_is_ufp = (
            len(seq) >= 1 and
            isinstance(seq[0], dict) and
            sorted(seq[0].get("hold_group", [])) == ["d", "i", "w"]
        )
        if _seq_is_ufp:
            self._uf_right_punch_postreact(dd, dt)

        # ── Jab Cross Jab (u,i,u / 1,2,1) post-execution react ────────────────────
        # Detect exactly the three-key sequence: u → i → u (all plain strings).
        # Frame color drives the immediate follow-up:
        #   ON BLOCK ( -4f YELLOW) → hold guard — you are safe; wait for their move
        #   ON HIT   ( +5f GREEN ) → pressure — continue with jab (u) to maintain momentum
        #   ON CH    ( +8f GREEN ) → pressure — larger window; follow with u,i extension
        _seq_is_jcj = (
            len(seq) == 3 and
            seq[0] == "u" and
            seq[1] == "i" and
            seq[2] == "u"
        )
        if _seq_is_jcj:
            self._jab_cross_jab_postreact(dd, dt)

        # ── Up-Forward Kick Cross Body (W+D+k, i, u+i / uf+4, 2, 1+2) post-execution react ──
        # Detect: hold_group [w,d,k] as first step, then "i", then simultaneous (u,i).
        # Frame color drives the immediate follow-up:
        #   ON BLOCK (-6f YELLOW) → hold guard — SAFE; stand-block their retaliation
        #   ON HIT   (+5f GREEN ) → pressure — continue with jab (u)
        #   ON CH    (+9f GREEN ) → pressure — continue with jab (u)
        _seq_is_ufkcb = (
            len(seq) >= 3 and
            isinstance(seq[0], dict) and
            sorted(seq[0].get("hold_group", [])) == ["d", "k", "w"] and
            seq[1] == "i" and
            isinstance(seq[2], (tuple, list)) and
            set(seq[2]) == {"u", "i"}
        )
        if _seq_is_ufkcb:
            self._uf_kick_cross_body_postreact(dd, dt)

        # ── Down-Forward Low Jab (D+S+u / df+1) post-execution react ─────────────────────
        # Detect hold_group [d, s, u] as the sole step.
        # Frame color drives the immediate follow-up:
        #   ON BLOCK (-12f RED   ) → backdash  — UNSAFE; get out immediately
        #   ON HIT   (  0f WHITE ) → neutral   — 50/50; act with fastest option
        #   ON CH    ( +5f GREEN ) → pressure  — follow with jab (u)
        _seq_is_dfp = (
            len(seq) >= 1 and
            isinstance(seq[0], dict) and
            sorted(seq[0].get("hold_group", [])) == ["d", "s", "u"]
        )
        if _seq_is_dfp:
            self._df_low_jab_postreact(dd, dt)

        # ── Right Punch Double (i,i / 2,2) post-execution react ───────────────────────
        # Detect exactly the two-key sequence: i → i (both plain "i" strings).
        # Frame color drives the immediate follow-up:
        #   ON BLOCK (-11f RED  ) → backdash — UNSAFE; opponent's jab is coming
        #   ON HIT   ( +6f GREEN) → combo   — continue with a follow-up string
        #   ON CH    (+10f GREEN) → combo   — strong extension window
        _seq_is_rpd = (
            len(seq) == 2 and
            seq[0] == "i" and
            seq[1] == "i"
        )
        if _seq_is_rpd:
            self._right_punch_double_postreact(dd, dt)

        # ── Down Right Punch Pressure String (S+i, u, i / d+2, 1, 2) react ──────────────
        # Detect: first item is a hold_group dict with ["i","s"], then "u", then "i".
        _seq_is_siui = (
            len(seq) >= 3
            and isinstance(seq[0], dict)
            and sorted(seq[0].get("hold_group", [])) == ["i", "s"]
            and seq[1] == "u"
            and seq[2] == "i"
        )
        if _seq_is_siui:
            # Variant 2 (round-start pressure, RED on block): fires when the
            # FrameAdvantageBrain is in a neutral / full-advantage state — i.e.
            # the opening of a round or after a knockdown (green / white).
            # Variant 1 (mid-round safe pressure, YELLOW on block): fires otherwise.
            _brain_color = getattr(self.frame_brain, "current_color", "")
            if _brain_color in ("green", "white"):
                self._siuiv2_roundstart_postreact(dd, dt)
            else:
                self._s_i_pressure_postreact(dd, dt)

        # ── Reaching Low Kick Double (k+j, s+i / 3+4, d+2) react ───────────────────────
        # Detect: seq[0] is a tuple/list with j+k, seq[1] is hold_group dict with s+i.
        _seq_is_kjsi = (
            len(seq) >= 2
            and isinstance(seq[0], (tuple, list))
            and sorted(seq[0]) == ["j", "k"]
            and isinstance(seq[1], dict)
            and sorted(seq[1].get("hold_group", [])) == ["i", "s"]
        )
        if _seq_is_kjsi:
            self._kj_si_reach_postreact(dd, dt)

        # ── Back Right Cross into Body Blow (A+i, u+i / b+2, 1+2) react ──────────────────
        # Detect: seq[0] is hold_group dict with ["a","i"], seq[1] is tuple ("u","i").
        _seq_is_aiui = (
            len(seq) >= 2
            and isinstance(seq[0], dict)
            and sorted(seq[0].get("hold_group", [])) == ["a", "i"]
            and isinstance(seq[1], (tuple, list))
            and sorted(seq[1]) == ["i", "u"]
        )
        if _seq_is_aiui:
            self._ai_ui_press_postreact(dd, dt)

        # ── Dash-In Right Punch (D,D,d,i / f,F,f,2) react ─────────────────────────────
        # Detect: seq[0] and seq[1] are hold_group dicts with ["d"],
        # seq[2] == "d" (tap), seq[3] == "i" (RP).
        _seq_is_dddi = (
            len(seq) >= 4
            and isinstance(seq[0], dict)
            and seq[0].get("hold_group") == ["d"]
            and isinstance(seq[1], dict)
            and seq[1].get("hold_group") == ["d"]
            and seq[2] == "d"
            and seq[3] == "i"
        )
        if _seq_is_dddi:
            self._dddi_dash_postreact(dd, dt)

        # ── Back Sway Punch Double (A+u, a, A+i / b+1, b, b+2) react ────────────────────
        # Detect: seq[0] hold_group ["a","u"], seq[1]=="a" tap, seq[2] hold_group ["a","i"].
        _seq_is_auai = (
            len(seq) >= 3
            and isinstance(seq[0], dict)
            and sorted(seq[0].get("hold_group", [])) == ["a", "u"]
            and seq[1] == "a"
            and isinstance(seq[2], dict)
            and sorted(seq[2].get("hold_group", [])) == ["a", "i"]
        )
        if _seq_is_auai:
            self._auai_sway_postreact(dd, dt)

        _seq_is_saui = (
            len(seq) >= 1
            and isinstance(seq[0], dict)
            and sorted(seq[0].get("hold_group", [])) == ["a", "i", "s", "u"]
        )
        if _seq_is_saui:
            self._saui_db_postreact(dd, dt)

        _seq_is_uiusi = (
            len(seq) >= 4
            and seq[0] == "u"
            and seq[1] == "i"
            and seq[2] == "u"
            and isinstance(seq[3], dict)
            and sorted(seq[3].get("hold_group", [])) == ["i", "s"]
        )
        if _seq_is_uiusi:
            self._uiusi_jcj_low_postreact(dd, dt)

        _seq_is_uiui = (
            len(seq) >= 4
            and seq[0] == "u"
            and seq[1] == "i"
            and seq[2] == "u"
            and seq[3] == "i"
        )
        if _seq_is_uiui:
            self._uiui_jcjc_postreact(dd, dt)

        _seq_is_saki = (
            len(seq) >= 3
            and isinstance(seq[0], dict)
            and sorted(seq[0].get("hold_group", [])) == ["a", "k", "s"]
            and seq[1] == "i"
            and isinstance(seq[2], tuple)
            and sorted(seq[2]) == ["i", "u"]
        )
        if _seq_is_saki:
            self._saki_db_kick_cross_body_postreact(dd, dt)

        # Accumulate session-level damage for summary generation
        if dd > 0:
            self._session_damage_dealt += dd
        # Take a periodic score snapshot for trend analysis (60s interval)
        self._take_score_snapshot()

        # Record attack event for real-time feedback algorithm
        self._record_feedback_event(is_attack=True, damage_done=dd, damage_taken=dt)

        return dd, dt

    def _body_blow_cross_postreact(self, dd: float, dt: float):
        """React immediately after executing Body Blow Cross (u+i / 1+2).

        This method encodes the complete Tekken frame-advantage logic for the
        move, driving the bot's very next input based on the color indicator:

        Strike level — MID
        ──────────────────
        Only a STANDING guard blocks a MID move.
        A CROUCHING opponent's guard does NOT cover MID — they take full damage.

        Frame outcomes
        ──────────────
        On BLOCK  -12f  RED    → Opponent recovers 12f before you.
                                  Their fastest 10f jab connects before you can
                                  guard.  Bot must BACKDASH immediately.

        On HIT    +6f   GREEN  → You recover 6f before the opponent.
                                  You have the initiative — press a jab (u) or
                                  continue with a 1,1,2 string.

        On CH     +10f  GREEN  → Counter-hit gives +10f.
                                  Enough frames for a combo extension.
        """
        # Determine the blocking outcome from the HP deltas:
        #   dd > 0              → the move landed (hit or CH)
        #   dd == 0 and dt == 0 → most likely blocked (no damage either way)
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = body_blow_cross_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,      # bot cannot read opponent stance directly,
                                              # but MID hits regardless — result is same
            counter_hit        = _counter_hit,
        )

        # Log so the result is visible in the console and history summaries
        self.logger.debug(result["label"])

        # ── Act on the frame color ────────────────────────────────────────────
        action = result["action"]

        if action == "backdash":
            # RED (-12f on block): opponent acts first — we CANNOT guard their next
            # hit.  Backdash to create distance and reset to neutral.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.07)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "attack":
            # GREEN (+6f on hit): we recover first — immediate jab follow-up.
            # Any move with startup <= 6f will connect before they can respond.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass

        elif action == "combo":
            # GREEN (+10f on counter-hit): large advantage — extend the string.
            try:
                self.combo_manager.execute_sequence(["u", "u", "i"])
            except Exception:
                pass
        # "block" and "50_50" fall through — bot's main loop handles those

    def _step_in_rush_postreact(self, dd: float, dt: float):
        """React immediately after executing Step-In Rush (F+k+j, i, u / F+3+4, 2, 1).

        Encodes the complete Tekken frame-advantage and strike-level logic for
        this move, then drives the bot's very next input based on the color.

        Input recap
        ───────────
        F+k+j, i, u  (bot keys: D+k+j, i, u)
          F (D)  = hold forward — UPPERCASE = continuous press ≥ 80 ms
          +k+j   = press RK (k) and LK (j) at the same time as forward (one frame)
          , i    = release all, then tap RP (i)
          , u    = release i, then tap LP (u)
          execute_sequence: [{"hold_group": ["d","k","j"], "dur": 0.32}, "i", "u"]

        Strike level — MID
        ──────────────────
        MID moves are blocked ONLY by a standing guard (opponent upright + back).
        A CROUCHING opponent's guard does NOT cover MID:
          → They take the full hit even while holding guard and crouching.
          → Mix this with HIGH strings such as 1,1,2 to punish both stances:
               - Opponent stands and guards HIGH strings   → use MID to hit through
               - Opponent crouches to duck HIGH strings    → MID connects anyway

        Frame outcomes
        ──────────────
        On BLOCK  −15f  RED
          Opponent recovers 15 frames before you.  A 15-frame launcher (or any
          move with startup ≤ 15) converts to a full juggle combo.  You CANNOT
          guard or interrupt.  Backdash the instant the move ends.

        On HIT    +8f  GREEN
          You recover 8 frames before the opponent.  You act first.
          Any move with startup ≤ 8 frames connects before they can block.
          Follow up with jab (u) or continue with 1,1,2 (u, u, i).

        On CH    +14f  GREEN
          Counter-hit delivers +14f.  This is full juggle-launch range —
          extend into a full combo string.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = step_in_rush_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,   # MID hits regardless of crouching
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-15f on block): LAUNCH PUNISHABLE.
            # Opponent recovers 15 frames before us; their combo is incoming.
            # Backdash to create distance and leave the danger zone.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.09)   # slightly longer escape for -15f vs -12f
                pydirectinput.keyUp(_back)
                time.sleep(0.04)
                # Double-tap back for extra distance (back-dash)
                pydirectinput.keyDown(_back)
                time.sleep(0.06)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "attack":
            # GREEN (+8f on hit): we recover first — jab follow-up.
            # i10 jab is safe here; 8f advantage means it connects before block.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass

        elif action == "combo":
            # GREEN (+14f on counter-hit): launch-range advantage.
            # 1,1,2 string (u,u,i) extends the combo window.
            try:
                self.combo_manager.execute_sequence(["u", "u", "i"])
            except Exception:
                pass
        # "block" / "50_50" fall through — bot's main loop handles those

    def _uf_right_punch_postreact(self, dd: float, dt: float):
        """React immediately after executing Up-Forward Right Punch (W+D+i / uf+2).

        Encodes the complete Tekken strike-level and frame-advantage logic for
        this move and drives the bot’s very next input based on the color indicator.

        Input recap
        ───────────
        W+D+i  (Tekken: uf+2)
          W   = hold W (up)      — UPPERCASE = continuous press ≥ 80 ms
          D   = hold D (forward) — UPPERCASE = continuous press
          i   = tap i (RP)       — fired simultaneously with W and D
          All three are pressed in the same Tekken frame (≤ 16.67 ms).
          execute_sequence: [{"hold_group": ["w","d","i"], "dur": 0.32}]

        Strike level — MID
        ──────────────────
        Only a STANDING guard can block a MID move.
        A CROUCHING opponent’s guard does NOT cover MID:
          → They take the full hit even while holding guard while crouching.

        High-level guard matrix for this move:
          Opponent STANDING + guards   → BLOCKED  (-13f RED — backdash)
          Opponent STANDING + no guard → HIT      (+8f GREEN — combo starter)
          Opponent CROUCHING           → HIT      (+8f GREEN, guard irrelevant)
          Mid-attack interrupt (CH)    → CH       (+12f GREEN — combo extend)

        When to use
        ───────────
        • Opponent keeps CROUCHING to dodge your HIGH jab strings (1,1,2):
          they will eat this MID hit for full damage.
        • Combo starter: the +8f on-hit window lets you immediately link into
          jab (u), jab×2 (u,u), or the full 1,1,2 string (u,u,i).
        • Counter-hit: +12f gives enough frames for a full combo extension.

        Frame outcomes
        ──────────────
        On BLOCK  −13f  RED
          Opponent recovers 13 frames before you.  Their 10-frame jab (i10)
          connects before you can guard.  You CANNOT block in time.
          Backdash immediately to create distance.

        On HIT    +8f  GREEN
          You recover 8 frames before the opponent — you act first.
          This is the combo starter window.  Any move with startup ≤ 8 frames
          connects before they can block or interrupt.
          Follow up: jab (u) or full 1,1,2 string (u,u,i).

        On CH    +12f  GREEN
          Counter-hit delivers +12f.  Continue with a full combo extension.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = uf_right_punch_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,   # MID connects regardless
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-13f on block): opponent’s i10 jab is connecting before we can guard.
            # Backdash to escape the punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "attack":
            # GREEN (+8f on hit): combo starter — link directly into jab.
            # +8f means our jab (i10) connects before they can react.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass

        elif action == "combo":
            # GREEN (+12f on counter-hit): 12-frame window — extend with 1,1,2.
            try:
                self.combo_manager.execute_sequence(["u", "u", "i"])
            except Exception:
                pass
        # "block" / "50_50" fall through — bot’s main loop handles those


    # ────────────────────────────────────────────────────────────────
    def _jab_cross_jab_postreact(self, dd: float, dt: float):
        """React immediately after executing Jab Cross Jab (u,i,u / 1,2,1).

        Input recap
        ───────────
        u, i, u  (Tekken: 1,2,1)
          u  = tap u (LP)  — first jab
          i  = tap i (RP)  — right cross
          u  = tap u (LP)  — closing jab
          All three are sequential individual taps pressed one after another.
          execute_sequence: ["u", "i", "u"]

        Strike level — HIGH, HIGH, HIGH
        ────────────────────────────────────────────────────────────────────────
        ALL three hits are HIGH.

        HIGH moves:
          • BLOCKED by an opponent STANDING and holding guard (normal block)
          • DUCKED (ALL hits whiff) by an opponent CROUCHING
          • Evaded/interrupted by high-crush moves (e.g., low stances)

        High-level guard matrix:
          Opponent STANDING + guards    → BLOCKED  (-4f YELLOW — safe)
          Opponent STANDING + no guard  → HIT      (+5f GREEN  — pressure follow-up)
          Opponent CROUCHING            → WHIFF    (all three HIGH hits miss; be careful)
          Mid-attack interrupt (CH)     → CH       (+8f GREEN  — bigger pressure window)

        Frame outcomes
        ──────────────
        On BLOCK  −4f  YELLOW
          The opponent recovers 4 frames before you. However, YOU ARE SAFE:
          their fastest jab (i10) cannot punish you at -4f.
          You can stand-block their fastest retaliation.  Hold guard briefly
          then look for the next opening.

        On HIT    +5f  GREEN
          You recover 5 frames before the opponent.
          Any move with startup <= 5 frames connects before they can act.
          Continue with jab (u) or begin a mix-up (e.g., uf+2 vs a crouching
          opponent who ducks to escape the HIGH string).

        On CH    +8f  GREEN
          Counter-hit gives +8f.  Continue with a jab (u) or u,i to keep
          the momentum going for even more frame advantage.

        Tips
        ────
        • PRIMARY USE: Pressure tool — keep the opponent guessing and hesitating.
        • After a YELLOW block: do NOT continue recklessly; respect their
          safe-but-slower-recovery window and wait.
        • After a GREEN hit: press jab (u) immediately to maintain pressure.
        • Watch for CROUCHING opponents: if they start ducking this string,
          switch to W+D+i (uf+2 MID) which cannot be ducked.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = jab_cross_jab_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "hold":
            # YELLOW (-4f on block): we are SAFE but opponent acts first.
            # Stand-guard briefly to absorb any fast retaliation jab.
            try:
                time.sleep(0.05)   # 3-frame pause — let their fastest punish window pass
            except Exception:
                pass

        elif action == "pressure":
            # GREEN (+5f on hit, or +8f on CH): we act first.
            # Continue with jab (u) to maintain pressure momentum.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _uf_kick_cross_body_postreact(self, dd: float, dt: float):
        """React immediately after executing W+D+k, i, u+i (uf+4, 2, 1+2).

        Input recap
        ───────────
        W+D+k, i, u+i  (Tekken: uf+4, 2, 1+2)
          W+D+k  = hold W (up) + hold D (forward) + tap k (RK) simultaneously
          i      = tap i (RP / right punch) — sequential, after hold releases
          u+i    = tap u (LP) + tap i (RP) simultaneously — body blow
          execute_sequence: [{"hold_group": ["w","d","k"], "dur": 0.32}, "i", ("u","i")]

        Strike levels — LOW, HIGH, MID
        ──────────────────────────────────────────────────────────────────────────
        Each hit has a DIFFERENT height.  This mixed-height string is designed
        to catch opponents who are standing still or playing passively:

          Hit 1 — LOW  (W+D+k / uf+4):
            • NOT blocked by standing guard — standing opponent takes the hit.
            • CAN be blocked by a crouching opponent (low guard).

          Hit 2 — HIGH  (i / RP):
            • Blocked by standing guard.
            • Whiffs if opponent is crouching.

          Hit 3 — MID  (u+i / 1+2):
            • Only a STANDING guard can block.
            • Crouching opponents CANNOT block — they take the full hit.

        Full guard matrix:
          Opponent STANDING + no guard  → ALL THREE connect  (+5f GREEN)
          Opponent STANDING + guarding  → Blocked             (-6f YELLOW — SAFE)
          Opponent CROUCHING (low block)→ Hit 1 low-blocked, Hit 2 whiffs,
                                          Hit 3 MID connects — partial damage
          Counter-hit interrupt         → CH  (+9f GREEN)

        Frame outcomes
        ──────────────
        On BLOCK  −6f  YELLOW
          Opponent recovers 6 frames before you.  YOU ARE SAFE — i10 jab does
          NOT punish at -6f.  Stand-block their retaliation, then wait for
          the next opening.

        On HIT    +5f  GREEN
          You recover 5 frames before the opponent.  Any move with startup
          <= 5 frames connects before they can react.  Press jab (u) or a
          mix-up string immediately.

        On CH    +9f  GREEN
          Counter-hit gives +9f.  Continue with jab (u) or pressure string.

        When to use
        ───────────
        • Opponent is STANDING STILL or playing PASSIVELY — the LOW first
          hit lands before they react when they are not specifically low-blocking.
        • Do NOT use when opponent is actively crouching — Hit 2 (HIGH) whiffs
          and Hit 1 (LOW) is blocked by their low guard.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = uf_kick_cross_body_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "hold":
            # YELLOW (-6f on block): SAFE — stand-guard to absorb retaliation.
            try:
                time.sleep(0.05)   # 3-frame pause — absorb their fastest punish window
            except Exception:
                pass

        elif action == "pressure":
            # GREEN (+5f on hit / +9f on CH): we act first.
            # Press jab (u) to maintain pressure.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _df_low_jab_postreact(self, dd: float, dt: float):
        """React immediately after executing Down-Forward Low Jab (D+S+u / df+1).

        Input recap
        ───────────
        D+S+u  (Tekken: df+1)
          D  = hold D (forward direction, UPPERCASE = continuous press >= 80 ms)
          S  = hold S (down direction,    UPPERCASE = continuous press)
          u  = tap u (LP / left punch) simultaneously with D and S
          All three are pressed within the same Tekken frame (<= 16.67 ms).
          execute_sequence: [{"hold_group": ["d","s","u"], "dur": 0.32}]

        Strike level — LOW
        ─────────────────────────────────────────────────────────────────────
        This is a LOW move.  The rules for LOW:

          • A STANDING opponent's normal (high/mid) guard does NOT cover LOW.
            They take the full hit unless they specifically use low-guard.
          • A CROUCHING opponent CAN block LOW with their crouch guard.
          • High-crush moves are unaffected by LOW attacks.
          • Low-parry (hold D/B at the right moment) can counter this move.

        Full guard matrix:
          Opponent STANDING + normal guard  → HIT    (0f  WHITE — neutral, act immediately)
          Opponent STANDING + low-guard     → BLOCKED (-12f RED  — UNSAFE, backdash)
          Opponent CROUCHING + holding guard→ BLOCKED (-12f RED  — UNSAFE, backdash)
          Counter-hit (interrupt startup)   → CH     (+5f GREEN — follow with jab)

        Frame outcomes
        ──────────────
        On BLOCK  -12f  RED
          Opponent recovers 12 frames before you.  YOU ARE UNSAFE — their i10
          jab connects before you can guard.  Backdash immediately.

        On HIT    0f  WHITE
          Both players recover at exactly the same time.  Neither has an
          advantage.  This is a neutral 50/50 — the next action by either
          player is simultaneous.  Act immediately with the fastest option
          (jab u) or choose a grab for a 50/50 mix-up.

        On CH    +5f  GREEN
          Counter-hit gives +5f.  Follow up with jab (u) before opponent
          can recover.

        Tips
        ────
        • PRIMARY USE: against opponents who are TOO PASSIVE and STANDING —
          their standing guard does not cover LOW, so this lands freely.
        • Do NOT spam — a reactive opponent will crouch-guard and punish
          the -12f RED on block.
        • After WHITE 0f hit: jab (u) or grab are both viable 50/50 options.
        • If opponent adapts by crouching, switch to MID moves (uf+2, 1+2).
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = df_low_jab_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-12f on block): UNSAFE — opponent's i10 jab is coming.
            # Backdash immediately to escape punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "neutral":
            # WHITE (0f on hit): both recover simultaneously — 50/50.
            # Press jab (u) immediately to contest the neutral frame.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass

        elif action == "pressure":
            # GREEN (+5f on CH): we act first — follow with jab (u).
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _right_punch_double_postreact(self, dd: float, dt: float):
        """React immediately after executing Right Punch Double (i,i / 2,2).

        Input recap
        ───────────
        i, i  (Tekken: 2,2)
          i  = tap i (RP / right punch) — first hit, HIGH
          i  = tap i (RP / right punch) — second hit, MID
          Both are sequential individual taps pressed one after the other.
          execute_sequence: ["i", "i"]

        Strike levels — HIGH, MID
        ─────────────────────────────────────────────────────────────────────
        The two hits cover DIFFERENT heights:

          Hit 1 — HIGH  (first i / RP):
            • Blocked by opponent STANDING with guard.
            • DUCKED (whiffs) if opponent is crouching.
            • Evaded by high-crush moves.

          Hit 2 — MID  (second i / RP):
            • ONLY a STANDING guard can block it.
            • A CROUCHING opponent CANNOT block MID — they take the full hit.
            • Cannot be ducked.

        Full guard matrix:
          Opponent STANDING + guards   → BLOCKED  (-11f RED — UNSAFE)
          Opponent STANDING + no guard → HIT      (+6f  GREEN — continue combo)
          Opponent CROUCHING           → Hit 1 whiffs (HIGH ducked),
                                         Hit 2 (MID) connects — partial damage
          Counter-hit interrupt (CH)   → CH       (+10f GREEN — strong follow-up)

        Frame outcomes
        ──────────────
        On BLOCK  -11f  RED
          Opponent recovers 11 frames before you.  YOU ARE UNSAFE — their i10
          jab connects before you can guard.  Backdash immediately.

        On HIT    +6f  GREEN
          You recover 6 frames before the opponent.  Continue the juggle or
          combo string immediately with another attack.

        On CH    +10f  GREEN
          Counter-hit gives +10f.  Strong window for a full combo extension.

        When to use
        ───────────
        • PRIMARY USE: in the MIDDLE OF COMBOS, after a LAUNCHER or after
          a COMBO STARTER that gives +6f or more frame advantage.
        • The MID second hit guarantees at least partial damage even if the
          opponent is crouching during the juggle state.
        • Do NOT use as a stand-alone poke vs. a guarding opponent — -11f RED
          means you WILL be punished.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = right_punch_double_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-11f on block): UNSAFE — opponent's i10 jab is coming.
            # Backdash to escape punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "combo":
            # GREEN (+6f on hit / +10f on CH): we act first.
            # Continue the combo with jab (u) or a follow-up string.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    def _s_i_pressure_postreact(self, dd: float, dt: float):
        """React immediately after executing Down Right Punch Pressure String (S+i, u, i / d+2, 1, 2).

        Input recap
        ───────────
        S+i, u, i  (Tekken: d+2, 1, 2)
          S+i  = hold S (down) + tap i (RP) simultaneously — d+2 (LOW)
          u    = tap u (LP / left punch) — MID
          i    = tap i (RP / right punch) — HIGH
          execute_sequence: [{"hold_group": ["s","i"], "dur": 0.32}, "u", "i"]

        Strike levels — LOW, MID, HIGH
        ─────────────────────────────────────────────────────────────────────
        Three different heights:

          Hit 1 — LOW  (S+i / d+2):
            • Standing guard does NOT block LOW — opponent takes the hit.
            • Crouching guard CAN block LOW with low-guard.

          Hit 2 — MID  (u / 1):
            • ONLY standing guard blocks MID.
            • CROUCHING opponent CANNOT block MID — they take the full hit.

          Hit 3 — HIGH (i / 2):
            • Standing guard blocks HIGH.
            • DUCKED (whiffs) if opponent is crouching.

        Frame outcomes
        ──────────────
        On BLOCK  -7f  YELLOW
          Opponent recovers 7 frames before you.  YOU ARE SAFE —
          their i10 jab does NOT connect at -7f.
          Stand-block their retaliation, then wait for the opening.

        On HIT    +5f  GREEN
          You recover 5 frames before the opponent.
          Follow with jab (u) or continue the offensive pressure.

        On CH    +8f  GREEN
          Counter-hit gives +8f.  Strong pressure window —
          follow with jab (u) or another attack immediately.

        When to use
        ───────────
        • GREAT PRESSURE MOVE — use it often during mid-round exchanges.
        • Do NOT use at the START OF ROUNDS — LOW opener is vulnerable;
          crouching block leads to YELLOW frame disadvantage and wastes opener.
        • YELLOW on block: safe — hold guard briefly and wait for response.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = s_i_pressure_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "block_and_wait":
            # YELLOW (-7f on block): SAFE — opponent acts first but cannot punish.
            # Hold guard briefly to absorb their fastest retaliation, then resume.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.05)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "pressure":
            # GREEN (+5f on hit / +8f on CH): we act first.
            # Continue pressure with jab (u).
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    def _kj_si_reach_postreact(self, dd: float, dt: float):
        """React immediately after executing Reaching Low Kick Double (k+j, s+i / 3+4, d+2).

        Input recap
        ───────────
        k+j, s+i  (Tekken: 3+4, d+2)
          k+j  = simultaneous tap k (RK) + j (LK) — 3+4 reaching kick (LOW)
          s+i  = hold S (down) + tap i (RP) simultaneously — d+2 follow-up (LOW)
          execute_sequence: [('k','j'), {'hold_group': ['s','i'], 'dur': 0.32}]

        Strike level — LOW (both hits)
        ───────────────────────────────────────────────────────────────────
          Hit 1 (k+j / 3+4 kick): LOW — standing guard does NOT block it.
          Hit 2 (s+i / d+2 punch): LOW — standing guard does NOT block it.
          Both hits: Crouching guard CAN block. Low-parry can counter.

        Full guard matrix:
          Opponent STANDING + normal guard  → HIT     (+2f GREEN — slight advantage)
          Opponent STANDING + low guard     → BLOCKED (-12f RED  — UNSAFE)
          Opponent CROUCHING + guard        → BLOCKED (-12f RED  — UNSAFE)
          Counter-hit interrupt (CH)        → CH      (+6f GREEN — jab links)

        Frame outcomes
        ──────────────
        On BLOCK  -12f  RED
          UNSAFE — opponent's i10 jab punishes you.
          Backdash out of range immediately.

        On HIT    +2f  GREEN (marginal; WHITE at max range)
          Very slight frame lead.  Jab (u) on reaction or hold back to
          consolidate position rather than pushing into range.

        On CH    +6f  GREEN
          Counter-hit gives +6f.  Jab (u) links cleanly before opponent recovers.

        When to use
        ───────────
        • FAR-TO-MIDDLE range or when REACHING / APPROACHING.
        • Whiff punisher: use when you see the opponent commit to a slow move.
        • Do NOT use at point-blank range vs. an opponent who is actively
          crouching — the LOW hits get blocked and -12f RED will be punished.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = kj_si_reach_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-12f on block): UNSAFE — opponent's jab is coming.
            # Backdash to escape punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "jab_followup":
            # GREEN (+2f hit / +6f CH): we act first.
            # Jab (u) links before opponent can react.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    def _ai_ui_press_postreact(self, dd: float, dt: float):
        """React immediately after executing Back Right Cross into Body Blow (A+i, u+i / b+2, 1+2).

        Input recap
        ───────────
        A+i, u+i  (Tekken: b+2, 1+2)
          A+i  = hold A (back) + tap i (RP) simultaneously — b+2 (HIGH right cross)
          u+i  = tap u (LP) + tap i (RP) simultaneously   — 1+2 (MID body blow)
          CONDITIONAL: u+i is ONLY pressed when A+i connects.
          execute_sequence: [{'hold_group': ['a','i'], 'dur': 0.32}, ('u','i')]

        Strike levels — HIGH (A+i), MID (u+i)
        ───────────────────────────────────────────────────────────────────
          A+i (b+2)  HIGH: blocked by standing guard; DUCKED if crouching.
          u+i (1+2)  MID:  only standing guard blocks; crouching CANNOT block.
          If A+i is blocked — do NOT press u+i. Backdash immediately.
          If A+i hits — u+i is guaranteed on a standing opponent.

        Frame outcomes
        ──────────────
        On BLOCK  -13f  RED
          UNSAFE — opponent's i10 jab punishes before you can guard.
          Backdash immediately.

        On HIT    +6f  GREEN
          You act first by 6 frames.
          A+i connected — u+i (1+2 MID) is already part of the executed
          sequence. After the full string: follow with jab (u) or hold back.

        On CH    +10f  GREEN
          Large counter-hit advantage — full combo extension window.
          Follow with jab (u) to continue.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = ai_ui_press_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-13f on block): UNSAFE — opponent's jab is coming.
            # Backdash to escape punish range. u+i was NOT pressed (blocked state).
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action in ("body_blow_followup", "combo"):
            # GREEN (+6f hit / +10f CH): A+i connected; u+i was already executed
            # as part of the sequence. After the full string, press jab (u)
            # to continue the offensive momentum.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    def _dddi_dash_postreact(self, dd: float, dt: float):
        """React immediately after executing Dash-In Right Punch (D,D,d,i / f,F,f,2).

        Input recap
        ───────────
        D,D,d,i  (Tekken: f,F,f,2)
          D  = hold D (forward, UPPERCASE = continuous press >= 80 ms)
          D  = hold D again (second continuous forward — builds running momentum)
          d  = tap d (forward, lowercase = quick non-continuous press)
          i  = tap i (RP / right punch) — lands during the running dash
          execute_sequence: [{'hold_group': ['d'], 'dur': 0.32},
                             {'hold_group': ['d'], 'dur': 0.32},
                             'd', 'i']

        Strike level — MID
        ───────────────────────────────────────────────────────────────────
          MID rules: ONLY standing guard blocks it.
          CROUCHING opponent CANNOT block MID — they take the full hit.
          Cannot be ducked or avoided by crouching.

        Frame outcomes — ALL GREEN
        ──────────────
        On BLOCK  +2f  GREEN
          Safe even when blocked. Pushback at long range gives a slight
          frame lead. Press jab (u) or hold back to maintain distance.

        On HIT    +5f  GREEN
          You act first by 5 frames. Follow immediately with jab (u)
          or continue the pressure string.

        On CH    +8f  GREEN
          Counter-hit gives +8f. Good combo window — jab (u) or jab
          cross (u,i) links cleanly.

        When to use
        ───────────
        • PRIMARY USE: opponent is at FAR range. The three forward inputs
          (D,D,d) close the gap before the punch lands.
        • GREEN on block means this move is ALWAYS safe — never a liability.
        • MID bypasses crouching guard completely.
        • Do NOT use at close range — the dash inputs slow the startup
          at point-blank and disrupt the close-range rhythm.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = dddi_dash_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action in ("press_jab", "combo"):
            # GREEN on block (+2f) / hit (+5f) / CH (+8f): always safe to follow.
            # Press jab (u) for immediate follow-up or to challenge the neutral.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    def _auai_sway_postreact(self, dd: float, dt: float):
        """React immediately after executing Back Sway Punch Double (A+u, a, A+i / b+1, b, b+2).

        Input recap
        ───────────
        A+u, a, A+i  (Tekken: b+1, b, b+2)
          A+u  = hold A (back) + tap u (LP) simultaneously  — b+1 (HIGH)
          a    = tap a (back step)  — brief back-step between the two punches
          A+i  = hold A (back) + tap i (RP) simultaneously  — b+2 (HIGH)
          execute_sequence: [{'hold_group': ['a','u'], 'dur': 0.32},
                             'a',
                             {'hold_group': ['a','i'], 'dur': 0.32}]

        Strike levels — HIGH, HIGH
        ───────────────────────────────────────────────────────────────────
        BOTH hits are HIGH:
          A+u (b+1): blocked by standing guard; DUCKED if crouching.
          A+i (b+2): blocked by standing guard; DUCKED if crouching.
          If opponent is crouching — both punches whiff entirely. Do not use.

        Frame outcomes
        ──────────────
        On BLOCK  -11f  RED
          UNSAFE — backdash immediately after the string.

        On HIT    +7f  GREEN
          7-frame advantage: jab (u) links cleanly before opponent recovers.

        On CH    +12f  GREEN
          Primary pay-off vs. aggressive opponents. Large combo window.
          Follow with jab (u) or jab cross (u, i) immediately.

        When to use
        ───────────
        • ANTI-AGGRESSION: activate when reading that the opponent will rush in.
        • The back-step (a) between the punches baits forward movement and
          catches the opponent in their startup frames for the +12f CH bonus.
        • Do NOT use vs. crouching or passive/retreating opponents.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = auai_sway_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-11f on block): UNSAFE — opponent's jab is coming.
            # Backdash to escape punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action in ("pressure", "combo"):
            # GREEN (+7f hit / +12f CH): we act first.
            # Jab (u) links before opponent can respond.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _saui_db_postreact(self, dd: float, dt: float):
        """React after executing d/b+1+2 — Down-Back Body Cross (S+A+u+i).

        Notation
        ────────
        S+A+u+i — all four simultaneous:
          S + A  = hold down-back (d/b) direction
          u + i  = tap LP + RP (both punches / 1+2)

        Frame outcomes
        ──────────────
        On BLOCK  −13f  RED    — UNSAFE; backdash immediately
        On HIT    + 6f  GREEN  — you recover first; jab follow-up
        On CH     +10f  GREEN  — caught opponent mid-startup; continue pressure

        When to use
        ───────────
        • ANTI-AGGRESSION: great when opponent is about to attack — the
          down-back posture evades some high attacks and the MID punch
          catches the opponent in their startup frames for a CH bonus.
        • MID level: crouching opponents CANNOT block this — lands freely
          against a crouching or ducking opponent.
        • Do NOT use recklessly — RED on block (-13f) means opponent's
          i10 jab connects before you recover; backdash immediately.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = saui_db_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-13f on block): UNSAFE — opponent's jab is coming.
            # Backdash to escape punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action in ("pressure", "combo"):
            # GREEN (+6f hit / +10f CH): we act first.
            # Jab (u) links before opponent can respond.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _uiusi_jcj_low_postreact(self, dd: float, dt: float):
        """React after executing u, i, u, S+i — Jab Cross Jab Low (1,2,1,d+2).

        Notation
        ────────
        u, i, u, S+i  — four sequential inputs:
          u    = tap u (LP) — HIGH (1)
          i    = tap i (RP) — HIGH (2)
          u    = tap u (LP) — HIGH (1)
          S+i  = hold S (down) + tap i (RP) — LOW (d+2)

        Frame outcomes
        ──────────────
        On BLOCK  −12f  RED    — UNSAFE; backdash immediately
        On HIT    + 1f  GREEN  — borderline (can be 0 WHITE at range); jab follow-up
        On CH     + 5f  GREEN  — counter-hit; jab links cleanly

        When to use
        ───────────
        • MIX-UP: use when the opponent blocks the first RIGHT CROSS (i / hit 2)
          and consistently fails to defend LOW attacks.
        • The 1,2,1 rhythm conditions the opponent to stand-block HIGH; the
          LOW tail (d+2) then bypasses their standing guard for free damage.
        • On hit: +1f GREEN borderline — act immediately with jab (u) or stand back.
        • Do NOT use against opponents who actively crouch — the first 3 HIGH hits
          whiff entirely on a crouching opponent.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = uiusi_jcj_low_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-12f on block): UNSAFE — opponent's jab is coming.
            # Backdash to escape punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action in ("pressure", "combo"):
            # GREEN (+1f hit / +5f CH): we act first.
            # Jab (u) links before opponent can respond.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _uiui_jcjc_postreact(self, dd: float, dt: float):
        """React after executing u, i, u, i — Jab Cross Jab Cross (1,2,1,2).

        Notation
        ────────
        u, i, u, i  — four sequential taps:
          u  = tap u (LP) — HIGH (1) — jab
          i  = tap i (RP) — HIGH (2) — cross
          u  = tap u (LP) — HIGH (1) — jab
          i  = tap i (RP) — MID  (2) — cross (MID in combo/juggle state)

        Frame outcomes
        ──────────────
        On BLOCK  −14f  RED    — UNSAFE; backdash immediately
        On HIT    + 8f  GREEN  — you recover first; combo follow-up
        On CH     +12f  GREEN  — large advantage; full combo extension

        When to use
        ───────────
        • COMBO FINISHER: use at the END of juggle combos to close out with
          maximum hit count and damage. The 4th hit (MID) catches airborne
          or recovering opponents who cannot block during juggle state.
        • The GREEN +8f on hit means you still act first after the string
          lands, giving a pressure window to continue or hold back.
        • Do NOT use this as an opener against a standing guarding opponent—
          RED -14f on block will be punished immediately.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = uiui_jcjc_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-14f on block): UNSAFE — opponent's jab is coming.
            # Backdash to escape punish range.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "combo":
            # GREEN (+8f hit / +12f CH): we act first.
            # Jab (u) links before opponent can respond or hold back.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _saki_db_kick_cross_body_postreact(self, dd: float, dt: float):
        """React after executing S+A+k, i, u+i — Down-Back Kick Cross Body (d/b+4, 2, 1+2).

        Notation
        ────────
        S+A+k, i, u+i  — three sequential inputs:
          S+A+k  = hold S (down) + hold A (back) + tap k (RK) — LOW kick (d/b+4)
          i      = tap i (RP) — HIGH right cross (2)
          u+i    = tap u (LP) + i (RP) simultaneously — MID body blow (1+2)

        Frame outcomes
        ──────────────
        On BLOCK   − 8f  YELLOW — SAFE; opponent goes first but i10 jab does NOT reach
        On HIT    + 5f  GREEN  — you act first; continue pressure
        On CH     + 8f  GREEN  — follow with jab (u)

        When to use
        ───────────
        • CLOSE-RANGE STANDING OPPONENT ONLY: the LOW first hit (d/b+4)
          bypasses the standing opponent’s high/mid guard at close range.
        • The HIGH second hit and MID ender (1+2) ensure continued coverage
          against a standing blocking opponent.
        • Do NOT use against crouching opponents: the HIGH (i) second hit
          whiffs entirely on a crouch, and the LOW is blocked by crouch-guard.
        • YELLOW on block: safe — stand-block the opponent’s response, then
          continue pressure on the next opening.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = saki_db_kick_cross_body_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "hold_guard":
            # YELLOW (-8f on block): SAFE but opponent acts first.
            # Stand-block their fastest retaliation, then resume pressure.
            pass  # bot's guard state handles passive blocking

        elif action in ("pressure", "combo"):
            # GREEN (+5f hit / +8f CH): we act first.
            # Jab (u) links before opponent can respond.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _siuiv2_roundstart_postreact(self, dd: float, dt: float):
        """React after executing S+i, u, i — Round-Start Pressure V2 (d+2, 1, 2).

        Notation
        ────────
        S+i  = hold S (down) + tap i (RP) simultaneously — LOW right punch (d+2)
        u    = tap u (LP)                                 — MID left jab (1)
        i    = tap i (RP)                                 — MID right cross (2)

        Frame outcomes
        ──────────────
        On BLOCK  −10f  RED    — UNSAFE; backdash immediately
        On HIT     −3f  YELLOW — safe disadvantage; block opponent's response
        On CH      +3f  GREEN  — small advantage; follow with jab (u)

        When to use
        ───────────
        • ROUND-START PRESSURE TOOL: use at the very start of a round.
        • The LOW opener catches opponents who expect HIGH/MID openers.
        • RED on block: MUST backdash; do not stand still.
        • YELLOW on hit: block the single retaliatory hit, then resume offence.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = siuiv2_roundstart_pressure_strike_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-10f on block): UNSAFE — get out immediately.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "hold_guard":
            # YELLOW (-3f on hit): safe disadvantage — stand-block the retaliation.
            pass  # bot's guard state handles passive blocking

        elif action == "pressure":
            # GREEN (+3f CH): small advantage — one jab follow-up.
            try:
                self.combo_manager.execute_sequence(["u"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _wi_up_right_punch_postreact(self, dd: float, dt: float):
        """React after executing W+i — Up Right Punch (u+2) launcher.

        Notation
        ────────
        W+i  = hold W (up) + tap i (RP) simultaneously — u+2 (MID launcher)

        Frame outcomes
        ──────────────
        On BLOCK  −13f  RED    — UNSAFE; backdash immediately
        On HIT    LAUNCH GREEN — opponent airborne; begin juggle combo
        On CH     LAUNCH GREEN — same launch on counter-hit

        When to use
        ───────────
        • PRIMARY LAUNCHER for juggle combos.
        • Use mid-combo to extend a juggle.
        • PUNISH overly aggressive opponents — interrupt their startup.
        • RED on block: MUST backdash immediately.
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = wi_up_right_punch_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (-13f on block): UNSAFE — get out immediately.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "juggle":
            # LAUNCH: opponent is airborne — begin juggle combo.
            # Execute fast attacks (u or u,u,i) to capitalise before they land.
            try:
                self.combo_manager.execute_sequence(["u", "u", "i"])
            except Exception:
                pass
        # Any other action falls through — bot's main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _sdri_df_right_punch_postreact(self, dd: float, dt: float):
        """React after executing S+D+i — df+2 MID launcher.

        Frame outcomes
        ──────────────
        On BLOCK  −15f  RED    — UNSAFE; backdash immediately
        On HIT    LAUNCH GREEN — opponent airborne; begin juggle combo
        On CH     LAUNCH GREEN — same launch on counter-hit
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = sdri_df_right_punch_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (−15f on block): UNSAFE — get out immediately.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "juggle":
            # LAUNCH: opponent is airborne — begin juggle combo.
            try:
                self.combo_manager.execute_sequence(["u", "u", "i"])
            except Exception:
                pass
        # Any other action falls through — bot’s main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _dsj_df_kick_cross_postreact(self, dd: float, dt: float):
        """React after executing D+S+j,i — df+3,2 MID launcher string.

        Frame outcomes
        ──────────────
        On BLOCK  −14f  RED    — UNSAFE; backdash immediately
        On HIT    LAUNCH GREEN — opponent airborne; begin juggle combo
        On CH     LAUNCH GREEN — same launch on counter-hit
        """
        _counter_hit = dd > 0 and getattr(self, "_last_ch", False)
        _blocked     = (dd == 0 and dt == 0 and not self.opponent_attacking)

        result = dsj_df_kick_cross_eval(
            was_blocked        = _blocked,
            opponent_crouching = False,
            counter_hit        = _counter_hit,
        )

        self.logger.debug(result["label"])

        action = result["action"]

        if action == "backdash":
            # RED (−14f on block): UNSAFE — get out immediately.
            try:
                _back = "a" if self.player_on_left else "d"
                pydirectinput.keyDown(_back)
                time.sleep(0.08)
                pydirectinput.keyUp(_back)
            except Exception:
                pass

        elif action == "juggle":
            # LAUNCH: opponent is airborne — begin juggle combo.
            try:
                self.combo_manager.execute_sequence(["u", "u", "i"])
            except Exception:
                pass
        # Any other action falls through — bot’s main loop handles it

    # ────────────────────────────────────────────────────────────────
    def _module_record(self, module: str, damage_done: float, damage_taken: float):
        """Record a single use of a behavior module with its net outcome."""
        s = self._module_stats.get(module)
        if s is None:
            return
        s["uses"] += 1
        if not s["enabled"]:
            s["trial_uses"] += 1
        if damage_done > 0:
            s["benefit"] += float(damage_done)
        if damage_taken > 0:
            s["harm"] += float(damage_taken)

    def _module_enabled(self, module: str) -> bool:
        """Return True if this module is currently allowed to run."""
        s = self._module_stats.get(module)
        return s is None or s["enabled"]

    def _self_govern(self):
        """
        Autonomous module governance.
        Called every _govern_interval training_sessions.

        Decision rule:
          - If a module has been used ≥10 times since last verdict:
              harm_ratio = harm / (benefit + harm + 1e-9)
              * harm_ratio > 0.65  → disable (harmful more than 65% of the time)
              * harm_ratio < 0.30 and was disabled → re-enable permanently
          - A disabled module gets a "trial" of 10 uses every 200 sessions to
            check whether conditions have changed and it should come back.
        """
        summary = []
        for name, s in self._module_stats.items():
            new_uses = s["uses"] - s["last_verdict_uses"]
            if new_uses < 10:
                continue   # not enough data

            benefit = s["benefit"]
            harm    = s["harm"]
            hr = harm / (benefit + harm + 1e-9)

            was_enabled = s["enabled"]
            if was_enabled and hr > 0.65:
                s["enabled"] = False
                s["trial_uses"] = 0
                summary.append(f"  ❌ DISABLED  {name:20s} harm_ratio={hr:.2f}")
            elif (not was_enabled) and hr < 0.30 and s["trial_uses"] >= self._trial_uses_needed:
                s["enabled"] = True
                summary.append(f"  ✅ RE-ENABLED {name:20s} harm_ratio={hr:.2f}")
            else:
                summary.append(f"  {'ON ' if s['enabled'] else 'OFF'} {name:20s} hr={hr:.2f} "
                               f"(+{benefit:.1f} / -{harm:.1f}) uses={s['uses']}")

            # Reset period counters
            s["benefit"] = 0.0
            s["harm"]    = 0.0
            s["last_verdict_uses"] = s["uses"]
            # Allow trial runs for disabled modules every 200 sessions
            if not s["enabled"] and (s["uses"] - s["last_verdict_uses"]) % 200 == 0:
                s["trial_uses"] = 0   # reset trial counter so it gets 10 more tries

        if summary:
            print("[AUTONOMY] Module self-evaluation:")
            for line in summary:
                print(line)

        # --- Attack-level performance report ---
        print(self.combo_manager.level_stats_summary())
        # --- Attack-speed performance report ---
        print(self.combo_manager.speed_stats_summary())
        # --- Juggle combo performance report ---
        print(self.combo_manager.juggle_stats_summary())
        print(f"[JUGGLE] Avg window={self._avg_juggle_window_s:.2f}s over {len(self._juggle_window_history)} juggles")
        # --- Move-category hit-rate report ---
        print(self.combo_manager.category_stats_summary())
        print(f"[STANCE] Current stance : {self._current_stance}")
        # --- Sidestep / crouch evasion learning report ---
        print(self._sidestep_stats_summary())
        # --- Individual move performance report ---
        if self.move_list_manager._moves:
            print(self.move_list_manager.move_stats_summary())
            print(self.move_list_manager.situation_insight())
            print(self.move_list_manager.frame_guide())
        # --- Frame Advantage Brain state report ---
        print(self.frame_brain.summary())
        print(self.frame_brain.history_summary())

        # ── ML Adaptation Engine ──────────────────────────────────────────────
        # Flush pending events, then train models if enough data has accumulated.
        # The engine will print its own report when training fires.
        if CONFIG.get("ml_enabled", True):
            self.combat_log.flush()
            self.ml_engine.run(self)

        # --- Live key-score normalization (prevent inflation between shutdowns) ---
        _ks_max = max(self.combo_manager.key_scores.values(), default=1.0)
        if _ks_max > 100.0:
            for key in self.combo_manager.key_scores:
                self.combo_manager.key_scores[key] = max(
                    0.1, (self.combo_manager.key_scores[key] / _ks_max) * 10.0
                )
            print(f"[AUTONOMY] Key scores re-normalised (was max={_ks_max:.0f} → 10.0)")

    # ---------------- SUMMARY GENERATION ALGORITHMS ---------------- #

    def _take_score_snapshot(self):
        """Capture a lightweight performance snapshot every 60 seconds.

        Each snapshot records the current best combo score, total combos in
        memory, hits landed so far, and cumulative damage dealt.  Snapshots
        are kept for up to 120 minutes and power the trend-analysis in
        generate_session_summary().
        """
        now = time.time()
        if now - self._last_snapshot_time < 60.0:
            return
        self._last_snapshot_time = now
        best = max(self.combo_manager.combo_memory.values(), default=0.0)
        self._score_snapshots.append({
            "t":            round(now - self._session_start_time, 1),
            "combos":       len(self.combo_manager.combo_memory),
            "best_score":   round(best, 1),
            "hits":         self._fb_combos_hit,
            "damage_dealt": round(self._session_damage_dealt, 1),
        })
        if len(self._score_snapshots) > 120:
            self._score_snapshots.pop(0)

    def _compute_trend(self) -> str:
        """Derive a plain-English trend label from the best-score history.

        Compares the average of the latest three snapshots with the average of
        the earliest three to detect whether the bot is getting better or worse
        over the session.

        Returns one of:
          "strongly improving ↑↑" / "improving ↑" / "stable →" /
          "declining ↓"           / "strongly declining ↓↓"
        """
        if len(self._score_snapshots) < 2:
            return "not enough data yet"
        scores = [s["best_score"] for s in self._score_snapshots]
        early  = sum(scores[:min(3, len(scores))]) / min(3, len(scores))
        recent = sum(scores[-min(3, len(scores)):]) / min(3, len(scores))
        delta  = recent - early
        if   delta >  30: return "strongly improving ↑↑"
        elif delta >   8: return "improving ↑"
        elif delta >  -8: return "stable →"
        elif delta > -30: return "declining ↓"
        else:             return "strongly declining ↓↓"

    def _rank_combos(self, n: int = 5, cpp_only: bool = False, best: bool = True) -> list:
        """Return the top-N (or worst-N) combos with score and attack-level tag.

        Args:
            n:        How many combos to return.
            cpp_only: When True, restrict to Steve Fox cpp combos only.
            best:     True → highest scores first; False → lowest scores first.

        Returns:
            List of (display_str, score, level) tuples, sorted by score.
        """
        pool = []
        for seq_key, score in self.combo_manager.combo_memory.items():
            seq_str = _seq_to_str(seq_key) if isinstance(seq_key, tuple) else str(seq_key)
            if cpp_only and seq_str not in self.combo_manager._cpp_combo_keys:
                continue
            level  = self.combo_manager._cpp_combo_levels.get(seq_str, "-")
            # Build a short human-readable display of the combo
            try:
                steps  = [str(s) for s in (seq_key if isinstance(seq_key, tuple) else _str_to_seq(seq_str))]
                disp   = " → ".join(steps[:8]) + (" …" if len(steps) > 8 else "")
            except Exception:
                disp = seq_str[:60]
            pool.append((disp, round(score, 1), level))
        pool.sort(key=lambda x: x[1], reverse=best)
        return pool[:n]

    def generate_session_summary(self) -> str:
        """Generate a rich, human-readable performance summary for the current session.

        The summary covers:
          1. Session duration and rounds record
          2. Attack hit-rate and damage totals
          3. Score trend (improving / stable / declining)
          4. Top-5 Steve Fox combos with level tags
          5. Bottom-3 combos to avoid
          6. Attack-level hit-rates per opponent state
          7. Timing style winner and learned gap
          8. Module health (ON / OFF status)
          9. Overall performance grade (A–F)
         10. Actionable recommendations

        Returns the summary as a single multi-line string so it can be both
        printed to the terminal and written to analysis_summary.json.
        """
        W  = "=" * 62
        w  = "-" * 62
        lines = [W, "  TEKKEN BOT — SESSION PERFORMANCE SUMMARY", W]

        # 1. Duration & rounds
        elapsed_s  = time.time() - self._session_start_time
        elapsed_m  = elapsed_s / 60.0
        lines.append(f"  Duration      : {int(elapsed_m)}m {int(elapsed_s % 60)}s")
        lines.append(f"  Rounds won    : {self._session_rounds_won}")
        lines.append(f"  Rounds lost   : {self._session_rounds_lost}")

        # 2. Hit-rate and damage
        _att = max(1, self._fb_combos_attempted)
        _hit = self._fb_combos_hit
        hit_pct = _hit / _att * 100
        lines.append(f"  Combos tried  : {_att}  |  Hits landed: {_hit}  ({hit_pct:.1f}%)")
        lines.append(f"  Damage dealt  : {self._session_damage_dealt:.0f}")
        lines.append(f"  Damage taken  : {self._fb_damage_taken_total:.0f}")

        # 3. Score trend
        trend = self._compute_trend()
        snap_count = len(self._score_snapshots)
        lines.append(f"  Score trend   : {trend}  ({snap_count} min snapshots)")
        lines.append(w)

        # 4. Top-5 Steve Fox combos
        lines.append("  TOP-5 STEVE FOX COMBOS (by score)")
        top_cpp = self._rank_combos(n=5, cpp_only=True, best=True)
        if top_cpp:
            for rank, (disp, score, lv) in enumerate(top_cpp, 1):
                lines.append(f"   {rank}. [{lv.upper():3s}] score={score:7.1f} | {disp}")
        else:
            lines.append("   (no Steve Fox combos scored yet)")
        lines.append(w)

        # 5. Bottom-3 combos to avoid
        lines.append("  COMBOS TO AVOID (lowest scoring)")
        worst = self._rank_combos(n=3, cpp_only=False, best=False)
        if worst:
            for disp, score, lv in worst:
                lv_tag = f"[{lv.upper():3s}]" if lv != "-" else "     "
                lines.append(f"   {lv_tag} score={score:7.1f} | {disp}")
        else:
            lines.append("   (not enough data)")
        lines.append(w)

        # 6. Level hit-rates — reuse existing algorithm
        lines.append(self.combo_manager.level_stats_summary())
        # 6b. Speed hit-rates
        lines.append(self.combo_manager.speed_stats_summary())
        # 6c. Juggle combo hit-rates
        lines.append(self.combo_manager.juggle_stats_summary())
        lines.append(
            f"[JUGGLE] Avg window={self._avg_juggle_window_s:.2f}s "
            f"over {len(self._juggle_window_history)} recorded juggles"
        )
        # 6d. Move-category hit-rates
        lines.append(self.combo_manager.category_stats_summary())
        lines.append(f"[STANCE] Last known stance : {self._current_stance}")
        # 6e. Sidestep / crouch evasion learning
        lines.append(self._sidestep_stats_summary())
        # 6f. Individual move analysis
        if self.move_list_manager._moves:
            lines.append(self.move_list_manager.move_stats_summary())
            lines.append(self.move_list_manager.situation_insight())
            lines.append(self.move_list_manager.frame_guide())
        # 6f2. Frame Advantage Brain history
        lines.append(self.frame_brain.summary())
        lines.append(self.frame_brain.history_summary())
        # 6g. ML Adaptation Engine last report
        if CONFIG.get("ml_enabled", True) and self.ml_engine._last_report:
            lines.append(self.ml_engine._last_report)
        lines.append(w)

        # 7. Timing style winner
        ts = self.combo_manager.timing_style_stats
        _best_style = max(ts, key=lambda s: ts[s][0] / max(1, ts[s][1]))
        _best_rate  = ts[_best_style][0] / max(1, ts[_best_style][1]) * 100
        learned_ms  = round(self.combo_manager.learned_gap_s * 1000, 1)
        lines.append(f"  TIMING  best style : {_best_style} ({_best_rate:.0f}% hit-rate)")
        lines.append(f"          learned gap: {learned_ms} ms")
        for style, (hits, att) in ts.items():
            r = hits / max(1, att) * 100
            lines.append(f"            {style:12s}: {hits}/{att} attempts  ({r:.0f}%)")
        lines.append(w)

        # 8. Module health snapshot
        lines.append("  MODULE STATUS")
        for name, s in self._module_stats.items():
            total = s["benefit"] + s["harm"] + 1e-9
            hr    = s["harm"] / total
            status = "ON " if s["enabled"] else "OFF"
            lines.append(f"   {status} {name:22s}  uses={s['uses']:4d}  harm_ratio={hr:.2f}")
        lines.append(w)

        # 9. Overall grade (based on hit-rate and trend)
        if   hit_pct >= 60 and "improv" in trend: grade = "A  (excellent — hitting well & improving)"
        elif hit_pct >= 45:                        grade = "B  (good)"
        elif hit_pct >= 30:                        grade = "C  (average — consider adjusting timing)"
        elif hit_pct >= 15:                        grade = "D  (weak — bot needs more practice)"
        else:                                      grade = "F  (poor — check level/timing settings)"
        lines.append(f"  OVERALL GRADE : {grade}")
        lines.append(w)

        # 10. Recommendations
        lines.append("  RECOMMENDATIONS")
        best_lv_per_state = {}
        for opp_state in ("airborne", "punishable", "neutral"):
            best_lv_per_state[opp_state] = self.combo_manager.get_best_level_for_state(opp_state)
        lines.append(f"   • vs airborne  → use {best_lv_per_state['airborne'].upper()} combos")
        lines.append(f"   • vs punishable→ use {best_lv_per_state['punishable'].upper()} combos")
        lines.append(f"   • vs neutral   → use {best_lv_per_state['neutral'].upper()} combos")
        opp_stats = self.opponent_memory.get_learning_progress()
        lines.append(f"   • Exploit weakest opponent distance : {opp_stats.get('weakest_distance', '?')}")
        lines.append(f"   • Beware most dangerous distance   : {opp_stats.get('most_dangerous_distance', '?')}")
        lines.append(f"   • Opponent aggression pattern      : {opp_stats.get('aggression_pattern', '?')}")
        if top_cpp:
            lines.append(f"   • Keep spamming top combo: {top_cpp[0][0]}")
        lines.append(W)
        return "\n".join(lines)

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
             if _seq_to_str(seq) in self.combo_manager.combo_memory
             and self.combo_manager.combo_memory[_seq_to_str(seq)] > 2),
            maxlen=100
        )
        self.logger.debug(f"  Best combos validated: {before_best} → {len(self.combo_manager.best_combos)}")

        # --- 3. Normalize key scores (relative normalization — rescale to max=10.0) ---
        # Prevents centuries of soft-decay being needed after score inflation.
        _ks_max = max(self.combo_manager.key_scores.values(), default=1.0)
        if _ks_max > 20.0:  # only rescale when meaningfully inflated
            for key in self.combo_manager.key_scores:
                self.combo_manager.key_scores[key] = max(
                    0.1, (self.combo_manager.key_scores[key] / _ks_max) * 10.0
                )
        else:
            for key in self.combo_manager.key_scores:
                self.combo_manager.key_scores[key] = max(0.1, self.combo_manager.key_scores[key] * 0.9 + 0.1)

        # --- 4. Normalize movement scores (relative normalization — rescale to max=10.0) ---
        _ms_max = max(self.movement_scores.values(), default=1.0)
        if _ms_max > 20.0:
            for key in self.movement_scores:
                self.movement_scores[key] = max(
                    0.1, (self.movement_scores[key] / _ms_max) * 10.0
                )
        else:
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

        # --- 7a. Save DQN weights ---
        self.dqn.save(self._dqn_weights_path)
        self.logger.debug("  DQN weights saved → dqn_weights.pt")

        # --- 7. Print final optimization summary ---
        # Generate and print the rich session summary first
        _session_report = self.generate_session_summary()
        print(_session_report)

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
            "module_stats": {
                name: {
                    "benefit": s["benefit"],
                    "harm":    s["harm"],
                    "uses":    s["uses"],
                    "enabled": s["enabled"],
                    "trial_uses": s["trial_uses"],
                    "last_verdict_uses": s["last_verdict_uses"],
                }
                for name, s in self._module_stats.items()
            },
            "timing_stats": self.combo_manager.timing_style_stats,
            "learned_gap_s": self.combo_manager.learned_gap_s,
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

        # --- 9. Populate analysis_summary.json with real top combos ---
        try:
            _top_combos = sorted(
                self.combo_manager.combo_memory.items(), key=lambda x: -x[1]
            )[:10]
            _top_cpp_ranked = self._rank_combos(n=5, cpp_only=True, best=True)
            _score_trend    = self._compute_trend()
            _elapsed_s      = time.time() - self._session_start_time
            _att = max(1, self._fb_combos_attempted)
            _summary = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "session_duration_s": round(_elapsed_s, 1),
                "rounds_won": self._session_rounds_won,
                "rounds_lost": self._session_rounds_lost,
                "combos_attempted": _att,
                "combos_hit": self._fb_combos_hit,
                "hit_rate_pct": round(self._fb_combos_hit / _att * 100, 1),
                "damage_dealt": round(self._session_damage_dealt, 1),
                "damage_taken": round(self._fb_damage_taken_total, 1),
                "score_trend": _score_trend,
                "score_snapshots": self._score_snapshots,
                "top_combos": [
                    {"sequence": list(_seq_to_str(seq)), "score": round(score, 2)}
                    for seq, score in _top_combos
                ],
                "top_steve_fox_combos": [
                    {"display": disp, "score": score, "level": lv}
                    for disp, score, lv in _top_cpp_ranked
                ],
                "level_stats": self.combo_manager.level_stats_summary(),
                "best_attack_key": best_attack_key,
                "best_move_key": best_move_key,
                "total_combos_learned": len(self.combo_manager.combo_memory),
                "discovery_points": round(self.combo_manager.total_combo_discovery_points, 1),
                "session_report": _session_report,
                "move_analysis": self.move_list_manager.move_stats_summary(),
                "recommendations": [
                    f"Best key: {best_attack_key}",
                    f"Exploit weakest distance: {opp_stats.get('weakest_distance', '?')}",
                    f"Opponent pattern: {opp_stats.get('aggression_pattern', '?')}",
                ],
            }
            _summary_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis_summary.json")
            with open(_summary_path, "w", encoding="utf-8") as _sf:
                json.dump(_summary, _sf, indent=2)
            self.logger.debug("  Analysis summary saved → analysis_summary.json")
        except Exception as _e:
            self.logger.debug(f"  Failed to save analysis summary: {_e}")

        # Save per-move learned stats for next session
        self.move_list_manager.save_stats()

        self.logger.debug("=" * 60)
        self.logger.debug("✅ Optimization complete.")

        # ── Persist final feedback-tuned parameters back to recording_profile.json ──
        _profile_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recording_profile.json")
        try:
            _prof_out: dict = {}
            if os.path.exists(_profile_path):
                with open(_profile_path, "r", encoding="utf-8-sig") as _pf:
                    _prof_out = json.load(_pf)
            _total = self.action_mode_scores["attack"] + self.action_mode_scores["block"]
            _prof_out["attack_probability"] = round(self.action_mode_scores["attack"] / _total, 4) if _total > 0 else 0.75
            _prof_out["low_hp_attack_skip_rate"] = CONFIG.get("low_hp_attack_skip_rate", 0.30)
            _prof_out["best_combo_threshold"] = CONFIG.get("best_combo_promote_threshold", 10.0)
            with open(_profile_path, "w", encoding="utf-8") as _pf:
                json.dump(_prof_out, _pf, indent=2)
            self.logger.debug("  Feedback params persisted → recording_profile.json")
        except Exception as _pe:
            self.logger.debug(f"  Could not save feedback params: {_pe}")

        self.logger.debug("=" * 60 + "\n")

    # ---------------- REAL-TIME FEEDBACK ALGORITHMS ---------------- #
    # These implement BehaviorAnalyzer + FeedbackGenerator logic directly
    # inside the bot so corrections happen continuously during a session,
    # not just when external scripts are run afterwards.

    def _record_feedback_event(self, is_attack, damage_done, damage_taken, opponent_was_attacking=False):
        """Accumulate per-action stats for the real-time feedback window."""
        if is_attack:
            self._fb_attacks += 1
            self._fb_combos_attempted += 1
            if damage_done > 0:
                self._fb_combos_hit += 1
        else:
            self._fb_blocks += 1
            if opponent_was_attacking and damage_taken == 0:
                self._fb_frames_defended += 1
        self._fb_damage_taken_total += float(damage_taken)

    def _apply_realtime_feedback(self, training_sessions):
        """
        BehaviorAnalyzer + FeedbackGenerator as an in-bot algorithm.

        Runs every _fb_apply_interval loop iterations.  Computes three
        metrics from accumulated stats and adjusts three CONFIG parameters:

          aggression_rate      → action_mode_scores (attack vs block balance)
          defense_efficiency   → CONFIG["low_hp_attack_skip_rate"]
          combo_success_rate   → CONFIG["best_combo_promote_threshold"]

        Also performs per-key hit-rate scoring (HumanGameRecorder logic).
        """
        total_actions = self._fb_attacks + self._fb_blocks
        if total_actions < 10:
            return   # not enough data yet

        # ── 1. Compute metrics ───────────────────────────────────────────
        aggression_rate    = self._fb_attacks / total_actions
        # combo_success_rate: 0.0 default (unknown) — not 0.70 which was treating
        # no-data as "performing well" and suppressing threshold adaptation.
        combo_success_rate = (self._fb_combos_hit / self._fb_combos_attempted
                              if self._fb_combos_attempted > 0 else 0.0)
        # defense_efficiency: successful_blocks / total_block_attempts (consistent units)
        # Old formula mixed block count + HP float → dimensionally wrong.
        total_blocks = self._fb_blocks
        defense_efficiency = (self._fb_frames_defended / total_blocks
                              if total_blocks > 0 else 0.50)

        # ── 2. Aggression rate → action_mode_scores ──────────────────────
        # Symmetric ±7% corrections to prevent gradual bias toward attack
        atk = self.action_mode_scores["attack"]
        if aggression_rate < 0.35:
            self.action_mode_scores["attack"] = min(20.0, atk * 1.07)
        elif aggression_rate > 0.75:
            self.action_mode_scores["attack"] = max(1.0, atk * 0.93)
        if CONFIG.get("aggressive_mode", False):
            self.action_mode_scores["attack"] = max(15.0, self.action_mode_scores["attack"])
            self.action_mode_scores["block"] = max(0.1, min(0.5, self.action_mode_scores.get("block", 1.0)))

        # ── 3. Defense efficiency → low_hp_attack_skip_rate ─────────────
        skip = float(CONFIG.get("low_hp_attack_skip_rate", 0.30))
        if defense_efficiency < 0.40:
            CONFIG["low_hp_attack_skip_rate"] = round(min(0.60, skip + 0.03), 3)
        elif defense_efficiency > 0.70:
            CONFIG["low_hp_attack_skip_rate"] = round(max(0.10, skip - 0.02), 3)
        if CONFIG.get("aggressive_mode", False):
            CONFIG["low_hp_attack_skip_rate"] = 0.0

        # ── 4. Combo success → best_combo_promote_threshold ─────────────
        thresh = float(CONFIG.get("best_combo_promote_threshold", 10.0))
        if combo_success_rate < 0.40:
            CONFIG["best_combo_promote_threshold"] = round(min(20.0, thresh + 1.0), 1)
        elif combo_success_rate > 0.75:
            CONFIG["best_combo_promote_threshold"] = round(max(5.0, thresh - 0.5), 1)

        # ── 5. Per-key effectiveness (HumanGameRecorder logic) ───────────
        for _k in ATTACK_KEYS:
            _attempts = sum(
                self.combo_manager.key_attempt_counts.get(d, {}).get(_k, 0)
                for d in ("close", "medium", "long")
            )
            if _attempts < 3:
                continue
            _hits = sum(
                self.combo_manager.key_hit_counts.get(d, {}).get(_k, 0)
                for d in ("close", "medium", "long")
            )
            _hit_rate = _hits / _attempts
            if _hit_rate > 0.50:
                self.combo_manager.key_scores[_k] = min(
                    10.0, self.combo_manager.key_scores.get(_k, 1.0) + 0.3)
            elif _hit_rate < 0.20:
                self.combo_manager.key_scores[_k] = max(
                    0.1, self.combo_manager.key_scores.get(_k, 1.0) - 0.15)

        print(
            f"[FEEDBACK@{training_sessions}] "
            f"aggr={aggression_rate:.2f} def={defense_efficiency:.2f} combo={combo_success_rate:.2f} "
            f"→ atk_score={self.action_mode_scores['attack']:.2f} "
            f"skip={CONFIG.get('low_hp_attack_skip_rate', 0.30):.2f} "
            f"thresh={CONFIG.get('best_combo_promote_threshold', 10.0):.1f}"
        )

        # Reset window counters
        self._fb_attacks            = 0
        self._fb_blocks             = 0
        self._fb_combos_attempted   = 0
        self._fb_combos_hit         = 0
        self._fb_damage_taken_total = 0.0
        self._fb_frames_defended    = 0
        self._fb_last_apply_session = training_sessions

        # ── DQN training pass (runs in this thread, non-blocking) ────────
        # Uses the full CombatEventLog history to build (s,a,r,s') transitions
        # and runs one mini-batch gradient step on the Q-network.
        if CONFIG.get("ml_enabled", True):
            self.dqn.train_from_log(self.combat_log)

        # Discreet variety monitor: if recent attacks are too repetitive,
        # temporarily raise directional key usage to diversify pressure strings.
        self._monitor_attack_variety_discreet(training_sessions)

    def _monitor_attack_variety_discreet(self, training_sessions):
        """Silently monitor attack variety and adapt directional usage.

        When attack signatures repeat too often, enable a temporary directional
        boost (a/d/s/w, tap/hold forms) to increase move-path variety.
        """
        hist = list(self._attack_signature_history)
        if len(hist) < 12:
            return

        _counts = collections.Counter(hist)
        _total = len(hist)
        _unique_ratio = len(_counts) / max(1, _total)
        _dominant_ratio = max(_counts.values()) / max(1, _total)

        _low_variety = (_unique_ratio < 0.35) or (_dominant_ratio > 0.45)
        _recovered = (_unique_ratio > 0.55) and (_dominant_ratio < 0.30)

        if _low_variety:
            self._variety_direction_boost_active = True
            self._variety_direction_boost_until = max(
                self._variety_direction_boost_until,
                training_sessions + 180,
            )
            ks = self.combo_manager.key_scores
            for _dir in ("a", "d", "s", "w"):
                _base = max(0.8, ks.get(_dir, 0.8))
                ks[_dir] = min(2.0, _base * 1.12)

        if self._variety_direction_boost_active:
            if training_sessions >= self._variety_direction_boost_until or _recovered:
                self._variety_direction_boost_active = False

    def _reload_recording_profile(self):
        """
        Hot-reload recording_profile.json while the bot is running.

        analyze_recording.py writes this file after each recording session.
        Instead of requiring a bot restart the bot checks every
        _fb_reload_interval seconds and re-applies updated key weights,
        timing, rapid-chain patterns, and feedback parameters automatically.
        """
        try:
            _profile_summary = apply_recording_profile_from_file(
                self.bot_dir,
                CONFIG,
                self.combo_manager,
                self.action_mode_scores,
                RAPID_CHAIN_PATTERNS,
                _normalize_input_unit,
                _seq_to_str,
                max_patterns=15,
                key_weight_mode="blend",
                blend_factor=0.15,
            )
            self._fb_last_reload_time = time.time()
            # Rebuild transition table with any newly merged combos
            self.combo_manager._rebuild_transition_table()
            print(f"[PROFILE RELOAD] recording_profile.json re-applied live: "
                  f"gap={_profile_summary['gap_ms']}ms "
                  f"| patterns={_profile_summary['patterns']} "
                  f"| best_combos={len(self.combo_manager.best_combos)}"
                  f"| transitions={len(self.combo_manager.transition_table)}")
        except FileNotFoundError:
            return
        except Exception as _reload_err:
            self.logger.debug(f"[PROFILE RELOAD] Failed: {_reload_err}")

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
        # Cutscene / intermission detection: track when HP last changed
        _last_hp_change_time = time.time()
        _prev_hp_snapshot = (100, 100)  # (player_hp, enemy_hp)

        # ESC stop: pure polling with edge detection, no hooks
        _grace_end = time.time() + 5.0
        _esc_prev = True  # treat as held at start so first release doesn't trigger
        _q_prev = True

        while self.bot_running:
            _q_now = is_hotkey_pressed("q")
            if _q_now and not _q_prev:
                print("[Bot] Q pressed - stopping.")
                self.bot_running = False
                _q_prev = _q_now
                break
            _q_prev = _q_now

            _esc_now = is_escape_pressed()
            if time.time() >= _grace_end and _esc_now and not _esc_prev:
                print("[Bot] ESC pressed \u2014 stopping.")
                self.bot_running = False
                _esc_prev = _esc_now
                break
            _esc_prev = _esc_now

            if not self.is_tekken_active():
                # Try to auto-focus Tekken if it's open but not the active window
                try:
                    _wins = gw.getWindowsWithTitle(CONFIG["tekken_window_title"].strip())
                    if not _wins:
                        # Also try partial match (handles trailing spaces in title)
                        _wins = [w for w in gw.getAllWindows()
                                 if CONFIG["tekken_window_title"].strip() in w.title.strip()]
                    if _wins:
                        _wins[0].activate()
                        time.sleep(0.4)
                        continue  # recheck active status
                except Exception:
                    pass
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
            if player is not None:
                self.last_player_pos = player
                # Track which side of the screen the bot is on so move_list
                # lookups are always normalised to left-side notation.
                if opponent is not None:
                    self.player_on_left = player[0] < opponent[0]
                    # Sync direction mirror flag to combo_manager so execute_sequence
                    # automatically translates a↔d when the bot is on the right side.
                    self.combo_manager.player_on_left = self.player_on_left

            # Still update health tracking regardless of position detection
            damage_done, damage_taken = self.health_bar.get_deltas(frame)

            # ── CUTSCENE / INTERMISSION DETECTION ──
            # Disabled in training mode: opponent stands still so HP never changes,
            # which would falsely trigger the "frozen HP = cutscene" check.
            _cur_hp = (self.health_bar.player_health, self.health_bar.opponent_health)
            if _cur_hp != _prev_hp_snapshot:
                _last_hp_change_time = time.time()
                _prev_hp_snapshot = _cur_hp
            _hp_frozen_secs = time.time() - _last_hp_change_time
            _both_full = (_cur_hp[0] >= 99 and _cur_hp[1] >= 99)
            _in_cutscene = (not CONFIG.get("training_mode", False)) and (
                (_both_full and _hp_frozen_secs > 2.0) or (_hp_frozen_secs > 5.0)
            )
            if _in_cutscene:
                prev_frame = frame
                self.last_frame = frame
                time.sleep(0.1)
                continue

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
                # ── ROUND TRANSITION: reset per-round diversity state ──
                _round_over_now = self.is_round_won() or self.is_match_lost()

                # --- Hybrid Mode Decision ---
                # Use frame_brain to estimate frame advantage (if available)
                frame_advantage = 0
                if hasattr(self, "frame_brain") and hasattr(self.frame_brain, "get_frame_advantage"):
                    try:
                        frame_advantage = self.frame_brain.get_frame_advantage()
                    except Exception:
                        frame_advantage = 0
                health_low = self.health_bar.is_low()
                # Ensure opponent_attacking is always defined
                if 'opponent_attacking' not in locals():
                    opponent_attacking = False
                mode = self.decide_hybrid_action(opponent_attacking, frame_advantage, health_low)

                if mode == "defense":
                    # Defensive logic: movement, block, sidestep, crouch
                    # Example: prefer movement/evade, block if needed
                    move_key, move_mode = self.choose_movement()
                    if move_mode == "hold":
                        self.hold_key(move_key, 0.2)
                    else:
                        self.tap_key(move_key, 0.08)
                    # If opponent is attacking and close, block
                    if opponent_attacking and self.get_distance(player, opponent) < CONFIG["kick_distance"]:
                        self.hold_key("s", 0.25)  # Hold back to block
                    # Occasionally sidestep or crouch
                    if random.random() < 0.2:
                        self.tap_key(random.choice(["w", "s"]), 0.08)
                    if random.random() < 0.1:
                        self.hold_key("s", 0.3)  # Crouch
                else:
                    # Offensive logic: execute full combos, pressure
                    if hasattr(self, "combo_manager") and hasattr(self.combo_manager, "generate_sequence"):
                        seq = self.combo_manager.generate_sequence()
                        if seq:
                            for step in seq:
                                if isinstance(step, str):
                                    self.tap_key(step, 0.07)
                                elif isinstance(step, (tuple, list)):
                                    for k in step:
                                        self.tap_key(k, 0.07)
                                elif isinstance(step, dict) and "hold_group" in step:
                                    for k in step["hold_group"]:
                                        self.hold_key(k, 0.1)
                    # Add pressure: move forward after combo
                    if random.random() < 0.5:
                        self.tap_key("d", 0.08)
                # End hybrid mode block
                if _round_over_now and not self._prev_round_over:
                    _cleared = len(self._round_used_combos)
                    self._round_used_combos.clear()
                    self._rage_art_used_this_round = False
                    self.opponent_knockdown = False
                    # Track round result for session summary
                    if self.is_round_won():
                        self._session_rounds_won += 1
                    elif self.is_match_lost():
                        self._session_rounds_lost += 1
                    print(f"[ROUND] New round – diversity reset ({_cleared} unique combos cleared)")
                self._prev_round_over = _round_over_now

                # ── KNOCKDOWN DETECTION ──
                # Heuristic: opponent y-position is unusually high in screen coords
                # (frame height ~450px — knocked-down opponents appear in the lower 60%)
                # and they are not attacking. We also require the last action dealt damage.
                _frame_h = CONFIG["monitor"].get("height", 450)
                _opp_y_threshold = _frame_h * 0.65
                _opp_y = opponent[1] if opponent is not None else 0
                _opp_knocked = (
                    _opp_y > _opp_y_threshold
                    and not self.opponent_attacking
                    and damage_done > 0
                )
                if _opp_knocked and not self.opponent_knockdown:
                    self.opponent_knockdown = True
                    self._knockdown_start_time = time.time()
                    self.logger.debug("[KNOCKDOWN] Opponent down — running in")
                elif self.opponent_knockdown and (self.opponent_attacking or _opp_y < _opp_y_threshold * 0.9):
                    # Opponent stood back up
                    self.opponent_knockdown = False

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

                # Shared runtime contract sync for all collaborating modules.
                self.shared_state.sync_from_bot(
                    self,
                    distance_type=dtype,
                    distance_px=dist,
                    opponent_attacking=opponent_attacking,
                    attack_intensity=attack_intensity,
                    player_pos=player,
                    opponent_pos=opponent,
                )

                # ── OPPONENT RAGE ART CUTSCENE DETECTION (per-frame) ──
                # While opponent is in rage (HP ≤ 33), check every frame for the cinematic
                # dark-screen signature. A freshly-detected cutscene arms the block flag so
                # do_attack() holds back for the entire Rage Art duration.
                if (not self._opp_rage_art_cutscene_active
                        and self.health_bar.opponent_health <= 33
                        and self.detect_rage_art_cutscene(frame)):
                    self._opp_rage_art_cutscene_active = True
                    self._opp_rage_art_cutscene_start  = time.time()
                    self.logger.debug(
                        f"[RAGE ART CUTSCENE] Detected! opp_hp={self.health_bar.opponent_health}"
                    )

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

                    # ── ML event logging (opponent attack) ───────────────────
                    if CONFIG.get("ml_enabled", True):
                        self.combat_log.log_opp_attack(
                            distance      = dtype or "unknown",
                            opp_intensity = attack_intensity,
                            player_hp     = self.health_bar.player_health,
                            opp_hp        = self.health_bar.opponent_health,
                            damage_taken  = damage_taken,
                        )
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
                        # Record how long this juggle window lasted and update rolling average
                        _window_s = time.time() - self.airborne_start_time
                        self._juggle_window_history.append(_window_s)
                        self._avg_juggle_window_s = (
                            sum(self._juggle_window_history) / len(self._juggle_window_history)
                        )
                        self.opponent_airborne = False
                        self.airborne_hit_count = 0
                        self.airborne_start_time = 0.0
                        # ── JUGGLE COMBO ABORT ON LANDING ────────────────────────────
                        # The opponent's feet just hit the ground — any combo that was
                        # started as a juggle (airborne-dependent) is now invalid.
                        # Cancel it here so do_attack() starts fresh next iteration.
                        if self._is_juggle_combo and self.combo_active:
                            self.combo_active   = False
                            self.combo_step     = 0
                            self.current_combo  = []
                            self._is_juggle_combo = False
                            self.logger.debug("[JUGGLE] Opponent landed — juggle combo forcibly terminated")
                        # ── OKIZEME WINDOW ───────────────────────────────────────────
                        # Opponent has limited recovery frames when they hit the ground
                        # from a juggle — arm the free-attack window for the next loop.
                        self._juggle_land_recovery_end = time.time() + self._JUGGLE_RECOVERY_S
                        self.logger.debug(
                            f"[JUGGLE] Opponent landed. "
                            f"window={_window_s:.2f}s | avg={self._avg_juggle_window_s:.2f}s | "
                            f"okizeme_end=+{self._JUGGLE_RECOVERY_S:.2f}s"
                        )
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
                # (skipped in training mode — bot always fights)
                if self.menu_active and not CONFIG.get("training_mode", False):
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

                # ── PATIENCE / AGGRESSION ──
                if CONFIG.get("training_mode", False):
                    # Training: always attack proactively — no patience suppression.
                    proactive_attack_mode = True
                else:
                    # Normal: emulate recorded player patience (68.6% idle, 16.7% attacking).
                    # Patience adapts: lower attack score → more patient (higher threshold)
                    # This makes the bot more aggressive when attacks are working and
                    # more conservative when they are not — learned, not hardcoded.
                    _atk_score = self.action_mode_scores.get("attack", 5.0)
                    _blk_score = self.action_mode_scores.get("block", 5.0)
                    _total_score = _atk_score + _blk_score
                    # threshold = 0 means always attack; 1 means never attack
                    _patience_threshold = max(0.10, min(0.80,
                        1.0 - (_atk_score / _total_score)
                    )) if _total_score > 0 else 0.40
                    if proactive_attack_mode and random.random() > _patience_threshold:
                        proactive_attack_mode = False   # idle this frame — wait for an opening

                    # ── Frame Brain patience override ─────────────────────────
                    # RED (unsafe): never commit to an attack from frame disadvantage.
                    # GREEN (advantage): lower the patience threshold — press the advantage.
                    if proactive_attack_mode and self.frame_brain.current_color == "red":
                        proactive_attack_mode = False  # unsafe: must not attack
                    elif proactive_attack_mode and self.frame_brain.current_color == "green":
                        _patience_threshold = max(0.05, _patience_threshold * 0.6)  # more aggressive

                # ── DQN action guidance ───────────────────────────────────────
                # Ask the Q-network what high-level action it recommends.
                # The DQN returns None until it has been trained, so it starts
                # silently and takes over gradually as the replay buffer grows.
                #   ACT_ATTACK  (0) → reinforce proactive_attack_mode = True
                #   ACT_DEFEND  (1) → reinforce proactive_attack_mode = False
                #   ACT_COUNTER (2) → only override when a counter window is open
                _dqn_state = TekkenDQN.build_state(
                    dtype,
                    self.health_bar.player_health,
                    self.health_bar.opponent_health,
                    opponent_attacking,
                    self.get_risk_level(),
                    wall_cornered=(wall_state == "player_cornered"),
                    frame_color=self.frame_brain.current_color,
                )
                _dqn_suggestion = self.dqn.suggest_action(_dqn_state)

                if _dqn_suggestion == TekkenDQN.ACT_ATTACK:
                    # Network is confident: press the attack
                    if not opponent_attacking and self.frame_brain.current_color != "red":
                        proactive_attack_mode = True
                elif _dqn_suggestion == TekkenDQN.ACT_DEFEND:
                    # Network recommends backing off this frame
                    proactive_attack_mode = False
                elif (_dqn_suggestion == TekkenDQN.ACT_COUNTER
                        and self.pending_counter_defense is not None):
                    # Network recommends counter — only act if a counter window is already open
                    proactive_attack_mode = False   # let the counter logic below fire

                # Record transition for next training batch
                _dqn_action_taken = (
                    TekkenDQN.ACT_ATTACK if proactive_attack_mode
                    else (TekkenDQN.ACT_COUNTER if self.pending_counter_defense is not None
                          else TekkenDQN.ACT_DEFEND)
                )
                if self._dqn_last_state is not None:
                    _dqn_reward = damage_done - damage_taken * 1.5
                    self.dqn.record_transition(
                        self._dqn_last_state,
                        self._dqn_last_action,
                        _dqn_reward,
                        _dqn_state,
                    )
                self._dqn_last_state  = _dqn_state
                self._dqn_last_action = _dqn_action_taken

                # ── PLAYER-STYLE CLOSE-RANGE PREFERENCE ──
                # Player lands 80% of attacks at 76-100% HP from close range.
                # If we are at long range and it's not a counter situation, step in first.
                if (proactive_attack_mode and dtype == "long"
                        and self.pending_counter_defense is None
                        and not opponent_attacking):
                    # Move toward opponent instead of attacking from long range
                    _dir_keys = self.get_direction_keys(player, opponent)
                    if _dir_keys:
                        self.safe_key_press(_dir_keys[0], duration=0.05)
                    proactive_attack_mode = False   # don't attack yet — close the gap first

                # Distance probe: skip in fast mode to reduce latency
                if (not CONFIG.get("fast_mode", True)
                    and CONFIG.get("probe_distance_enabled", True)
                        and not opponent_attacking
                        and self.pending_counter_defense is None
                        and random.random() < 0.15):
                    self.probe_distance(player, opponent, opponent_attacking, dtype)

        # ── KNOCKDOWN DASH-IN ──
                # Opponent is on the floor — run in to keep pressure.
                # Only do this when not at close range already (avoids bumping)
                if (self.opponent_knockdown and dtype != "close"
                        and not opponent_attacking
                        and self._module_enabled("knockdown_run")):
                    _toward_key = self.get_direction_keys(player, opponent)[0] if self.get_direction_keys(player, opponent) else "d"
                    pydirectinput.keyDown(_toward_key)
                    time.sleep(0.18)
                    pydirectinput.keyUp(_toward_key)
                    self._module_record("knockdown_run", damage_done, damage_taken)
                    continue

                # Counter-attack window: fire fastest learned counter right after defense clears
                if lighted_attack_ready and self._module_enabled("lighted_attack"):
                    counter_distance = self.pending_counter_distance or dtype
                    self.execute_counter_attack(counter_distance, self.pending_counter_defense)
                    self._module_record("lighted_attack", damage_done, damage_taken)
                    self.logger.debug(
                        f"💡 LIGHTED ATTACK: defended successfully | enemy exposed | dist={counter_distance}"
                    )
                    self.pending_counter_defense = None
                    self.pending_counter_distance = None
                elif (self.pending_counter_defense is not None
                        and not opponent_attacking
                        and wall_state != "player_cornered"
                    and counter_wait_ready
                        and counter_age <= self.counter_window
                        and self._module_enabled("counter_attack")):
                    self.execute_counter_attack(self.pending_counter_distance, self.pending_counter_defense)
                    self._module_record("counter_attack", damage_done, damage_taken)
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
                        and random.random() < corner_profile["pressure_chance"]
                        and self._module_enabled("corner_pressure")):
                    sequence = self.generate_corner_pressure_sequence(dtype)
                    exec_time = self.combo_manager.execute_sequence(sequence)
                    if self.combo_manager.detect_hit(frame, prev_frame, opponent):
                        damage_done += 1
                    airborne_multiplier = 1.0
                    if self.opponent_airborne and damage_done > 0:
                        self.airborne_hit_count += 1
                        airborne_multiplier = self.calculate_airborne_multiplier()
                    match_lost = self.is_match_lost()
                    round_won = self.is_round_won()
                    self._module_record("corner_pressure", damage_done, damage_taken)
                    self.combo_manager.update_sequence(sequence, damage_done, damage_taken, exec_time, round_won, match_lost, airborne_multiplier, hits_landed=1 if damage_done > 0 else 0)
                    self.logger.debug(
                        f"🏙️ CORNER PRESS: {'-'.join(sequence)} | enemy=cornered | dist={dtype}"
                        f" | aggr={corner_profile['aggression']:.2f}"
                    )
                # ── OPPONENT RAGE ART CUTSCENE BLOCK ──
                # When the opponent’s Rage Art cinematic dark-screen is detected (opponent in rage),
                # immediately hold the back/block direction for the full cutscene + hit window.
                # Rage Art is easy to recognise: the game plays a cutscene before the move lands.
                # This branch runs BEFORE any offensive decision so it takes complete priority.
                if self._opp_rage_art_cutscene_active:
                    _cs_elapsed = time.time() - self._opp_rage_art_cutscene_start
                    if _cs_elapsed < self._OPP_RAGE_ART_CUTSCENE_HOLD_S:
                        _blk = _normalize_input_unit(
                            self.get_direction_keys(player, opponent)[1] if player and opponent else "a"
                        )
                        pydirectinput.keyDown(_blk)
                        time.sleep(0.08)
                        pydirectinput.keyUp(_blk)
                        self.logger.debug(
                            "[RAGE ART CUTSCENE] Blocking "
                            f"(t={_cs_elapsed:.2f}/{self._OPP_RAGE_ART_CUTSCENE_HOLD_S}s)"
                        )
                    else:
                        self._opp_rage_art_cutscene_active = False
                        self.logger.debug("[RAGE ART CUTSCENE] Block window ended — resuming")
                # ── RAGE ART: bot fires rage art when HP is in the rage window (1/4 → 1/3) ──
                # Steve rage art is used once per round when HP is in the rage window.
                # Requested use window: 25 % ≤ HP ≤ 35 %.
                # Two triggers:
                #   Reversal — HP in range AND opponent is attacking → armor through their hit.
                #   Punish   — HP in range AND opponent is exposed  → punish the whiff.
                # Never fire while enemy is also in rage (their HP ≤ 33) to avoid a clash.
                elif (
                    not self._rage_art_used_this_round
                    and 25 <= self.health_bar.player_health <= 35
                    and opponent_attacking
                    and self.health_bar.opponent_health > 33
                ):
                    self.use_rage_art()
                    self._module_record("rage_art", damage_done, damage_taken)
                elif (
                    not self._rage_art_used_this_round
                    and 25 <= self.health_bar.player_health <= 35
                    and opponent_exposed
                    and self.health_bar.opponent_health > 33
                ):
                    self.use_rage_art()
                    self._module_record("rage_art", damage_done, damage_taken)
                # ── ENEMY RAGE DEFENSE ──
                # Enemy enters Tekken 8 rage below ~30% HP.
                # Rage art detection: if enemy HP ≤ 30 and a burst of damage_taken spikes
                # (big attack landed) we flag it as rage art start and evade for 1.8s.
                # During the evasion window: back away and do NOT attack.
                # High-intensity attack from a rage-active enemy → block by holding back.
                # Low-activity from rage-active enemy at range → backdash to create safe space.
                # When enemy rage art is blocked (opponent_exposed, no damage) the existing
                # counter-attack system fires the punish automatically.
                elif (
                    self.health_bar.opponent_health <= 30
                    and damage_taken >= 8
                    and opponent_attacking
                ):
                    # Detected likely opponent rage art — start evasion window
                    self._opp_rage_art_time = time.time()
                    _evade_key = _normalize_input_unit(
                        self.get_direction_keys(player, opponent)[1] if player and opponent else "a"
                    )
                    pydirectinput.keyDown(_evade_key)
                    time.sleep(0.35)
                    pydirectinput.keyUp(_evade_key)
                    self._module_record("rage_defense", damage_done, damage_taken)
                    self.logger.debug(
                        f"[RAGE ART EVADE] Detected opp rage art burst (dmg_taken={damage_taken}) — evading"
                    )
                elif (time.time() - self._opp_rage_art_time) < self._OPP_RAGE_ART_EVADE_S:
                    # Still inside the post-rage-art evasion window — keep distance, no attack
                    _evade_key = _normalize_input_unit(
                        self.get_direction_keys(player, opponent)[1] if player and opponent else "a"
                    )
                    pydirectinput.keyDown(_evade_key)
                    time.sleep(0.12)
                    pydirectinput.keyUp(_evade_key)
                    self.logger.debug(
                        f"[RAGE ART EVADE] Holding distance "
                        f"(t_since={time.time() - self._opp_rage_art_time:.2f}s)"
                    )
                elif (
                    0 < self.health_bar.opponent_health <= 30
                    and opponent_attacking
                    and attack_intensity > 50
                    and self._module_enabled("rage_defense")
                ):
                    _ra_def_key = _normalize_input_unit("a")
                    pydirectinput.keyDown(_ra_def_key)
                    time.sleep(0.30)
                    pydirectinput.keyUp(_ra_def_key)
                    self._module_record("rage_defense", damage_done, damage_taken)
                    self.logger.debug(
                        f"[RAGE DEFENSE] Hold-back block "
                        f"(opp_hp={self.health_bar.opponent_health}, intensity={attack_intensity})"
                    )
                elif (
                    0 < self.health_bar.opponent_health <= 30
                    and not opponent_attacking
                    and dtype in ("medium", "long")
                    and self._module_enabled("rage_defense")
                ):
                    # Backdash ×2 to maintain safe distance against rage threat
                    _bd_key = _normalize_input_unit("a")
                    for _ in range(2):
                        pydirectinput.keyDown(_bd_key)
                        time.sleep(0.07)
                        pydirectinput.keyUp(_bd_key)
                        time.sleep(0.04)
                    self.logger.debug(
                        f"[RAGE DEFENSE] Double backdash (opp_hp={self.health_bar.opponent_health})"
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
                    # ── ML event logging (defense) ────────────────────────────────
                    if CONFIG.get("ml_enabled", True):
                        self.combat_log.log_defense(
                            action            = action,
                            distance          = dtype or "unknown",
                            opp_intensity     = getattr(self, "last_attack_intensity", 0),
                            player_hp         = self.health_bar.player_health,
                            opp_hp            = self.health_bar.opponent_health,
                            damage_done       = damage_done,
                            damage_taken      = damage_taken,
                            opponent_attacking= opponent_attacking,
                        )
                    # Record block/defense event for real-time feedback algorithm
                    _is_defense = action in ("duck_toward", "duck_block", "move_away")
                    self._record_feedback_event(
                        is_attack=False,
                        damage_done=damage_done,
                        damage_taken=damage_taken,
                        opponent_was_attacking=opponent_attacking and _is_defense,
                    )
                    self.logger.debug(
                        f"action=move:{action} | dist={dist} | pressure={opponent_pressure} "
                        f"| reward={damage_done - damage_taken} | dx={dx}"
                        + (f" | wall={wall_state}" if wall_state else "")
                    )
                else:
                    # ── JUGGLE LANDING OKIZEME ───────────────────────────────────────
                    # The opponent just landed from a juggle — they have limited recovery
                    # frames right now. Attack immediately without the normal distance /
                    # pressure checks.  This window is very short (~0.4 s) so it fires
                    # at most once per juggle and then the normal logic resumes.
                    if time.time() < self._juggle_land_recovery_end:
                        _oki_seq = self.generate_adaptive_sequence(dtype, False)
                        _oki_seq = _oki_seq[:3]   # keep it tight — opponent is recovering fast
                        self.combo_manager.execute_sequence(_oki_seq)
                        _oki_dd, _oki_dt = self.health_bar.get_deltas(frame)
                        self.combo_manager.update_sequence(
                            _oki_seq, _oki_dd, _oki_dt,
                            self.combo_manager.learned_gap_s * len(_oki_seq),
                            self.is_round_won(), self.is_match_lost(),
                        )
                        self._juggle_land_recovery_end = 0.0   # consume window once used
                        damage_done += _oki_dd
                        damage_taken += _oki_dt
                        self.logger.debug(
                            f"[OKIZEME] Post-juggle attack fired: {_oki_seq} | dd={_oki_dd}"
                        )
                    # Simultaneous J+U throw: ~30% chance at close range vs passive/retreating opponent
                    ju_conditions = (
                        CONFIG.get("simultaneous_ju_enabled", True)
                        and dtype == "close"
                        and not opponent_attacking
                        and not opponent_pressure
                        and dx > 0
                        and random.random() < 0.30
                        and time.time() - self.last_ju_time > 1.5
                        and self._module_enabled("simultaneous_ju")
                    )
                    if ju_conditions:
                        self.execute_simultaneous_ju()
                        ju_hits = 2 if damage_done > 0 else 0
                        self._module_record("simultaneous_ju", damage_done, damage_taken)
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
                            # Tag as juggle if opponent is currently airborne when the combo starts
                            self._is_juggle_combo = self.opponent_airborne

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

                    # ── Real-time feedback: apply BehaviorAnalyzer + FeedbackGenerator ──
                    # Run every _fb_apply_interval sessions so parameters adapt live.
                    if (training_sessions - self._fb_last_apply_session) >= self._fb_apply_interval:
                        self._apply_realtime_feedback(training_sessions)

                    # ── Autonomous self-governance: disable/re-enable modules by performance ──
                    if training_sessions % self._govern_interval == 0:
                        self._self_govern()

                    # ── Profile hot-reload: pick up new analyze_recording.py output ──
                    # Check every _fb_reload_interval seconds (default 5 min).
                    if (time.time() - self._fb_last_reload_time) >= self._fb_reload_interval:
                        self._reload_recording_profile()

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

        # Flush any remaining events before shutdown
        if CONFIG.get("ml_enabled", True):
            self.combat_log.flush()
        self.shutdown_review()


# ---------------- RUN ---------------- #
if __name__ == "__main__":               # FIX 11: was if name == "main"
    disable_quick_edit()
    print("[DEBUG] About to instantiate TekkenBot")
    bot = TekkenBot()
    # Always start in recording mode for both sides
    CONFIG["record_only_mode"] = True
    print("[Auto-Record] Recording mode enabled for both sides. All actions will be logged.")
    listen_for_record_commands(bot)
    print("Waiting for R to start bot in full-aggression mode. Press Q to stop after start.")
    print("Hotkeys after start: C = start recording | Z = stop recording + analyze | Q = stop bot")
    while not is_hotkey_pressed("r"):
        time.sleep(0.01)
    while is_hotkey_pressed("r"):
        time.sleep(0.01)
    while is_escape_pressed():
        time.sleep(0.05)
    print("[Ready] Bot is getting ready to start...")
    for _i in range(3, 0, -1):
        print(f"[Ready] Starting in {_i}...")
        time.sleep(1)
    print("[Ready] GO!")
    bot.enable_full_aggression_mode()
    bot._start_time = time.time()
    print("Starting bot... Press Q to stop (ESC also works, active after 5s)")
    print("  → Recording is ON for both sides. All moves, blocks, and maneuvers will be logged for analysis.")
    bot.bot_loop()
    keyboard.unhook_all()
    print("Bot stopped.")


"""
Listens for file and terminal commands to control recording in Tekken bot.
"""
import threading
import time
import os
import keyboard

def listen_for_record_commands(bot, config):
    """Listens for commands to start/stop recording from file or terminal."""
    command_file = "command.txt"
    last_command = ""
    _record_state = {"listener_active": False, "stopping": False}

    def stop_recording_and_analyze(trigger: str):
        if _record_state["stopping"]:
            return
        _record_state["stopping"] = True
        config["record_only_mode"] = False
        print(f"[Copilot] {trigger} detected. Stopping recording and starting learning...")
        try:
            print("[Recorder] Recording stopped. Analyzing and learning...")
            print("[Copilot] Your recording session has ended. The bot is now learning from your gameplay.")
            bot.combo_manager.save_best_combos()
            bot.save_bot_state()
            print("[Recorder] Analysis and learning complete. Data saved.")
            print("[Recorder] Updated attack/block scores:")
            print(bot.action_mode_scores)
            print("[Recorder] New combos learned (top 5):")
            combos = list(bot.combo_manager.combo_memory.items())
            combos.sort(key=lambda x: -x[1])
            for seq, score in combos[:5]:
                print(f"Combo: {seq} | Score: {score}")
        except Exception as e:
            print(f"[Copilot] Learning failed: {e}")
        _record_state["listener_active"] = False
        _record_state["stopping"] = False

    def start_recording(source: str):
        if _record_state["listener_active"]:
            return
        _record_state["listener_active"] = True
        print(f"[Recorder] {source} detected. Starting recording...")
        config["record_only_mode"] = True

    def file_command_watcher():
        nonlocal last_command
        while True:
            try:
                if os.path.exists(command_file):
                    with open(command_file, "r", encoding="utf-8") as f:
                        raw_cmd = f.read()
                        cmd = raw_cmd.strip().lower().replace(" ", "")
                        if cmd != last_command:
                            last_command = cmd
                            if cmd in ("startrecoding", "startrecoding"):
                                start_recording("file command")
            except Exception as e:
                print(f"[Copilot] File command watcher error: {e}")
            time.sleep(1)

    def terminal_command_watcher():
        while True:
            cmd = input().strip().lower().replace(" ", "")
            if cmd in ("startrecoding", "startrecoding"):
                start_recording("terminal")

    threading.Thread(target=file_command_watcher, daemon=True).start()
    threading.Thread(target=terminal_command_watcher, daemon=True).start()

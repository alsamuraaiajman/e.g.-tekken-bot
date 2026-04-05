
from tekken_8_bot.config import CONFIG
from tekken_8_bot.command_listener import listen_for_record_commands
from tekken_8_bot.recorder import TekkenBot
from tekken_8_bot.learning import Logger, ComboManager

# Main entry for Ultimate Tekken AI pipeline
def main():
    print("[Tekken AI] Starting...")
    bot = TekkenBot()
    listen_for_record_commands(bot, CONFIG)

if __name__ == "__main__":
    main()

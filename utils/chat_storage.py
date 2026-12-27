import json
import os
from pathlib import Path

CHAT_FILE = Path("chat_history.json")


def load_chat_history():
    if not CHAT_FILE.exists():
        return []

    try:
        with open(
            CHAT_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            history = json.load(file)

        if not isinstance(history, list):
            return []

        return [
            message
            for message in history
            if (
                isinstance(message, dict)
                and message.get("role") in ["user", "assistant"]
                and isinstance(message.get("content"), str)
            )
        ]

    except (json.JSONDecodeError, OSError):
        return []


def save_chat_history(history):
    if not isinstance(history, list):
        raise ValueError(
            "Chat history must be a list."
        )

    temporary_file = CHAT_FILE.with_suffix(".tmp")

    try:
        with open(
            temporary_file,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                history,
                file,
                indent=4,
                ensure_ascii=False
            )

        os.replace(
            temporary_file,
            CHAT_FILE
        )

    finally:
        if temporary_file.exists():
            temporary_file.unlink()


def clear_chat_history():
    save_chat_history([])
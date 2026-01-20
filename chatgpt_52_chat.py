"""Simple multi-turn ChatGPT 5.2 CLI client."""

import os
import sys
from typing import List, Dict

try:
    from openai import OpenAI
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with: pip install openai"
    ) from exc


MODEL_NAME = "gpt-5.2"


def build_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set the OPENAI_API_KEY environment variable.")
    return OpenAI(api_key=api_key)


def prompt_loop(client: OpenAI) -> None:
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": "You are ChatGPT 5.2. Provide helpful, concise answers.",
        }
    ]

    print("ChatGPT 5.2 multi-turn chat. Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        response = client.responses.create(
            model=MODEL_NAME,
            input=messages,
        )

        assistant_text = response.output_text
        print(f"ChatGPT 5.2: {assistant_text}")
        messages.append({"role": "assistant", "content": assistant_text})


def main() -> None:
    try:
        client = build_client()
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    try:
        prompt_loop(client)
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()

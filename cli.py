"""Simple CLI for the prompt router service."""

from __future__ import annotations

from router import PromptRouterService


def main() -> None:
    service = PromptRouterService()
    print("Prompt Router CLI. Type 'exit' to quit.")

    while True:
        user_message = input("\nYou: ").strip()
        if user_message.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not user_message:
            print("Please enter a message.")
            continue

        result = service.handle_message(user_message)
        print(f"Intent: {result.intent} (confidence={result.confidence:.2f})")
        print(f"Assistant: {result.final_response}")


if __name__ == "__main__":
    main()

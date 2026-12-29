"""Minimal v0.1 example: define an AI and chat with it.

Start the runtime first:
    cargo run -- --provider ollama      # real Ollama model
    cargo run -- --provider mock        # offline infrastructure demo

Then run:
    python examples/tutor.py
"""

import os

from aether import AI


def main() -> None:
    tutor = AI(
        name="MathTutor",
        model=os.environ.get("AETHER_MODEL", "qwen2.5:0.5b"),
        persona="You are a mathematics tutor.",
        role="educator",
        capabilities=["explain", "calculate"],
        runtime_url=os.environ.get("AETHER_RUNTIME_URL", "http://127.0.0.1:8080"),
    )

    response = tutor.chat("Explain differentiation in one sentence.")
    print(response)


if __name__ == "__main__":
    main()

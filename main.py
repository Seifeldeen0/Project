"""
main.py
-------
Interactive CLI runner for the Customer Support RAG Q&A Agent.
Usage:
  python main.py          # Start interactive chat
  python main.py --demo   # Run sample questions for demonstration
"""

import argparse
from load_data import load_or_download_dataset
from rag_agent import CustomerSupportRAGAgent

DEMO_QUESTIONS = [
    "How can I create an account?",
    "What payment methods do you accept?",
    "How do I track my order or request a return?",
]


def print_result(result: dict) -> None:
    """Pretty-print the agent's answer and retrieved FAQ sources."""
    print(f"\nAgent ({result['mode']}): {result['answer']}")
    if result["sources"]:
        print("  Retrieved Sources:")
        for src in result["sources"]:
            print(f"    - [score={src['score']}] {src['question']}")
    else:
        print("  Retrieved Sources: None above threshold.")
    print("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer Support RAG Q&A AI Agent")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in demo questions instead of interactive chat",
    )
    args = parser.parse_args()

    df = load_or_download_dataset()
    agent = CustomerSupportRAGAgent(df)

    print(f"\n[Ready] Indexed {len(df)} FAQ records.")
    if agent.client is None:
        print("[Info] GEMINI_API_KEY not set -> running in retrieval-only fallback mode.")
        print("       Set GEMINI_API_KEY to enable full Gemini LLM answer generation.")
    else:
        print(f"[Info] Connected to Gemini ({agent.model_name}) for RAG generation.")

    if args.demo:
        for q in DEMO_QUESTIONS:
            print(f"\nUser: {q}")
            result = agent.ask(q)
            print_result(result)
        return

    print("\nType your question below (or 'exit' to quit):\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        result = agent.ask(user_input)
        print_result(result)


if __name__ == "__main__":
    main()
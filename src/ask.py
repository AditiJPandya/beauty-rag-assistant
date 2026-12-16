"""Ask one question from the command line.

    python -m src.ask "how do I use the vitamin C serum?"
"""
import sys

from src.answer import Assistant


def main():
    question = " ".join(sys.argv[1:]) or "how do I use the vitamin C serum?"
    result = Assistant.from_data().ask(question)
    print(f"[{result['kind']}]")
    print(result["text"])
    if result["kind"] == "fallback":
        print(f"(reason: {result['error']})")
        for p in result["passages"]:
            print(f"  - {p['text'][:140]}")
    for url in result["sources"]:
        print("source:", url)


if __name__ == "__main__":
    main()

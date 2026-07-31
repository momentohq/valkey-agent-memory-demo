"""Terminal client. Give the agent a task, then a similar one, and watch the
second run recall experience and finish in fewer steps."""

from . import config, memory
from .analyst import run_task


def main() -> None:
    memory.create_index()
    if not config.DB_PATH.exists():
        from . import seed_data
        print(seed_data.build())

    print("The Analyst That Remembers (empty line to exit)\n")
    while True:
        try:
            task = input("task> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not task:
            break

        result = run_task(task)
        for m in result["recalled"]:
            print(f"  [memory] (sim {1 - m['distance']:.2f}) {m['task']}")
        for e in result["events"]:
            print(f"  [{e['tool']}] {str(e['input'])[:100]}")
        print(f"\n{result['answer']}\n")
        print(f"  [{result['outcome']}] {result['stats']['steps']} tool calls, "
              f"{result['stats']['tokens_total']} tokens, "
              f"{result['timings']['total_ms'] / 1000:.1f}s "
              f"(recall {result['timings']['recall_ms']} ms)\n")


if __name__ == "__main__":
    main()

"""Run with the local Python build: python tests/prefix.py MODEL.gguf [threads]."""
import sys
from statistics import median
from time import perf_counter

import hymt


def main(model, threads=8):
    cold = hymt.Engine.load(model, num_threads=int(threads))
    warm = hymt.Engine.load(model, num_threads=int(threads))

    def evict_prefix():
        # Replace the idle prompt with a single unrelated token outside the timer.
        cold.generate_tokens([0], max_new_tokens=1)

    texts = [
        "Please close the door.", "Your payment is complete.",
        "Where is the nearest station?", "Open the settings menu.",
        "I will call you tomorrow.", "The file was saved successfully.",
        "We need more time.", "Can you help me?",
        "Thanks for the quick reply.", "Have a nice weekend!",
    ]
    samples = [[], []]
    for i, text in enumerate(texts * 3):
        results = []
        for j in (i % 2, 1 - i % 2):
            if j == 0:
                evict_prefix()
            start = perf_counter()
            output, st = (cold, warm)[j].translate(
                text, "Chinese", return_stats=True, max_new_tokens=40
            )
            elapsed = (perf_counter() - start) * 1000
            results.append(output)
            if i:
                samples[j].append((st.prompt_tokens, st.prefill_ms, st.decode_ms, elapsed))
        assert results[0] == results[1], (text, results)

    print("run    prompt  prefill_ms  decode_ms  wall_ms (medians)")
    for label, rows in zip(("cold", "warm"), samples):
        print(label, *(round(median(col), 2) for col in zip(*rows)))

    # Exercise a full hit across a prefill chunk boundary, divergence, a
    # shorter prompt, and a miss. Only committed prompt KV may be reused.
    ids = list(range(100, 400))
    for prompt in [ids, ids, ids[:270] + [42] * 10, ids[:20], ids[:3], ids[::-1]]:
        evict_prefix()
        ref = cold.generate_tokens(prompt, max_new_tokens=3)
        got = warm.generate_tokens(prompt, max_new_tokens=3)
        assert got == ref, (got, ref)


if __name__ == "__main__":
    main(*sys.argv[1:])

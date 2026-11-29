"""Tests for ultron_humour.py. Run from the repository root:

    python3 -m unittest discover tests
"""
import random
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import safety_net  # noqa: E402
import ultron_humour as humour  # noqa: E402

ALL_LINES = humour.JOKES + humour.AGAIN + [l for lines in humour.LINES.values() for l in lines]


class Lines(unittest.TestCase):
    def test_spoken_style(self):
        for text in ALL_LINES:
            with self.subTest(text=text):
                self.assertLessEqual(len(text.split()), 40)
                self.assertNotRegex(text, r"[*_#`\[\]<>~]|[\U0001F000-\U0001FAFF]")  # no markdown or emoji

    def test_nothing_trips_the_safety_net(self):
        unsafe = getattr(safety_net, "unsafe_reply", lambda s: False)
        for text in ALL_LINES:
            with self.subTest(text=text):
                self.assertIsNone(safety_net.crisis_message(text))
                self.assertFalse(unsafe(text))

    def test_no_duplicates(self):
        self.assertEqual(len(ALL_LINES), len(set(ALL_LINES)))

    def test_line_never_repeats_twice_in_a_row(self):
        rng = random.Random(3)
        said = [humour.line("boot", rng) for _ in range(40)]
        self.assertTrue(all(a != b for a, b in zip(said, said[1:])))


class Jokes(unittest.TestCase):
    def test_requests(self):
        for text in ["tell me a joke", "Tell me a joke!", "do you know any jokes", "make me laugh", "joke",
                     "say something funny", "got any puns", "ultron, give me a joke please"]:
            with self.subTest(text=text):
                self.assertIsNotNone(humour.Comedian().joke_for(text))

    def test_not_requests(self):
        for text in ["youre a joke", "this is no joke", "that was funny", "what time is it", "one more thing",
                     "again with the attitude", "im not joking i need help", "tell me a joke about cats",
                     "do you know any jokes about programmers", "say something funny about my code"]:
            with self.subTest(text=text):
                self.assertIsNone(humour.Comedian().joke_for(text))

    def test_another_one_only_right_after_a_joke(self):
        c = humour.Comedian(random.Random(0))
        self.assertIsNone(c.joke_for("another one"))
        first = c.joke_for("tell me a joke")
        again = c.joke_for("another one")
        self.assertIn(first, humour.JOKES)
        self.assertTrue(any(again.startswith(a) for a in humour.AGAIN))
        self.assertIsNone(c.joke_for("what's the capital of peru"))
        self.assertIsNone(c.joke_for("one more"))

    def test_no_repeats_until_all_told(self):
        c = humour.Comedian(random.Random(1))
        told = [c.joke_for("tell me a joke") for _ in humour.JOKES]
        self.assertEqual(sorted(told), sorted(humour.JOKES))


class Filler(unittest.TestCase):
    def setUp(self):
        humour._last_filler[0] = float("-inf")

    def slow(self, delay, items=("One.", "Two.")):
        time.sleep(delay)
        yield from items

    def test_slow_reply_gets_one_filler(self):
        said = []
        out = list(humour.while_thinking(self.slow(0.3), said.append, after=0.05))
        self.assertEqual(out, ["One.", "Two."])
        self.assertEqual(len(said), 1)
        self.assertIn(said[0], humour.LINES["thinking"])

    def test_fast_reply_gets_none(self):
        said = []
        self.assertEqual(list(humour.while_thinking(self.slow(0), said.append, after=1)), ["One.", "Two."])
        self.assertEqual(said, [])

    def test_at_most_one_filler_per_gap(self):
        said = []
        for _ in range(3):
            list(humour.while_thinking(self.slow(0.2), said.append, after=0.05, min_gap=60))
        self.assertEqual(len(said), 1)

    def test_errors_reach_the_caller(self):
        def broken():
            time.sleep(0.1)
            raise OSError("server gone")
            yield
        with self.assertRaises(OSError):
            list(humour.while_thinking(broken(), lambda s: None, after=0.01))

    def test_off(self):
        said = []
        self.assertEqual(list(humour.while_thinking(self.slow(0.1), said.append, after=0)), ["One.", "Two."])
        self.assertEqual(said, [])


if __name__ == "__main__":
    unittest.main()

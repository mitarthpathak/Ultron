"""Tests for ultron_facts.py. Run from the repository root:

    python3 -m unittest discover tests
"""
import datetime as dt
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ultron_facts as f  # noqa: E402

NOW = dt.datetime(2026, 11, 29, 8, 6)


class Calculator(unittest.TestCase):
    def test_sums(self):
        cases = {
            "whats 14 times 15": "14 × 15 = 210", "what's 14 x 15?": "14 × 15 = 210", "14x15": "14 × 15 = 210",
            "whats fourteen times fifteen": "14 × 15 = 210", "what is two hundred and fifty plus twelve": "250 + 12 = 262",
            "whats 1000 minus 377": "1000 − 377 = 623", "whats 125 divided by 5": "125 ÷ 5 = 25",
            "whats 2 to the power of 10": "2 ^ 10 = 1024", "whats 12 squared": "12 ^ 2 = 144",
            "whats 3 + 4 * 2": "3 + 4 × 2 = 11", "whats 10 / 4": "10 ÷ 4 = 2.5", "whats 9 minus 12": "9 − 12 = -3",
            "whats a hundred and one times three": "101 × 3 = 303", "What is 1,250 times 4?": "1250 × 4 = 5000",
            "whats the square root of 144": "the square root of 144 = 12", "what's 15% of 80": "15 percent of 80 = 12",
            "whats half of 50": "half of 50 = 25", "whats fifteen percent of eighty": "15 percent of 80 = 12",
            "whats twelve squared": "12 ^ 2 = 144", "square root of eighty one": "the square root of 81 = 9", "whats 7 divided by 0": "7 ÷ 0 has no answer",
        }
        for question, want in cases.items():
            with self.subTest(question=question):
                self.assertEqual(f.calculate(question), f"Calculator: {want}.")

    def test_not_sums(self):
        for text in ["call 555-1234", "the 2020-2021 season", "on 11/29 i have a test", "which one is better",
                     "i have 3 cats", "what year was the moon landing", "good morning ultron", "add salt to taste",
                     "tell me a joke"]:
            with self.subTest(text=text):
                self.assertIsNone(f.calculate(text))

    def test_huge_powers_refused(self):
        self.assertIsNone(f.calculate("whats 9 to the power of 99999"))

    def test_number_words(self):
        cases = {0: "zero", 15: "fifteen", 21: "twenty-one", 210: "two hundred ten", 1081: "one thousand eighty-one",
                 1000000: "one million", -3: "minus three", 2.5: "two point five", 12.0: "twelve"}
        for n, want in cases.items():
            self.assertEqual(f.number_words(n), want)


class DirectAnswer(unittest.TestCase):
    def test_bare_sums_answered(self):
        rng = random.Random(0)
        for question, start in [("whats 14 times 15", "Two hundred ten. "), ("hey ultron, what is 23 times 47?",
                                 "One thousand eighty-one. "), ("whats 1 divided by 3", "About zero point three three three. "),
                                ("whats 7 divided by 0", "No answer."), ("i need to know what 99 plus 99 is",
                                                                       "One hundred ninety-eight. ")]:
            with self.subTest(question=question):
                answer = f.direct_answer(question, rng)
                self.assertTrue(answer.startswith(start), answer)
                self.assertTrue(any(answer.endswith(q) for q in f.MATH_QUIPS))

    def test_word_problems_go_to_the_model(self):
        for question in ["is 14 times 15 more than 200", "what time is it", "whats 14 times 15 apples cost if each is 2"]:
            with self.subTest(question=question):
                self.assertIsNone(f.direct_answer(question))

    def test_quip_never_repeats_twice_in_a_row(self):
        rng = random.Random(1)
        quips = [f.direct_answer("whats 2 plus 2", rng).split(". ", 1)[1] for _ in range(30)]
        self.assertTrue(all(a != b for a, b in zip(quips, quips[1:])))


class Clock(unittest.TestCase):
    def test_time_in_words(self):
        self.assertEqual(f.clock("what time is it", NOW), "It is eight oh six in the morning on Sunday, 29 November 2026.")
        self.assertIn("three forty-one in the afternoon", f.clock("whats the time", NOW.replace(hour=15, minute=41)))
        self.assertIn("twelve o'clock", f.clock("what time is it", NOW.replace(hour=0, minute=0)))

    def test_holidays(self):
        self.assertTrue(f.clock("how many days until christmas", NOW).endswith("Christmas is in 26 days."))
        self.assertTrue(f.clock("when is new year", NOW).endswith("New Year's Day is in 33 days."))
        self.assertTrue(f.clock("is it halloween", NOW).endswith("Halloween is in 336 days."))
        self.assertTrue(f.clock("merry christmas", NOW.replace(month=12, day=25)).endswith("Christmas is today."))

    def test_only_when_asked(self):
        for text in ["i spend too much time on my phone", "whats 14 times 15", "tell me a joke"]:
            self.assertIsNone(f.clock(text, NOW), text)


class Body(unittest.TestCase):
    def test_hardware_questions(self):
        self.assertEqual(f.body("can you see me"), f.BODY)
        self.assertEqual(f.body("do you have a camera"), f.BODY)
        self.assertIsNone(f.body("can i see the moon tonight"))  # not about the robot
        self.assertIsNone(f.body("tell me a joke"))

    def test_temperature(self):
        with tempfile.TemporaryDirectory() as tmp:
            zone = Path(tmp) / "temp"
            zone.write_text("52312\n")
            self.assertEqual(f.body("are you hot", zone), "Your processor is at 52 degrees Celsius right now.")
            zone.write_text("78000\n")
            self.assertIn("slows itself down", f.body("how hot is your cpu", zone))
            self.assertIsNone(f.body("are you hot", Path(tmp) / "missing"))


class FactsFor(unittest.TestCase):
    def test_combined(self):
        self.assertEqual(f.facts_for("is 14 times 15 more than 200", NOW),
                         "Calculator: 14 × 15 = 210. Use that number; don't explain the working.")
        self.assertIsNone(f.facts_for("tell me a joke", NOW))
        self.assertIn("eight oh six", f.facts_for("good morning ultron", NOW))


if __name__ == "__main__":
    unittest.main()

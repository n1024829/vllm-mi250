from unittest import TestCase

from scripts import nano_retrieval as study


class Tokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt):
        (user,) = messages
        assert user["role"] == "user" and add_generation_prompt
        return [1, *map(ord, user["content"])]

    def decode(self, ids, *, skip_special_tokens=False):
        assert not skip_special_tokens
        return "".join(map(chr, ids))


class TestRetrieval(TestCase):
    def test_prompts(self):
        tokenizer = Tokenizer()
        cases = study.fixtures(tokenizer)
        self.assertEqual(len(cases), 4)
        for name, pct, answer in study.CASES:
            item = cases[name]
            text = tokenizer.decode(item["prompt"][1:])
            self.assertEqual(len(item["prompt"]), 8064)
            self.assertLess(abs(item["offset"] / 8064 - pct / 100), 0.02)
            self.assertEqual(text.count(answer), 1)
            self.assertIn(f"Unit 427, bay 55 | parcel code {answer}\n", text)
            self.assertGreater(text.count("Unit 427,"), 3)
            self.assertGreater(text.count("bay 55 |"), 1)
        middle, swap = [tokenizer.decode(cases[key]["prompt"][1:]) for key in ("middle", "swap")]
        self.assertEqual(middle.replace("843725", "975342"), swap)

    def test_grouped_decimal_padding(self):
        class Triples(Tokenizer):
            def apply_chat_template(self, messages, *, add_generation_prompt):
                import re

                # Stand in for a vocabulary with a token for each decimal triple.
                text = messages[0]["content"]
                grouped = re.sub(r"[0-9]{3}", lambda m: chr(1000 + int(m[0])), text)
                return [1, *map(ord, grouped)]

        cases = study.fixtures(Triples())
        for row in cases.values():
            self.assertEqual(len(row["prompt"]), 8064)
        control, alternate = cases["middle"]["prompt"], cases["swap"]["prompt"]
        self.assertEqual(sum(a != b for a, b in zip(control, alternate, strict=True)), 2)

    def test_corruption(self):
        class Broken(Tokenizer):
            def apply_chat_template(self, *args, **kwargs):
                ids = super().apply_chat_template(*args, **kwargs)
                ids[-1] = 2
                return ids

        with self.assertRaises(ValueError):
            study.fixtures(Broken())
        with self.assertRaises(ValueError):
            study._register(200, 50, "427", 1)

    def test_answers(self):
        def grade(text, finish="stop", eos=True):
            ids = list(map(ord, text)) + [2] * eos
            return study.correct(Tokenizer(), dict(tokens=ids, finish=finish), "843725")

        self.assertTrue(grade(" 843725\n"))
        for response in ("", "975342", "84372", "0843725", "843725 or 975342", "843725."):
            self.assertFalse(grade(response))
        self.assertFalse(grade("843725", "length"))
        self.assertFalse(grade("843725", eos=False))
        self.assertFalse(grade("843725" + " " * study.CAP))

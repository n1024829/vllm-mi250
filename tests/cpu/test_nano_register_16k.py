import re
from unittest import TestCase
from unittest.mock import patch

from scripts import nano_register_16k as study
from vllm_cdna2.io import digest


class Tokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt):
        (message,) = messages
        assert message["role"] == "user" and add_generation_prompt
        return [1, *map(ord, message["content"])]


class TestRegister(TestCase):
    def test_histories(self):
        cases = study.fixtures(Tokenizer())
        self.assertEqual(len(cases), 4)
        self.assertEqual(len({case["sha256"] for case in cases.values()}), 4)
        texts = {}
        for name, depth, answer in study.CASES:
            item = cases[name]
            prompt = item["prompt"]
            self.assertEqual(len(prompt), 16_256)
            self.assertEqual(item["sha256"], digest(prompt))
            self.assertEqual(item["answer"], answer)
            self.assertLess(abs(item["offset"] / 16_256 - depth / 100), 0.02)
            text = texts[name] = "".join(map(chr, prompt[1:]))
            self.assertEqual(text.count(answer), 1)
            self.assertEqual(text.count(study.TARGET), 2)
            self.assertIn(f"{study.TARGET} | parcel code {answer}\n", text)
            self.assertGreater(text.count("Unit 526,"), 3)
            self.assertGreater(text.count("bay 38 |"), 1)
        self.assertEqual(texts["middle"].replace("285163", "394827"), texts["swap"])

    def test_reserve_all_four_answers_and_keys(self):
        records = study._records()
        self.assertGreater(len(records), 1800)
        pairs = [line.strip().split(" | parcel code ") for line in records]
        keys, codes = map(set, zip(*pairs, strict=True))
        self.assertEqual(len(keys), len(records))
        self.assertEqual(len(codes), len(records))
        self.assertNotIn(study.TARGET, keys)
        self.assertTrue(codes.isdisjoint(code for _, _, code in study.CASES))
        self.assertTrue(all(re.fullmatch(r"[1-9][0-9]{5}", code) for code in codes))

    def test_grouped_decimals(self):
        class Triples(Tokenizer):
            def apply_chat_template(self, messages, *, add_generation_prompt):
                text = messages[0]["content"]
                grouped = re.sub(r"[0-9]{3}", lambda m: chr(1000 + int(m[0])), text)
                return [1, *map(ord, grouped)]

        for item in study.fixtures(Triples()).values():
            self.assertEqual(len(item["prompt"]), 16_256)

    def test_bad_input_and_ambiguity(self):
        for bad in (False, 0, 1, 2, 262144, -1):

            class Corrupt(Tokenizer):
                def apply_chat_template(self, messages, *, add_generation_prompt):
                    prompt = super().apply_chat_template(
                        messages, add_generation_prompt=add_generation_prompt
                    )
                    prompt[-3] = bad
                    return prompt

            with self.subTest(token=bad), self.assertRaisesRegex(ValueError, "Invalid 16K"):
                study.fixtures(Corrupt())
        with patch.object(study, "_records", return_value=[study.TARGET] * 1000):
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                study.fixtures(Tokenizer())

    def test_changed_location(self):
        class Misplaced(Tokenizer):
            def apply_chat_template(self, messages, *, add_generation_prompt):
                text = messages[0]["content"]
                return [1, *map(ord, text[::-1])]

        with self.assertRaisesRegex(ValueError, "location"):
            study.fixtures(Misplaced())

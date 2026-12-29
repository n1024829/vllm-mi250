import re
from unittest import TestCase
from unittest.mock import patch

from scripts import nano_register_pairs as reg
from scripts import nano_retrieval as initial
from vllm_cdna2.io import digest


class Characters:
    def apply_chat_template(self, messages, *, add_generation_prompt):
        (message,) = messages
        assert message["role"] == "user" and add_generation_prompt
        return [1, *map(ord, message["content"])]


class Triples(Characters):
    def apply_chat_template(self, *args, **kwargs):
        ids = super().apply_chat_template(*args, **kwargs)
        text = "".join(map(chr, ids[1:]))
        groups = re.findall(r"\d{1,3}|.", text, re.DOTALL)
        return [1, *(1000 + int(t) if t.isdecimal() else ord(t) for t in groups)]


class TestIndependentRegister(TestCase):
    def test_exact_swaps_and_disjoint_keys(self):
        cases = reg.fixtures(Characters())
        assert tuple(cases) == ("early", "middle", "late", "late_swap", "middle_swap", "early_swap")
        assert reg.REPEAT == ("middle_swap", "middle")
        assert reg.LENGTH == 16256 and reg.CAP == 512
        used = set()
        answers = {code for _, _, code in (*initial.CASES, *initial.VISIBLE_CASES)}
        answers.update(("629374", "285163", "741092", "394827"))
        for name, depth, key, a, b in reg.PAIRS:
            assert key not in (initial.KEY, initial.VISIBLE_KEY, "Unit 526, bay 38")
            assert a != b and answers.isdisjoint([a, b])
            answers.update((a, b))
            texts = []
            for n, value in ((name, a), (name + "_swap", b)):
                case = cases[n]
                prompt = case["prompt"]
                assert len(prompt) == 16256 and digest(prompt) == case["sha256"]
                assert case["answer"] == value
                text = "".join(map(chr, prompt[1:]))
                assert text.count(key) == 2 and text.count(value) == 1
                assert 1 + text.index(value) == case["offset"]
                assert abs(case["offset"] / 16256 - depth / 100) <= 0.02
                entries = re.findall(r"^(Unit \d+, bay \d+) \| parcel code (\d{6})$", text, re.M)
                assert len(entries) == len(dict(entries)) == len({v for _, v in entries})
                assert dict(entries)[key] == value
                if n == name:
                    assert used.isdisjoint(dict(entries))
                    used.update(dict(entries))
                texts.append(text)
            assert texts[0].replace(a, b) == texts[1]

    def test_token_groups(self):
        cases = reg.fixtures(Triples())
        assert len({c["sha256"] for c in cases.values()}) == 6
        for name, _, _, _, _ in reg.PAIRS:
            a, b = [cases[k]["prompt"] for k in (name, name + "_swap")]
            assert len(a) == len(b) == 16256
            assert sum(x != y for x, y in zip(a, b, strict=True)) == 2

    def test_invalid_or_misplaced_swap(self):
        for change in (
            lambda p: [True, *p[1:]],
            lambda p: [*p[:-1], 2],
            lambda p: [*p[:-1], 262144],
            lambda p: [1, *reversed(p[1:])],
            lambda p: [1, *([42] * (len(p) - 1))],
            lambda p: p + [42] * 16256,
        ):

            class Bad(Characters):
                def apply_chat_template(self, *args, **kwargs):
                    return change(super().apply_chat_template(*args, **kwargs))

            with self.assertRaises(ValueError):
                reg.fixtures(Bad())

    def test_repeated_code_or_target(self):
        head, *rest = reg.PAIRS
        with patch.object(reg, "PAIRS", ((*head[:-1], head[-2]), *rest)), self.assertRaises(ValueError):
            reg.fixtures(Characters())
        with patch.object(reg, "_records", return_value=[reg._record(head[2], "222222")] * 200):
            with self.assertRaises(ValueError):
                reg.fixtures(Characters())

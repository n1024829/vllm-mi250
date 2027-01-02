"""Device gate before attempting recorded Nano W1 replay."""

import pytest


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_w1(rows):
    from tests.helpers.nano_int8_experts import check

    check("cuda", rows, 4096)


def test_pack():
    from tests.helpers.nano_int8_experts import check_pack

    check_pack("cuda")

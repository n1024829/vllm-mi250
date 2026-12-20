from tests.helpers.rotation_cpu import run


def test_graph_weight_rotation():
    result = run(widths=(5, 10), shapes=((0, 32, 64, False), (3, 64, 64, True)), budget=12288)
    assert result["pairs"] == 4 and result["variants"] == 108
    assert result["device_execution"] is False

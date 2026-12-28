from collections import Counter

import pytest

from scripts.nano_c4_dense import launch_shape, matrices


def test_inventory_matches_four_row_trace_and_unscaled_weight_total():
    shapes = matrices()
    assert len(shapes) * 4 == 1184
    assert sum(m * k * 2 for m, k in shapes.values()) == 4_215_472_128
    assert not any("experts." in k or k.endswith(".gate") or "output" in k for k in shapes)
    assert Counter(shapes.values()) == {
        (3072, 3072): 32,
        (9216, 3072): 32,
        (4608, 3072): 32,
        (72, 3072): 32,
        (24, 3072): 32,
        (1536, 3072): 32,
        (3072, 1536): 32,
        (768, 3072): 28,
        (3072, 768): 28,
        (128, 3072): 8,
        (4, 3072): 8,
    }
    with pytest.raises(TypeError):
        shapes["extra"] = (4, 3072)


def test_ordered_grids_cover_every_word_and_keep_small_projections_independent():
    tiles = Counter()
    for shape in matrices().values():
        outputs, _ = shape
        blocks = (outputs + 7) // 8
        assert launch_shape(4, shape, tiled=False) == ((blocks, 4), 1)
        grid, tile = launch_shape(4, shape, tiled=True)
        assert grid == (blocks, 1 if outputs >= 128 else 4)
        assert grid[1] * tile == 4
        tiles[tile] += 1
    assert tiles == {1: 72, 4: 224}


@pytest.mark.parametrize("rows", [0, 1, 2, 3, 5, 16, 512, 4.0, True])
def test_forbid_use_on_other_batches(rows):
    with pytest.raises(ValueError, match="four decode rows"):
        launch_shape(rows, (9216, 3072), tiled=True)


@pytest.mark.parametrize("shape", [(512, 3072), (262144, 3072), (3072, 9216), (0, 768), (768,)])
def test_wrong_or_out_of_scope_weights(shape):
    with pytest.raises(ValueError, match="projection shape"):
        launch_shape(4, shape, tiled=True)
    with pytest.raises(ValueError, match="four decode rows"):
        launch_shape(4, (3072, 3072), tiled=1)

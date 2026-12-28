from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from scripts.nano_c1_metadata import snapshot_lookup


def metadata():
    return SimpleNamespace(
        non_spec_state_indices_tensor=Mock(shape=(1,)),
        non_spec_query_start_loc=Mock(),
        non_spec_token_indx=object(),
        has_initial_state=Mock(),
        spec_state_indices_tensor=None,
    )


class TestSnapshot(TestCase):
    def test_group_scope_and_device_indices(self):
        first, second = metadata(), metadata()
        second.has_initial_state = None

        def lookup(i):
            return i, first if i < 2 else second

        get = snapshot_lookup(lookup)
        pool, view = get(0)
        self.assertEqual(pool, 0)
        self.assertEqual(get(1), (1, view))
        self.assertIs(view.non_spec_token_indx, first.non_spec_token_indx)
        self.assertIs(
            view.non_spec_state_indices_tensor, first.non_spec_state_indices_tensor.cpu.return_value
        )
        self.assertIsNone(get(2)[1].has_initial_state)
        for t in (
            first.non_spec_state_indices_tensor,
            first.non_spec_query_start_loc,
            first.has_initial_state,
        ):
            t.cpu.assert_called_once_with()
        first.non_spec_state_indices_tensor.cpu.return_value = object()
        fresh = snapshot_lookup(lookup)(0)[1]
        self.assertIsNot(fresh.non_spec_state_indices_tensor, view.non_spec_state_indices_tensor)

    def test_replay_padding_and_speculation_bypass(self):
        multi, spec = metadata(), metadata()
        multi.non_spec_state_indices_tensor.shape = (2,)
        spec.spec_state_indices_tensor = object()
        for meta in (None, object(), multi, spec):
            get = snapshot_lookup(lambda i: (i, meta))
            self.assertIs(get(0)[1], meta)

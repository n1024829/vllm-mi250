"""One-forward host snapshot for the isolated Nano TP1 prefill study."""

from types import SimpleNamespace


def snapshot_lookup(lookup):
    """Reuse read-only request metadata, never cache pages or cross a forward boundary."""
    seen = {}

    def fetch(index):
        pool, meta = lookup(index)
        slots = getattr(meta, "non_spec_state_indices_tensor", None)
        if slots is None or meta.spec_state_indices_tensor is not None or slots.shape != (1,):
            return pool, meta
        key = id(meta)
        if key not in seen:
            initial = meta.has_initial_state
            # Hold the metadata owner as well as the snapshot to prevent ID reuse.
            seen[key] = (
                meta,
                SimpleNamespace(
                    non_spec_state_indices_tensor=slots.cpu(),
                    non_spec_query_start_loc=meta.non_spec_query_start_loc.cpu(),
                    non_spec_token_indx=meta.non_spec_token_indx,
                    has_initial_state=None if initial is None else initial.cpu(),
                    spec_state_indices_tensor=None,
                ),
            )
        return pool, seen[key][1]

    return fetch

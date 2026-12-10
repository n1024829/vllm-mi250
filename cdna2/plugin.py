"""Capability checks shared by CLI workers and the opt-in vLLM entry point."""
import logging


def capability(torch):
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        arch = getattr(props, "gcnArchName", "").split(":")[0]
        devices.append({"index": index, "arch": arch, "name": props.name,
                        "bytes": props.total_memory, "supported": arch == "gfx90a"})
    return devices


def register():
    # Keep this entry point idempotent under vLLM worker re-imports. Registration
    # of replacement selectors is version-specific and requires GPU validation.
    logging.getLogger(__name__).debug("Loaded CDNA 2 campaign diagnostics")

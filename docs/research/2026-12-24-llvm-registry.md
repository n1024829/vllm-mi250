# LLVM option registration during model inspection

MI210 diagnostics 11988 (#16 graph) and 11989 (#20 C1) exited 1:0.
Both logs contain an earlier optional import failure followed by a registry
subprocess abort during model inspection. LLVM reported duplicate command-line
option registration. [Job 12074](https://github.com/n1024829/vllm-mi250/pull/17#issuecomment-8033200603)
hit the same abort during Mini inspection before two-rank generation.
None of these runs established parity or timing.

The previous classifier returned only `dependency_missing` on both Nano logs.
Preserve that hint and surface `llvm_registry` separately. The logs do not
identify which library combination caused the conflict. Compare loaded libraries
and import order in the pinned container before another attempt. Keep raw paths
and loader traces private.

This offline change leaves scheduler accounting, controller behaviour and
qualification unchanged. Revert the classifier change to remove the extra hint.

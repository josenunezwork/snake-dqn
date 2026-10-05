"""FRP-v3 Phase R on the RunPod fan-out runner (serverless), owner decision 2026-10-05.

The decision code is frp-v3's own (``research/frp_v3_20261005``, byte-identical to the
ratified commit 41a1608); this package only maps its Phase R units onto runner jobs, plays
them on workers with ``evaluate.run_unit`` and turns the runner records back into frp-v3's
shard layout so the unchanged ``evaluate merge`` decides. See ``README.md``.
"""

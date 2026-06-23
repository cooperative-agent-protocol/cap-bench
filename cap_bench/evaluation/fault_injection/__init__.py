"""Protocol-level fault-injection evaluation harness for the CAP reference implementation.

A seeded, headless, in-process campaign that runs a two-carrier / one-loader
excavate -> load -> haul -> dump coordination cycle over the *real* CAP gRPC
runtime, comparing a CAP-guarded arm against an ablated arm under injected
protocol faults. No Unity / ROS2 / LLM API / dashboard: everything is offline
and deterministic.

See module docstrings (faults, tap, guards, sim_hal, scripted_site,
scripted_machine, eventlog, oracles, harness, analyze) for the design.
"""

"""cap-bench — offline reproduction of the CAP paper's fault-injection campaign.

A self-contained, public benchmark carved from the closed CAP reference
implementation. It runs the real reservation arbiter (from cap-coordination-kit)
and the real CAP gRPC runtime (cap-sdk) against a deterministic, instant-actuation
kinematic mock --- no LLM, no physics simulator --- so the paper's protocol-level
coordination results (per-guard fault-injection ablation and the multi-carrier
fleet-size sweep) can be re-run from open code. See README.md.
"""

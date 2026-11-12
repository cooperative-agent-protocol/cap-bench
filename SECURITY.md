<!--
SPDX-License-Identifier: Apache-2.0
Copyright 2026 CAP Authors
-->

# Security Policy — `cap-bench`

This repository follows the CAP project-wide security policy. Please report a
security issue through **GitHub Private Vulnerability Reporting** on this
repository (Security tab → Report a vulnerability), not through a public issue.
For the disclosure timeline and the severity classes, see the canonical policy
in [`cap-spec/SECURITY.md`](https://github.com/cooperative-agent-protocol/cap-spec/blob/main/SECURITY.md).

`cap-bench` is an offline fault-injection harness. A security issue here is a
flaw in the harness that would make a reported result wrong in the protocol's
favour: a fault that is logged but not injected, a violation that the oracles
miss, or a record that can be altered without the audit noticing. A failure of
the protocol under test that the harness finds is a result, and belongs in an
issue or in the security policy of the repository that implements the protocol.

There is no monetary bounty.

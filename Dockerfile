# Self-contained reproduction environment for CAP's open-code (protocol-level)
# paper claims. Builds an image that clones the public sibling repositories,
# puts them on PYTHONPATH, and runs the one-command claim reproduction.
#
#   docker build -t cap-bench .
#   docker run --rm cap-bench                 # quick pilot (~minutes)
#   docker run --rm cap-bench --full          # paper sizes (longer)
#
# The image pins only public dependencies; no closed simulator or LLM is
# involved. cap-bench reproduces the fault-injection campaign and fleet-size
# sweep; the cap-coordination-kit modules reproduce the deterministic
# operational-P4, sensitivity-surface, and lease-lock tables bit-exactly.
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "grpcio>=1.70.0" "protobuf>=7" "numpy>=1.24" \
    "pydantic>=2.0" pytest pytest-asyncio

WORKDIR /work
ARG ORG=https://github.com/cooperative-agent-protocol
# Public protocol assets (spec + reference SDK + kit) and this benchmark.
RUN git clone --depth 1 ${ORG}/cap-spec.git \
    && git clone --depth 1 ${ORG}/cap-reference.git \
    && git clone --depth 1 ${ORG}/cap-coordination-kit.git \
    && git clone --depth 1 ${ORG}/cap-bench.git

ENV PYTHONPATH=/work/cap-bench:/work/cap-coordination-kit:/work/cap-spec/gen/python:/work/cap-reference/python

WORKDIR /work/cap-bench
ENTRYPOINT ["bash", "scripts/run_all_claims.sh"]

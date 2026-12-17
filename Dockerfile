# Tier 1 (smoke test on dummy data, CPU only): the same Python, packages and code on any machine with Docker.
#
#   docker build -t cs433-repro .
#   docker run --rm cs433-repro                                        # runs smoke_test.sh, expect "29 OK, 0 FAIL"
#   docker run --rm -v "$PWD/smoke_out:/repo/smoke_out" cs433-repro    # same, and keep the logs and figures
#
# Works on x86_64 and on ARM (Apple silicon): every package has a wheel for both. No GPU, data or RCP access needed.
# The real-data runs (tier 2) use the lab's RCP image instead: see "Running on RCP" in README.md.
FROM python:3.12-slim-bookworm

WORKDIR /repo
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

# packages first, so that code changes do not re-install them
COPY envs/requirements-cpu.txt envs/
RUN pip install "torch==2.10.0" --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r envs/requirements-cpu.txt

COPY . .
ENV PYTHON=python
CMD ["bash", "smoke_test.sh"]

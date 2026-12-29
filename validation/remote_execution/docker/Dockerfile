# A Slurm site reached over ssh, for the on-demand remote-execution evidence (issue #189,
# Stage 4; validation/remote_execution/README.md). One node: slurmctld and slurmd with munge,
# sshd for a `mantra` user whose key is the run's, and this repository's `mantra` built here for
# the container's platform. Built from `git archive` of the committed tree, so the site runs the
# revision the report is stamped with. `mantra-ui` is installed too, for the terminal matrix's
# "over ssh" row (validation/tui/README.md). Built with few jobs and no link-time optimization so
# it fits Docker Desktop's default memory; the comparisons that matter are between runs of this
# one binary.
# Ubuntu 22.04: its Slurm (21.08) runs without an accounting database; 24.04's (23.11) holds
# every job as `InvalidAccount` without one.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      slurm-wlm munge openssh-server ca-certificates curl build-essential pkg-config git tmux locales \
 && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.98.0
ENV PATH=/root/.cargo/bin:$PATH
# As many as the engine has memory for: `remote_slurm.py` works it out.
ARG BUILD_JOBS=2
COPY source.tar /tmp/source.tar
RUN mkdir -p /src && tar -xf /tmp/source.tar -C /src && rm /tmp/source.tar \
 && cd /src \
 && CARGO_BUILD_JOBS=$BUILD_JOBS CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    cargo build --release -p mantra-cli -p mantra-tui \
 && install -D target/release/mantra /opt/mantra/bin/mantra \
 && install -D target/release/mantra-ui /opt/mantra/bin/mantra-ui \
 && rm -rf /src/target /root/.cargo/registry
RUN locale-gen en_US.UTF-8 && useradd -m -s /bin/bash mantra \
 && mkdir -p /home/mantra/.ssh /run/sshd /var/spool/slurmctld /var/spool/slurmd /var/log/slurm \
 && chown -R mantra:mantra /home/mantra \
 && chown -R slurm:slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm
COPY slurm.conf /etc/slurm/slurm.conf
COPY cgroup.conf /etc/slurm/cgroup.conf
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
EXPOSE 22
ENTRYPOINT ["/entrypoint.sh"]

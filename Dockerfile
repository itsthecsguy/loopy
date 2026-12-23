# syntax=docker/dockerfile:1

FROM nvidia/cuda:12.9.2-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    pkg-config \
 && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

ARG LOOPY_CUDA_ARCHS=80,86,89,90,120a
ENV LOOPY_CUDA_ARCHS=${LOOPY_CUDA_ARCHS}

WORKDIR /src
COPY . .
RUN cargo build --release --locked -p loopy-cli

FROM nvidia/cuda:12.9.2-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash loopy \
 && mkdir -p /models \
 && chown -R loopy:loopy /models

COPY --from=builder /src/target/release/loopy /usr/local/bin/loopy
COPY LICENSE-MIT LICENSE-APACHE THIRD_PARTY_NOTICES.md /usr/share/doc/loopy/

ENV HOME=/home/loopy \
    LOOPY_MODELS_DIR=/models \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

VOLUME ["/models"]
USER loopy
WORKDIR /home/loopy

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/ready || exit 1

ENTRYPOINT ["/usr/local/bin/loopy"]
# The default command binds all interfaces inside the container, which port
# publishing needs. The server has no authentication unless LOOPY_API_KEY is
# set. Set it whenever you publish the port beyond localhost.
CMD ["serve", "qwen4-35b", "--host", "0.0.0.0", "--port", "8080"]

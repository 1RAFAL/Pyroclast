# Pyroclast on Linux in a container, for an AMD Radeon card. See docs/DOCKER.md.
# AMD's ROCm image is large (about 23 GB on disk); it is used both to build and to run.
ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86

FROM ${ROCM_IMAGE} AS base
ENV PYROCLAST_ROCM=/opt/rocm/core-10.2

FROM base AS build
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -sSfL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
WORKDIR /build
# The Rust version the project names, in a layer of its own so that source changes do not fetch it again.
COPY rust-toolchain.toml ./
RUN rustup toolchain install
COPY . .
# Optional: build the GPU code for your chip only, for example --build-arg CHIPS=gfx1100
ARG CHIPS=
RUN if [ -n "$CHIPS" ]; then export PYROCLAST_CHIPS="$CHIPS"; fi; cargo build --release

FROM base
COPY --from=build /build/target/release/pyroclast /usr/local/bin/pyroclast
ENTRYPOINT ["pyroclast"]

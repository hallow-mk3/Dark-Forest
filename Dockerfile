# Multi-stage reproducible Linux container for Dark Forest QEC (CLI + C99 SDK + Python SDK)
FROM rust:1.83-bookworm AS builder

WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev build-essential cmake pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY . .

RUN cargo build --release -p darkforest-core --lib \
 && cargo build --release -p darkforest-core --bin darkforest_cli \
 && cargo build --release -p darkforest-core --bin surface_code_self_healing \
 && cargo build --release -p darkforest-py --features python \
 && cp target/release/libdarkforest_py.so darkforest-py/python/darkforest/_darkforest_py.so \
 && cc -O2 -Idarkforest-core/include darkforest-core/examples/c_qec_smoke.c \
      -Ltarget/release -ldarkforest_core -Wl,-rpath,/src/target/release \
      -o /tmp/c_qec_smoke \
 && /tmp/c_qec_smoke

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-numpy ca-certificates libgcc-s1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/target/release/darkforest_cli /usr/local/bin/darkforest_cli
COPY --from=builder /src/target/release/surface_code_self_healing /usr/local/bin/surface_code_self_healing
COPY --from=builder /src/target/release/libdarkforest_core.so /usr/local/lib/libdarkforest_core.so
COPY --from=builder /src/darkforest-core/include/darkforest_qec.h /usr/local/include/darkforest_qec.h
COPY --from=builder /src/darkforest-py/python/darkforest /usr/local/lib/python3/dist-packages/darkforest

ENV PYTHONPATH=/usr/local/lib/python3/dist-packages
RUN ldconfig && darkforest_cli --version

ENTRYPOINT ["darkforest_cli"]
CMD ["--help"]

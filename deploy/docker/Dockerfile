FROM docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7 AS builder
ARG VERSION=0.2.0
COPY pyproject.toml README.md LICENSE NOTICE THIRD_PARTY.md /src/
COPY src/ /src/src/
RUN python -m pip wheel --no-build-isolation --no-index --no-deps --no-cache-dir --wheel-dir /tmp/wheels /src \
    && set -- /tmp/wheels/vllm_cdna2-${VERSION}-*.whl \
    && test -f "$1" && test "$#" -eq 1

FROM docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7
ARG VERSION=0.2.0
LABEL org.opencontainers.image.title="vllm-cdna2" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.base.name="docker.io/vllm/vllm" \
      org.opencontainers.image.base.digest="sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7"
COPY --from=builder /tmp/wheels/vllm_cdna2-${VERSION}-py3-none-any.whl /tmp/wheels/
COPY src/vllm_cdna2/data/mooncake.lock.json /opt/cdna2/mooncake.lock.json
COPY scripts/install_mooncake.py /opt/cdna2/install_mooncake.py
RUN python -m pip install --no-deps --no-cache-dir /tmp/wheels/vllm_cdna2-${VERSION}-py3-none-any.whl \
    && python /opt/cdna2/install_mooncake.py /opt/cdna2/mooncake.lock.json \
    && rm -f /opt/cdna2/install_mooncake.py \
    && rm -rf /tmp/wheels && mkdir -p /models /scratch
COPY configs/ /opt/cdna2/configs/
COPY scripts/smoke.py /opt/cdna2/smoke.py
COPY scripts/mooncake_smoke.py /opt/cdna2/mooncake_smoke.py
RUN chmod 644 /opt/cdna2/smoke.py /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json /opt/cdna2/configs/*.yaml \
    && python /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json
ENV VLLM_USE_RUST_FRONTEND=0 VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1 \
    VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_PROFILE=default
ENTRYPOINT ["vllm"]
CMD ["--help"]

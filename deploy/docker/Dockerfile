FROM docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7
ARG VERSION=0.2.0
LABEL org.opencontainers.image.title="vllm-cdna2" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.base.name="docker.io/vllm/vllm" \
      org.opencontainers.image.base.digest="sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7"
COPY dist/vllm_cdna2-${VERSION}-py3-none-any.whl /tmp/wheels/
RUN python -m pip install --no-deps --no-cache-dir /tmp/wheels/vllm_cdna2-${VERSION}-py3-none-any.whl && mkdir -p /models /scratch
COPY configs/ /opt/cdna2/configs/
COPY scripts/smoke.py /opt/cdna2/
ENV VLLM_USE_RUST_FRONTEND=0 VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1 \
    VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_PROFILE=default
ENTRYPOINT ["vllm"]
CMD ["--help"]

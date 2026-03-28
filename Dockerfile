FROM openhab/openhab:4.3.3

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

USER openhab
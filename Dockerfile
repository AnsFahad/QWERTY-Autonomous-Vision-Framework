# QWERTY v2 image: the qwerty_search CLI by default; the API via --entrypoint uvicorn (see README).
# Credentials are passed at run time only (-e ANTHROPIC_API_KEY, or a mounted profile directory);
# model weights and videos are mounted read-only, never copied into the image.

# ---- native C++ core -------------------------------------------------------
FROM python:3.12-slim AS native
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY src/ src/
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target qwerty_core -j

# ---- runtime ---------------------------------------------------------------
FROM python:3.12-slim AS runtime
ENV YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# git is only needed to install the CLIP requirement from its repository
RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1 \
 && pip install --no-cache-dir -c constraints.txt -r requirements.txt
COPY CMakeLists.txt ./
COPY src/ src/
COPY qwerty/ qwerty/
COPY scripts/ scripts/
COPY --from=native /src/build/libqwerty_core.so /app/build/libqwerty_core.so
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin qwerty \
 && mkdir -p /app/runs \
 && chown qwerty:qwerty /app/runs
VOLUME ["/app/runs"]
USER qwerty
ENTRYPOINT ["python", "scripts/qwerty_search.py"]
CMD ["--help"]

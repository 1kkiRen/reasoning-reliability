FROM nvidia/cuda:13.0.1-cudnn-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive

# Minimal system deps and Python
RUN apt-get update \
     && apt-get install -y --no-install-recommends \
         python3 python3-pip python3-dev build-essential git curl ca-certificates sudo nano \
     && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
     && apt-get install -y --no-install-recommends nodejs \
     && rm -rf /var/lib/apt/lists/*

# Create a non-root user matching common devcontainer defaults
RUN useradd -m -s /bin/bash vscode \
    && adduser vscode sudo \
    && echo "vscode ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/vscode

WORKDIR /workspace

RUN apt-get update

# Ensure python points to python3 and upgrade pip/setuptools/wheel.
# We install packages globally inside the container image. The base
# Python on recent Debian/Ubuntu uses an "externally managed" layout
# (PEP 668) which prevents normal system-site pip installs. Since
# this image is a disposable container image and you requested
# global installs (no virtualenv), we pass pip's
# --break-system-packages flag to allow installing into the image.
RUN ln -sf /usr/bin/python3 /usr/bin/python \
    && python -m pip install --upgrade pip setuptools wheel --break-system-packages --ignore-installed

# Install PyTorch (CUDA 13.0) via pip wheels from the official index
# Using --pre is sometimes required to get newer builds; pinned index-url ensures CUDA wheel
RUN pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu130 --break-system-packages --ignore-installed --no-cache-dir

# Copy optional requirements file and install other dev dependencies if present
COPY requirements-dev.txt /tmp/requirements-dev.txt
RUN if [ -f /tmp/requirements-dev.txt ]; then pip install --no-cache-dir --break-system-packages --ignore-installed -r /tmp/requirements-dev.txt || true; fi

# Enable ipywidgets extension (server-side) and labextension if available
RUN python -m ipykernel install --sys-prefix || true \
    && jupyter nbextension enable --py widgetsnbextension --sys-prefix || true \
    && jupyter labextension install @jupyter-widgets/jupyterlab-manager --no-build || true \
    && jupyter lab build --minimize=False || true

# Jupyter port
EXPOSE 8888

# Use non-root by default in the container
USER vscode

CMD ["bash"]

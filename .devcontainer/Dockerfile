FROM vllm/vllm-openai:latest


RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo curl git tmux htop nano && \
    rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash vscode \
    && adduser vscode sudo \
    && echo "vscode ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/vscode

WORKDIR /workspace

RUN pip install --upgrade pip
RUN pip install --no-cache-dir pandas tqdm gpustat

# Copy optional requirements files and install Python dependencies if present.
COPY .devcontainer/requirements-dev.txt /tmp/requirements-dev.txt
COPY lm-polygraph/requirements.txt /tmp/lm-polygraph-requirements.txt
RUN if [ -f /tmp/requirements-dev.txt ]; then pip install --no-cache-dir --break-system-packages --ignore-installed -r /tmp/requirements-dev.txt; fi
RUN if [ -f /tmp/lm-polygraph-requirements.txt ]; then pip install --no-cache-dir --break-system-packages --ignore-installed -r /tmp/lm-polygraph-requirements.txt; fi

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

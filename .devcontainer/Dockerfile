FROM vllm/vllm-openai:latest


RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo curl git tmux htop nano && \
    rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash vscode \
    && adduser vscode sudo \
    && echo "vscode ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/vscode

WORKDIR /workspace

# Keep the CUDA/PyTorch stack from the vLLM base image intact. vLLM ships
# binary extensions compiled against exact torch/torchaudio/torchvision wheels;
# replacing them later can produce undefined-symbol import failures.
RUN python3 - <<'PY' > /tmp/vllm-torch-constraints.txt
import importlib.metadata as metadata

for package in ("torch", "torchaudio", "torchvision"):
    try:
        print(f"{package}=={metadata.version(package)}")
    except metadata.PackageNotFoundError:
        pass
PY

COPY .devcontainer/install_unsatisfied_requirements.py /usr/local/bin/install-unsatisfied-requirements
RUN chmod +x /usr/local/bin/install-unsatisfied-requirements

RUN printf '%s\n' pandas tqdm gpustat > /tmp/devcontainer-extra-requirements.txt

# Copy optional requirements files and install Python dependencies if present.
COPY .devcontainer/requirements-dev.txt /tmp/requirements-dev.txt
COPY lm-polygraph/requirements.txt /tmp/lm-polygraph-requirements.txt
RUN python3 /usr/local/bin/install-unsatisfied-requirements \
    /tmp/devcontainer-extra-requirements.txt \
    /tmp/requirements-dev.txt \
    /tmp/lm-polygraph-requirements.txt

# Enable ipywidgets extension (server-side) and labextension if available
RUN python3 -m ipykernel install --sys-prefix || true

# Jupyter port
EXPOSE 8888

# Use non-root by default in the container
USER vscode

CMD ["bash"]

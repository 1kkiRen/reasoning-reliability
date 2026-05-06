FROM vllm/vllm-openai:v0.8.0

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/workspace/.cache/huggingface \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo curl git tmux htop nano && \
    rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash vscode \
    && adduser vscode sudo \
    && echo "vscode ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/vscode

WORKDIR /workspace

COPY .devcontainer/requirements-dev.txt /tmp/requirements-dev.txt
COPY lm-polygraph/requirements.txt /tmp/lm-polygraph-requirements.txt

# vLLM v0.8.0 accepts transformers>=4.48.2, so lm-polygraph's exact
# transformers==4.50.0 pin can live in the same interpreter. Keep one resolver
# pass and avoid --ignore-installed; otherwise NumPy Python files and compiled
# extensions can come from different wheel versions in one site-packages.
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --break-system-packages \
        "numpy==1.26.4" \
        "scipy==1.15.3" \
        "scikit-learn==1.6.1" \
        "pandas==2.2.3" \
        "pyarrow==19.0.1" \
        "datasets==3.6.0" \
        "tqdm>=4.66,<5" \
        "gpustat==1.1.1" \
        "bitsandbytes==0.45.5" \
        "sentencepiece>=0.2.1,<0.3" \
        "protobuf>=4.23,<6" \
        "accelerate>=0.32.1,<1.0" \
        -r /tmp/requirements-dev.txt \
        -r /tmp/lm-polygraph-requirements.txt && \
    python3 -m pip check

RUN python3 -m ipykernel install --sys-prefix --name python3 --display-name "Python (vLLM)" || true \
    && jupyter nbextension enable --py widgetsnbextension --sys-prefix || true

# Jupyter port
EXPOSE 8888

# Use non-root by default in the container
USER vscode

CMD ["bash"]

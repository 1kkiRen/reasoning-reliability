FROM vllm/vllm-openai:v0.8.2

ENV VIRTUAL_ENV=/opt/dev-venv \
    HF_HOME=/workspace/.cache/huggingface \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo curl git tmux htop nano python3-cairo && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv --system-site-packages ${VIRTUAL_ENV}

ENV PATH=${VIRTUAL_ENV}/bin:${PATH}

RUN python3 --version && python3 -m pip --version && \
    python3 -c "import sys, vllm; print(sys.executable)"

RUN useradd -m -s /bin/bash vscode \
    && adduser vscode sudo \
    && echo "vscode ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/vscode

WORKDIR /workspace

COPY .devcontainer/requirements-dev.txt /tmp/requirements-dev.txt
COPY lm-polygraph/requirements.txt /tmp/lm-polygraph-requirements.txt

# vLLM v0.8.2 accepts transformers>=4.48.2, so lm-polygraph's exact
# transformers==4.50.0 pin can live in the same Python environment. The dev
# venv can still import base-image vLLM, while project packages install inside
# the venv and avoid uninstalling Ubuntu-owned Python packages.
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir \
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

RUN python3 -m ipykernel install --sys-prefix --name python3 --display-name "Python (vLLM)" || true

# Jupyter port
EXPOSE 8888

# Use non-root by default in the container
USER vscode

RUN python3 --version && python3 -m pip --version && \
    python3 -c "import sys, vllm; print(sys.executable)"

CMD ["bash"]

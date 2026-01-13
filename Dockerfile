# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    git \
    build-essential \
    ninja-build \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libegl1 \
    libgles2-mesa-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda
ENV CONDA_DIR=/opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
    /bin/bash ~/miniconda.sh -b -p /opt/conda && \
    rm ~/miniconda.sh
ENV PATH=$CONDA_DIR/bin:$PATH

# Create Conda Env 
# --override-channels: Tells conda "Ignore the default channels entirely"
# -c conda-forge: Tells conda "Use the free community channel instead"
RUN conda create -n sam3d python=3.11 --override-channels -c conda-forge -y

# Set "conda run" as the default shell
SHELL ["conda", "run", "-n", "sam3d", "/bin/bash", "-c"]

# Install PyTorch 2.4.0 because it should solve previous problems (I hope)
RUN pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# Install Kaolin 0.17.0 (Stable Pre-built)
RUN pip install kaolin==0.17.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html

# Install Core Requirements
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN sed -i '/nvidia-pyindex/d' /app/requirements.txt
ENV PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com"
RUN pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

# Install PyTorch3D & Flash Attention
COPY requirements.p3d.txt /app/requirements.p3d.txt
RUN pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation
RUN pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

# Install Inference Dependencies (Gsplat)
COPY requirements.inference.txt /app/requirements.inference.txt
ENV TORCH_CUDA_ARCH_LIST="8.9"
RUN pip install gsplat==1.0.0
RUN pip install ultralytics seaborn gradio==5.49.0

# Copy Source & Install App
COPY . /app
RUN chmod +x ./patching/hydra && ./patching/hydra
RUN pip install --no-deps -e .

EXPOSE 7860
RUN mkdir -p gradio_temp && chmod 777 gradio_temp
RUN python -c "import kaolin; import pytorch3d; print('Container Ready')"

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "sam3d"]
CMD ["python", "gradio_interface.py"]
# Use a lightweight Ubuntu base
FROM ubuntu:22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Install system-level dependencies (Added libopenmpi-dev here)
RUN apt-get update && apt-get install -y \
    wget \
    build-essential \
    libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh \
    && bash miniconda.sh -b -p /opt/conda \
    && rm miniconda.sh

ENV PATH="/opt/conda/bin:${PATH}"
WORKDIR /app
COPY environment.yml .

# Accept Anaconda Terms
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# Create the conda environment
RUN conda env create -f environment.yml

# Fix the auto-activation for future sessions
RUN echo "source /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate $(head -1 environment.yml | cut -d' ' -f2)" >> ~/.bashrc

SHELL ["/bin/bash", "--login", "-c"]
CMD ["/bin/bash"]

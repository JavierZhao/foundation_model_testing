# Job image for NRP Nautilus: PyTorch + this repo's requirements. The code is NOT baked in;
# pods download the commit they run (scripts/k8s_jobs.py --code-ref), so code changes need no
# rebuild. Rebuild only when requirements.txt changes.
#
# Build on NRP GitLab CI (.gitlab-ci.yml) or anywhere with docker:
#   docker build -f docker/Dockerfile -t gitlab-registry.nrp-nautilus.io/<user>/<project>:<tag> .
# then: python scripts/k8s_jobs.py ... --image gitlab-registry.nrp-nautilus.io/<user>/<project>:<tag>
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

COPY requirements.txt /tmp/requirements.txt
# pin torch to the base image's build so pip never swaps in a different CUDA wheel
RUN TORCH_PIN="torch==$(python -c 'import torch; print(torch.__version__.split("+")[0])')" && \
    PIP_BREAK_SYSTEM_PACKAGES=1 pip install --no-cache-dir -r /tmp/requirements.txt "setuptools<81" "$TORCH_PIN" && \
    rm /tmp/requirements.txt

# tells the k8s_jobs.py bootstrap to skip `pip install`
ENV COLLIDE2V_DEPS_BAKED=1 \
    PYTHONUNBUFFERED=1
WORKDIR /code

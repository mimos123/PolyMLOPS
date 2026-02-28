FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Swap conflicting multipart for python-multipart required by ZenML server
RUN pip uninstall -y multipart || true && pip install python-multipart --quiet

# Fix evidently _pydantic_compat.py: pydantic 1.10.x has a pydantic.v1 compat
# module that makes evidently think pydantic v2 is installed. Use version number instead.
RUN python -c "\
f='/usr/local/lib/python3.10/site-packages/evidently/_pydantic_compat.py';\
c=open(f).read();\
c=c.replace('try:\\n    from pydantic import v1  # noqa\\n\\n    v = 2\\nexcept ImportError:\\n    v = 1','import pydantic as _pydantic\\nv = int(_pydantic.__version__.split(\\\".\\\")[0])');\
open(f,'w').write(c);\
print('evidently _pydantic_compat.py patched')" || true

COPY . .

# Create runtime directories
RUN mkdir -p data reports monitoring model_export

# Initialize ZenML
RUN zenml init || true

CMD ["bash"]

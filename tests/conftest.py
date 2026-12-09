import os

# Tests never download models. A test that needs a cached model fails loudly instead.
os.environ.setdefault("GLYPHPORTRAIT_OFFLINE", "1")

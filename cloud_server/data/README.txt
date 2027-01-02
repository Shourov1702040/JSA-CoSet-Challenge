Optional: put real files here (for example .onnx, .tflite or .safetensors models).
If this folder holds any other file than this one, the experiment caches those files on the edge servers
instead of generated packages. The cloud server sends them; nothing has to be copied to the Raspberry Pi.
Files larger than "cache_mib_per_edge" in cloud_config.json do not fit in an edge cache and are not used.

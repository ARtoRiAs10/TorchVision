# Security & OWASP checklist

Report via GitHub Security Advisories. All lesson data is synthetic; no dataset downloads in CI.

| OWASP 2021 | Control |
|---|---|
| A06 Supply chain | Model weights come only from pytorch.org via torchvision factories when explicitly requested; lessons use `weights=None` (no implicit downloads). Pickled checkpoints (`torch.load`) can execute code — prefer `weights_only=True`/safetensors for untrusted checkpoints in your own projects. |
| A03 Injection | Images are decoded by PIL/torchvision as data; no shell/eval. Uploading untrusted images in your apps: cap dimensions/pixels (decompression-bomb guard) before transforms. |
| Privacy | Synthetic shapes only in lessons; upstream notebooks use public datasets. |
| A05 Misconfiguration | No secrets/network in lessons or CI paths. |

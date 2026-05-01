# Rank Denoiser

This is an implementation of Rank Denoiser, a diffusion based method for approximating
QR decomposition of noisy matrices, for application in pre-trained model
dimensionality reduction.

This work has not yet bared fruit, but it serves as an intersting support for exploration.

The original article can be found [here](nielspichon.github.io/posts/rank-denoising)

## installation

```python3
pip install .
```

This code requires a single GPU with 24GB VRAM in the default configuration.


## Training

```python3
python rank_denoiser/main.py
```

You can create a new json config and point the trianing to it with `--config`.
You can also specify where the experiments should be saved with `--output`.

This project uses tensorboard for logging progress. Launch it
with `tensorboard --logdir experiments/` where `experiments/` is your output
folder.


## License

MIT License. See LICENSE

# ResNet-18 based on PyTorch

A manually implemented [ResNet-18](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) network under the PyTorch framework for the CIFAR-10 dataset.

## Directory Structure

```
├── data.py          # CIFAR-10 dataset loading and preprocessing
├── models.py        # Manual implementation of ResNet-18
├── train.py         # Training and evaluation pipeline
├── README.md        # Project documentation
├── checkpoints/     # Saved model checkpoints
└── logs/            # TensorBoard training logs
```

## Environment Setup

The implementation does not rely on any version-specific features and should work with most recent Python and PyTorch releases. The project was developed and tested with:

- Python 3.10.20
- PyTorch 2.12.0 + cu126
- Installation:
```bash
conda create -n resnet python==3.10.20
·····
conda activate resnet
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Usage

### Dataset Preparation
Download [CIFAR-10 dataset](https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz) and extract it to:
```
path/to/cifar-10-batches-py
```

### Training and Evaluation
Run the experiment script:
```bash
bash run_exp.sh
```
Two experiments will be executed on separate GPUs: one with residual connections and one without.

## Visualization
All training logs are stored in logs/. Launch TensorBoard with:
```
tensorboard --logdir logs
```

<table>
  <tr>
    <td align="center">
      <img src="assets/log_loss.png" width="100%">
      <br>
      <b>Logs for loss</b>
    </td>
    <td align="center">
      <img src="assets/log_acc.png" width="100%">
      <br>
      <b>Logs for accuracy</b>
    </td>
  </tr>
</table>
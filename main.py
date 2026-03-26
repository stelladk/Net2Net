"""
Net2Net using PyTorch

  @ Test in MNIST dataset
  1. Train a teacher network
  2. Train a student network (Net2Wider)
    - # of filters in 'conv1' layer [32->128]
  3. Random pad (Net2Wider baseline)
  4. Train a student network (Net2Deeper)
    - Insert a new layer after 'conv1' layer
  5. Random initialization (Net2Deeper baseline)

  NOTE: All parameters are fixed expect new weights from Net2Net.

Author: Kyunghyun Paeng

"""
import hashlib
import os
import zipfile
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from net2net import Net2Net

try:
    from torch.utils.tensorboard import SummaryWriter
    _TENSORBOARD = True
except ImportError:
    _TENSORBOARD = False

WEIGHT     = './teacher_weights.pt'
BATCH_SIZE = 256
NUM_EPOCHS = 100
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------------------
# Dataset classes
# ---------------------------------------------------------------------------

class _Dataset(Dataset):
    """Minimal dataset wrapper compatible with torch.utils.data.DataLoader."""
    def __init__(self, images, labels):
        # Store as float32 tensors so DataLoader collation requires no dtype conversion.
        self.images = torch.from_numpy(images)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class _MNIST:
    """Loads MNIST via torchvision, exposing .train/.test with flattened float32 images and one-hot labels."""
    num_classes = 10
    in_channels = 1
    img_h       = 28
    img_w       = 28

    def __init__(self):
        from torchvision import datasets
        import tempfile
        root  = tempfile.gettempdir()
        train = datasets.MNIST(root, train=True,  download=True)
        test  = datasets.MNIST(root, train=False, download=True)
        x_train = train.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        x_test  = test.data.numpy().reshape(-1, 784).astype(np.float32)  / 255.0
        y_train = np.eye(10)[train.targets.numpy()].astype(np.float32)
        y_test  = np.eye(10)[test.targets.numpy()].astype(np.float32)
        self.train = _Dataset(x_train, y_train)
        self.test  = _Dataset(x_test,  y_test)


class _NpyDataset:
    """Loads a custom dataset from .npy files.

    Expected file shapes:
      train_images / test_images : (N, H, W) grayscale or (N, H, W, C) color
      train_labels / test_labels : (N,) integer class indices

    Args:
        train_images_path: path to .npy file with training images
        train_labels_path: path to .npy file with training labels (integer indices)
        test_images_path:  path to .npy file with test images
        test_labels_path:  path to .npy file with test labels (integer indices)
        num_classes:       number of output classes (used for one-hot encoding)
        img_h, img_w:      spatial dimensions of each image
        in_channels:       number of channels (1 for grayscale, 3 for RGB)
    """
    def __init__(self, train_images_path, train_labels_path,
                 test_images_path, test_labels_path,
                 num_classes=10, img_h=28, img_w=28, in_channels=1):
        self.num_classes = num_classes
        self.img_h       = img_h
        self.img_w       = img_w
        self.in_channels = in_channels
        input_size = img_h * img_w * in_channels
        x_train = np.load(train_images_path).reshape(-1, input_size).astype(np.float32) / 255.0
        x_test  = np.load(test_images_path).reshape(-1, input_size).astype(np.float32) / 255.0
        y_train = np.eye(num_classes)[np.load(train_labels_path)].astype(np.float32)
        y_test  = np.eye(num_classes)[np.load(test_labels_path)].astype(np.float32)
        self.train = _Dataset(x_train, y_train)
        self.test  = _Dataset(x_test,  y_test)


class _NpyWebDataset:
    """Downloads a ZIP of .npy files from a URL and exposes the same .train/.test interface.

    Mirrors the NpyWebDataset logic from experimental_grow/tools/datasets.py but uses only
    numpy + requests (no extra dependencies), so it is framework-agnostic.

    The ZIP is expected to contain .npy files whose names encode their role:
      - files containing '_x' are data arrays
      - files containing '_y' are label arrays
      - files containing 'train' or 'valid' belong to the training split
      - files containing 'test' belong to the test split

    Data arrays may be stored as:
      (N, C, H, W) -> transposed to (N, H, W, C)
      (N, H, W)    -> expanded to   (N, H, W, 1)

    Labels are integer class indices and are converted to one-hot vectors.
    If the data max > 1.0 it is assumed to be uint8 [0-255] and normalized to [0,1].

    Subclasses must set NUM_CLASSES and call super().__init__(url, name).
    """

    NUM_CLASSES = 10  # override in subclasses
    DATA_KEY    = '_x'
    LABEL_KEY   = '_y'

    def __init__(self, url, name='', root='../data'):
        self.url  = url
        self.name = name if name else hashlib.sha256(url.encode()).hexdigest()
        self.root = Path(os.path.expanduser(root))

        extract_dir = self._download_and_extract()

        x_train, y_train = self._load_split(extract_dir, train=True)
        x_test,  y_test  = self._load_split(extract_dir, train=False)

        # x_train is (N, H, W, C) after _load_split normalises the layout.
        # Store spatial metadata so model builders can read them from the dataset.
        self.img_h       = x_train.shape[1]
        self.img_w       = x_train.shape[2]
        self.in_channels = x_train.shape[3]
        self.num_classes = self.NUM_CLASSES

        # Flatten spatial dims and normalize to [0,1].
        input_size = int(np.prod(x_train.shape[1:]))
        x_train = x_train.reshape(-1, input_size).astype(np.float32)
        x_test  = x_test.reshape(-1, input_size).astype(np.float32)
        if x_train.max() > 1.0:
            x_train /= 255.0
            x_test  /= 255.0

        # Convert integer labels (N,) -> one-hot (N, NUM_CLASSES).
        y_train = np.eye(self.NUM_CLASSES)[y_train.astype(int)].astype(np.float32)
        y_test  = np.eye(self.NUM_CLASSES)[y_test.astype(int)].astype(np.float32)

        self.train = _Dataset(x_train, y_train)
        self.test  = _Dataset(x_test,  y_test)

    def _download_and_extract(self):
        self.root.mkdir(parents=True, exist_ok=True)
        zip_path    = self.root / f'{self.name}.zip'
        extract_dir = self.root / f'{self.name}_extracted'

        if not zip_path.exists():
            print(f'Downloading {self.name}...')
            r = requests.get(self.url, stream=True)
            r.raise_for_status()
            with open(zip_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        if not extract_dir.exists():
            print(f'Extracting {self.name}...')
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(extract_dir)

        return extract_dir

    def _load_split(self, extract_dir, train=True):
        files    = list(extract_dir.rglob('*.npy'))
        prefixes = ['train', 'valid'] if train else ['test']

        data_files  = sorted([f for f in files if self.DATA_KEY  in f.name and any(p in f.name for p in prefixes)])
        label_files = sorted([f for f in files if self.LABEL_KEY in f.name and any(p in f.name for p in prefixes)])

        split_name = 'train' if train else 'test'
        assert len(data_files) == len(label_files) > 0, \
            f'No matching .npy files found for {split_name} split in {extract_dir}'

        data   = np.concatenate([np.load(f) for f in data_files],  axis=0)
        labels = np.concatenate([np.load(f) for f in label_files], axis=0)

        # Normalise layout to (N, H, W, C).
        if data.ndim == 4:    # (N, C, H, W) -> (N, H, W, C)
            data = np.transpose(data, (0, 2, 3, 1))
        elif data.ndim == 3:  # (N, H, W) grayscale -> (N, H, W, 1)
            data = data[..., np.newaxis]

        return data, labels


class AddNIST(_NpyWebDataset):
    """Addition of two MNIST digits — 20 classes (sums 0..18, capped at 19)."""
    NUM_CLASSES = 20
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/24574354/versions/1', name='AddNIST')


class MultNIST(_NpyWebDataset):
    """Multiplication of two MNIST digits — 10 classes."""
    NUM_CLASSES = 10
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/24574678/versions/1', name='MultNIST')


class CIFARTile(_NpyWebDataset):
    """2x2 tiled CIFAR images — 4 classes."""
    NUM_CLASSES = 4
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/24551539/versions/1', name='CIFARTile')


class LanguageASPELL(_NpyWebDataset):
    """Spell-checking language dataset — 10 classes."""
    NUM_CLASSES = 10
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/24574729/versions/1', name='LanguageASPELL')


class Gutenberg(_NpyWebDataset):
    """Gutenberg text dataset — 6 classes."""
    NUM_CLASSES = 6
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/24574753/versions/1', name='Gutenberg')

class GeoClassing(_NpyWebDataset):
    """Geographical image classification — 10 classes."""
    NUM_CLASSES = 10
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/24050256/versions/3', name='GeoClassing')


class Chesseract(_NpyWebDataset):
    """Chess board state recognition — 3 classes."""
    NUM_CLASSES = 3
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/24118743/versions/2', name='Chesseract')


class GameOfLife(_NpyWebDataset):
    """Conway's Game of Life next-state prediction — 25 classes."""
    NUM_CLASSES = 25
    def __init__(self):
        super().__init__(url='https://data.ncl.ac.uk/ndownloader/articles/30000835/versions/1', name='GameOfLife')


# Active dataset — swap this line to run on any other dataset.
# All models read in_channels, img_h, img_w, num_classes from this object,
# so no other changes are needed when switching datasets.
dataset = MultNIST()


# ---------------------------------------------------------------------------
# Network builders
# PyTorch Conv2d stores weights as (out, in, kH, kW).
# net2net.py operates on (kH, kW, in, out) — use the helpers below to convert.
# ---------------------------------------------------------------------------

class _TeacherNet(nn.Module):
    """Baseline CNN: conv1(32)->pool->conv2(64)->pool->fc1(1024)->fc2(num_classes)."""
    def __init__(self, in_channels=1, img_h=28, img_w=28, num_classes=10):
        super().__init__()
        self.in_channels = in_channels
        self.img_h       = img_h
        self.img_w       = img_w
        # padding=2 on a 5x5 kernel gives 'same' padding, matching the original slim conv2d default.
        self.conv1 = nn.Conv2d(in_channels, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32,          64, 5, padding=2)
        # After two 2x2 max-pools: spatial size halved twice, so H//4 * W//4 * 64.
        self.fc1   = nn.Linear((img_h // 4) * (img_w // 4) * 64, 1024)
        self.fc2   = nn.Linear(1024, num_classes)

    def forward(self, x):
        # Dataset images arrive flattened (N, H*W*C); reshape to (N, C, H, W) for conv layers.
        x = x.view(-1, self.in_channels, self.img_h, self.img_w)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        # fc2 returns raw logits — no softmax here. CrossEntropyLoss applies it internally.
        return self.fc2(x)


class _WiderNet(nn.Module):
    """Net2Wider student: conv1 expanded to new_width filters."""
    def __init__(self, new_width=128, in_channels=1, img_h=28, img_w=28, num_classes=10):
        super().__init__()
        self.in_channels = in_channels
        self.img_h       = img_h
        self.img_w       = img_w
        self.conv1 = nn.Conv2d(in_channels, new_width, 5, padding=2)
        # conv2's in_channels must match new_width; out stays at 64.
        self.conv2 = nn.Conv2d(new_width,          64, 5, padding=2)
        self.fc1   = nn.Linear((img_h // 4) * (img_w // 4) * 64, 1024)
        self.fc2   = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = x.view(-1, self.in_channels, self.img_h, self.img_w)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class _DeeperNet(nn.Module):
    """Net2Deeper student: conv1_new inserted after conv1."""
    def __init__(self, in_channels=1, img_h=28, img_w=28, num_classes=10):
        super().__init__()
        self.in_channels = in_channels
        self.img_h       = img_h
        self.img_w       = img_w
        self.conv1     = nn.Conv2d(in_channels, 32, 5, padding=2)
        # New layer inserted here — seeded with identity weights.
        self.conv1_new = nn.Conv2d(32,          32, 5, padding=2)
        self.conv2     = nn.Conv2d(32,          64, 5, padding=2)
        self.fc1       = nn.Linear((img_h // 4) * (img_w // 4) * 64, 1024)
        self.fc2       = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = x.view(-1, self.in_channels, self.img_h, self.img_w)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv1_new(x))
        x = F.max_pool2d(x, 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ---------------------------------------------------------------------------
# Weight conversion helpers
# net2net.py uses (kH, kW, in, out) for conv and (in, out) for fc.
# PyTorch uses  (out, in, kH, kW) for conv and (out, in) for fc.
# ---------------------------------------------------------------------------

def _get_conv_weights(layer):
    """Return conv weights in net2net format: (kH, kW, in, out)."""
    w = layer.weight.detach().cpu().numpy()  # (out, in, kH, kW)
    b = layer.bias.detach().cpu().numpy()    # (out,)
    return np.transpose(w, (2, 3, 1, 0)), b


def _set_conv_weights(layer, w, b):
    """Set conv weights from net2net format: (kH, kW, in, out)."""
    w_pt = np.transpose(w, (3, 2, 0, 1)).copy()  # -> (out, in, kH, kW)
    # .float() casts float64 (net2net default) -> float32 (PyTorch default)
    layer.weight.data = torch.from_numpy(w_pt).float().to(layer.weight.device)
    layer.bias.data   = torch.from_numpy(b.copy()).float().to(layer.bias.device)


def _get_fc_weights(layer):
    """Return fc weights in net2net format: (in, out)."""
    w = layer.weight.detach().cpu().numpy()  # (out, in)
    b = layer.bias.detach().cpu().numpy()    # (out,)
    return w.T, b


def _set_fc_weights(layer, w, b):
    """Set fc weights from net2net format: (in, out)."""
    # .float() casts float64 (net2net default) -> float32 (PyTorch default)
    layer.weight.data = torch.from_numpy(w.T.copy()).float().to(layer.weight.device)
    layer.bias.data   = torch.from_numpy(b.copy()).float().to(layer.bias.device)


def _load_teacher_weights(student):
    """Load teacher checkpoint into student, skipping layers with mismatched shapes.

    This replaces two TF1 mechanisms:
      - the 'restore=False' flag on individual slim layers (for conv1_new which didn't
        exist in the teacher, or for conv1/conv2 whose shapes changed after widening)
      - the VARIABLES_TO_RESTORE collection + scoped Saver that excluded those layers

    Instead, we simply filter the teacher state dict to keys whose tensor shapes match
    the student. Absent keys (conv1_new) and resized keys (conv1/conv2 after widening)
    are silently skipped, leaving those layers at their current (random or identity) init.
    """
    teacher_state = torch.load(WEIGHT, map_location='cpu')
    student_state = student.state_dict()
    # Only restore keys that exist in the student with the same shape.
    compatible = {k: v for k, v in teacher_state.items()
                  if k in student_state and v.shape == student_state[k].shape}
    student_state.update(compatible)
    student.load_state_dict(student_state)


# ---------------------------------------------------------------------------
# Training helper
# ---------------------------------------------------------------------------

def _train(model, label, log_dir):
    """Run MAX_ITER gradient steps, printing accuracy every 100 steps.

    Replaces the TF1 sess.run(train_op, feed_dict=...) loop with a standard
    PyTorch GradientTape equivalent: zero_grad -> forward -> loss -> backward -> step.
    """
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # CrossEntropyLoss = log_softmax + NLLLoss. Replaces the original:
    #   y_conv = tf.nn.softmax(net)
    #   cross_entropy = -sum(y_ * log(y_conv))
    # It expects integer class indices as targets, not one-hot vectors.
    loss_fn    = nn.CrossEntropyLoss()
    writer     = SummaryWriter(log_dir) if _TENSORBOARD else None
    # shuffle=True re-randomises order each epoch; drop_last avoids a tiny final batch.
    train_loader = DataLoader(dataset.train, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    test_loader  = DataLoader(dataset.test,  batch_size=BATCH_SIZE, shuffle=False)

    print(f'{label}...')
    for epoch in range(NUM_EPOCHS):
        # Inner loop: one gradient step per batch, covering all training samples once.
        model.train()
        for x, y_onehot in train_loader:
            x = x.to(DEVICE)
            # Labels are stored as one-hot; CrossEntropyLoss needs integer class indices.
            y = y_onehot.argmax(dim=1).to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        # Evaluate once per epoch on the full test set.
        # model.eval() disables dropout / batchnorm running-stats updates during eval.
        # model.train() is called at the top of the next epoch.
        model.eval()
        total, correct, total_loss = 0, 0, 0.0
        with torch.no_grad():  # disable gradient tracking for inference
            for x_test, y_test_onehot in test_loader:
                x_test = x_test.to(DEVICE)
                y_test = y_test_onehot.argmax(dim=1).to(DEVICE)
                logits = model(x_test)
                total_loss += loss_fn(logits, y_test).item() * len(x_test)
                correct    += (logits.argmax(dim=1) == y_test).sum().item()
                total      += len(x_test)
        acc      = correct / total
        loss_val = total_loss / total
        if writer:
            writer.add_scalar('loss', loss_val, epoch)
            writer.add_scalar('acc',  acc,      epoch)
        if epoch % 10 == 0 or epoch == NUM_EPOCHS-1:
            print(f'[Epoch: {epoch}/{NUM_EPOCHS}] Validation Accuracy : {acc:.4f}')

    if writer:
        writer.close()


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def _ds_kwargs():
    """Return the dataset shape/class kwargs shared by all model constructors."""
    return dict(
        in_channels=dataset.in_channels,
        img_h=dataset.img_h,
        img_w=dataset.img_w,
        num_classes=dataset.num_classes,
    )


def train_a_teacher_network():
    model = _TeacherNet(**_ds_kwargs())
    _train(model, 'Teacher Network', './logs')
    # state_dict() is a plain dict of {layer_name: tensor}. Replaces tf.train.Saver
    # which saved a TF1 checkpoint (.meta + .index + .data files).
    torch.save(model.state_dict(), WEIGHT)


def train_a_student_network_wider():
    new_width = 128

    # Load teacher and extract conv1/conv2 weights for the Net2Wider transformation.
    teacher = _TeacherNet(**_ds_kwargs()).to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    n2n = Net2Net()
    w1, b1 = _get_conv_weights(teacher.conv1)
    w2, b2 = _get_conv_weights(teacher.conv2)
    nw1, nb1, nw2 = n2n.wider(w1, b1, w2, new_width, True)

    student = _WiderNet(new_width, **_ds_kwargs())
    # Restore fc1/fc2 from teacher (same shapes); conv1/conv2 are set manually below.
    _load_teacher_weights(student)
    _set_conv_weights(student.conv1, nw1, nb1)
    _set_conv_weights(student.conv2, nw2, b2)   # b2 unchanged
    _train(student, 'Net2Wider', './logs-wider')


def train_a_student_network_wider_rand_pad():
    new_width = 128

    teacher = _TeacherNet(**_ds_kwargs()).to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    n2n = Net2Net()
    w1, b1 = _get_conv_weights(teacher.conv1)
    w2, b2 = _get_conv_weights(teacher.conv2)
    nw1, nb1, nw2 = n2n.wider_rand(w1, b1, w2, new_width)

    student = _WiderNet(new_width, **_ds_kwargs())
    _load_teacher_weights(student)
    _set_conv_weights(student.conv1, nw1, nb1)
    _set_conv_weights(student.conv2, nw2, b2)
    _train(student, 'Net2Wider Baseline (Rand pad)', './logs-wider-rand')


def train_a_student_network_deeper():
    # Step 1: compute identity weights for the new layer from teacher's conv1 kernel.
    teacher = _TeacherNet(**_ds_kwargs()).to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    n2n = Net2Net()
    w1, _ = _get_conv_weights(teacher.conv1)
    new_w, new_b = n2n.deeper(w1, True)  # identity kernel: (5,5,conv1_out,conv1_out)

    # Step 2: build deeper student. _load_teacher_weights restores conv1, conv2,
    # fc1, fc2 (all match). conv1_new is absent from the checkpoint so it keeps
    # its default random init until we overwrite it below.
    student = _DeeperNet(**_ds_kwargs())
    _load_teacher_weights(student)

    # Step 3: seed conv1_new with the identity kernel so the student starts
    # function-equivalent to the teacher.
    _set_conv_weights(student.conv1_new, new_w, new_b)
    _train(student, 'Net2Deeper', './logs-deeper')


def train_a_student_network_deeper_rand_init():
    # Baseline: same deeper architecture but conv1_new keeps random init.
    teacher = _TeacherNet(**_ds_kwargs()).to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    student = _DeeperNet(**_ds_kwargs())
    _load_teacher_weights(student)
    # conv1_new intentionally left with random weights — no identity seeding.
    _train(student, 'Net2Deeper Baseline (Rand init)', './logs-deeper-rand')


if __name__ == '__main__':
    # 1. Train a teacher network
    train_a_teacher_network()
    # 2. Train a student network (Net2Wider)
    train_a_student_network_wider()
    # 3. Random pad (Net2Wider baseline)
    train_a_student_network_wider_rand_pad()
    # 4. Train a student network (Net2Deeper)
    train_a_student_network_deeper()
    # 5. Random initialization (Net2Deeper baseline)
    train_a_student_network_deeper_rand_init()

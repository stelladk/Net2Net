"""
Net2Deeper experiments on a ResNet teacher network.

For residual architectures, Net2Deeper works differently from plain CNNs:
  - Plain CNN (net2net.py): insert an identity-kernel conv layer
  - ResNet: append a new ResBlock whose residual path is zeroed out

A residual block computes: output = relu(F(x) + shortcut(x))
Setting the last BN's learnable scale (gamma) to zero makes F(x) = 0,
so the block passes its input unchanged: output = relu(0 + x) = x.
This holds because features entering the new block are non-negative
(all prior blocks end with ReLU), so relu(x) = x.

Experiments:
  1. Teacher: ResNet with stages [2, 2] blocks
  2. Net2Deeper student: stage 0 deepened to [3, 2], new block zero-init
"""
import tempfile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from resnet import ResBlock, ResNet

try:
    from torch.utils.tensorboard import SummaryWriter
    _TENSORBOARD = True
except ImportError:
    _TENSORBOARD = False

WEIGHT     = './teacher_resnet_weights.pt'
BATCH_SIZE = 256
NUM_EPOCHS = 20
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_loaders():
    """Return MNIST train and test DataLoaders.

    ToTensor() converts PIL images to (C, H, W) float tensors in [0, 1].
    Normalize() standardises with MNIST's per-channel mean and std.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),  # MNIST mean / std
    ])
    root = tempfile.gettempdir()
    train_ds = datasets.MNIST(root, train=True,  download=True, transform=transform)
    test_ds  = datasets.MNIST(root, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Net2Deeper for ResNets
# ---------------------------------------------------------------------------

def zero_init_resblock(block):
    """Zero-initialize a ResBlock so it starts as an identity mapping.

    A residual block computes:
        output = relu(BN2(conv2(relu(BN1(conv1(x))))) + shortcut(x))

    Setting BN2's learnable scale (γ) and shift (β) to zero makes the
    residual term vanish for any input:
        BN2(...) = γ * normalized + β = 0

    So the block reduces to:
        output = relu(0 + shortcut(x)) = relu(x) = x
    (the last equality holds because features are non-negative after each
    prior block's output ReLU, so relu(x) = x at this point.)

    Note: conv1 and conv2 weights are left at their random init — they
    are irrelevant because BN2 gates the entire residual path to zero.
    """
    with torch.no_grad():
        block.bn2.weight.zero_()  # γ = 0 zeros the residual path
        block.bn2.bias.zero_()    # β = 0 (no additive shift either)
    return block


def build_deeper_student(teacher, stage_idx):
    """Return a new ResNet with one extra block appended to the given stage.

    Why append rather than insert?
    Appending adds a new key (e.g. stages.0.2.*) while leaving all existing
    keys unchanged (stages.0.0.*, stages.0.1.*). This means teacher weights
    can be copied by exact key match with no remapping.

    Inserting in the middle would shift all subsequent block indices and
    require manual key remapping.

    Args:
        teacher:    the trained ResNet teacher
        stage_idx:  which stage to deepen (0-indexed)

    Returns:
        A new ResNet with the extra block zero-initialized.
    """
    # Read the teacher's architecture from its own parameters.
    old_blocks_per_stage = [len(stage) for stage in teacher.stages]
    stage_channels       = tuple(stage[-1].conv2.out_channels for stage in teacher.stages)
    in_channels          = teacher.stem[0].in_channels
    num_classes          = teacher.fc.out_features

    # Build student with one more block in the target stage.
    new_blocks_per_stage = list(old_blocks_per_stage)
    new_blocks_per_stage[stage_idx] += 1

    student = ResNet(
        in_channels=in_channels,
        num_classes=num_classes,
        stage_channels=stage_channels,
        blocks_per_stage=tuple(new_blocks_per_stage),
    )

    # Copy all teacher weights whose key and shape both match.
    # The new block's keys don't exist in the teacher, so they are skipped,
    # leaving the new block at its default random initialization until
    # zero_init_resblock overwrites bn2 below.
    teacher_state = teacher.state_dict()
    student_state = student.state_dict()
    compatible = {k: v for k, v in teacher_state.items()
                  if k in student_state and v.shape == student_state[k].shape}
    student_state.update(compatible)
    student.load_state_dict(student_state)

    # Zero-init the new (last) block so the student starts function-equivalent
    # to the teacher.
    zero_init_resblock(student.stages[stage_idx][-1])

    return student


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _train(model, label, log_dir, train_loader, test_loader):
    """Standard PyTorch epoch + batch training loop."""
    model     = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn   = nn.CrossEntropyLoss()
    writer    = SummaryWriter(log_dir) if _TENSORBOARD else None

    print(f'\n{label}')
    for epoch in range(NUM_EPOCHS):
        # --- training pass: one gradient step per batch ---
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()

        # --- evaluation pass: accumulate over all test batches ---
        model.eval()
        total, correct, total_loss = 0, 0, 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y        = x.to(DEVICE), y.to(DEVICE)
                logits       = model(x)
                total_loss  += loss_fn(logits, y).item() * len(x)
                correct     += (logits.argmax(1) == y).sum().item()
                total       += len(x)
        acc = correct / total
        if writer:
            writer.add_scalar('acc',  acc,              epoch)
            writer.add_scalar('loss', total_loss/total,  epoch)
        if epoch % 5 == 0 or epoch == NUM_EPOCHS - 1:
            print(f'  [Epoch {epoch+1:3d}/{NUM_EPOCHS}] Accuracy: {acc:.4f}')

    if writer:
        writer.close()
    return model


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def train_teacher(train_loader, test_loader):
    """Train a baseline ResNet teacher with 2+2 blocks and save its weights."""
    model = ResNet(
        in_channels=1, num_classes=10,
        stage_channels=(64, 128), blocks_per_stage=(2, 2),
    )
    model = _train(model, 'Teacher  [stages: 2+2 blocks]',
                   './logs-resnet-teacher', train_loader, test_loader)
    torch.save(model.state_dict(), WEIGHT)
    return model


def train_deeper_student(teacher, train_loader, test_loader):
    """Net2Deeper: append a zero-initialized block to stage 0.

    The student starts function-equivalent to the teacher (the new block
    computes identity via zero BN2) and gains extra representational
    capacity as training proceeds.
    """
    student = build_deeper_student(teacher, stage_idx=0)
    _train(student,
           'Net2Deeper  [stages: 3+2 blocks, zero-init new block]',
           './logs-resnet-deeper', train_loader, test_loader)


if __name__ == '__main__':
    train_loader, test_loader = get_loaders()

    # 1. Train the teacher and save its weights.
    teacher = train_teacher(train_loader, test_loader)

    # Reload from disk so the student experiment starts from a clean checkpoint.
    teacher = ResNet(in_channels=1, num_classes=10,
                     stage_channels=(64, 128), blocks_per_stage=(2, 2))
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))

    # 2. Net2Deeper student (function-equivalent start via zero BN2 init).
    train_deeper_student(teacher, train_loader, test_loader)

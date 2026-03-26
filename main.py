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
from net2net import Net2Net

try:
    from torch.utils.tensorboard import SummaryWriter
    _TENSORBOARD = True
except ImportError:
    _TENSORBOARD = False

WEIGHT     = './teacher_weights.pt'
BATCH_SIZE = 50
MAX_ITER   = 1000
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------------------
# Dataset classes
# ---------------------------------------------------------------------------

class _Dataset:
    """Minimal dataset wrapper exposing next_batch()."""
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
        self._index = 0

    def next_batch(self, batch_size):
        start = self._index
        self._index += batch_size
        if self._index > len(self.images):
            # Reshuffle and wrap around when the epoch ends.
            perm = np.random.permutation(len(self.images))
            self.images = self.images[perm]
            self.labels = self.labels[perm]
            self._index = batch_size
            start = 0
        return self.images[start:self._index], self.labels[start:self._index]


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

MAX_ITER = 1000
TEST_ITER = 500
mnist = input_data.read_data_sets('MNIST_data', one_hot=True)

def train_a_student_network_deeper():
    new_w1, new_b1 = tf_net2deeper(MODEL, WEIGHT, 'conv1')
    with tf.Graph().as_default():
        with tf.Session(config=tf.ConfigProto(allow_soft_placement=True)) as sess:
            x = tf.placeholder(tf.float32, shape=[None, 784])
            y_ = tf.placeholder(tf.float32, shape=[None, 10])
            x_image = tf.reshape(x, [-1,28,28,1])
            net = ops.conv2d(x_image, 32, [5, 5], scope='conv1')
            net = ops.conv2d(net, 32, [5, 5], scope='conv1_new', initializer='constant', weights=new_w1, bias=new_b1, restore=False)
            net = ops.max_pool(net, [2, 2], scope='pool1')
            net = ops.conv2d(net, 64, [5, 5], scope='conv2')
            net = ops.max_pool(net, [2, 2], scope='pool2')
            net = ops.flatten(net, scope='pool2_flat')
            net = ops.fc(net, 1024, scope='fc1')
            net = ops.fc(net, 10, activation=None, scope='fc2')
            y_conv = tf.nn.softmax(net)
            cross_entropy = tf.reduce_mean(-tf.reduce_sum(y_ * tf.log(y_conv), axis=[1]))
            model = tf.train.AdamOptimizer(1e-4).minimize(cross_entropy)
            correct_prediction = tf.equal(tf.argmax(y_conv,1), tf.argmax(y_,1))
            accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))
            tf.summary.scalar('loss', cross_entropy)
            tf.summary.scalar('acc', accuracy)
            merged = tf.summary.merge_all()
            saver = tf.train.Saver()
            writer = tf.summary.FileWriter('./logs-deeper', sess.graph)
            sess.run(tf.global_variables_initializer())
            variables_to_restore = tf.get_collection(variables.VARIABLES_TO_RESTORE)
            saver = tf.train.Saver(variables_to_restore)
            saver.restore(sess, WEIGHT)
            print('Net2Deeper...')
            for i in range(MAX_ITER):
                batch = mnist.train.next_batch(BATCH_SIZE)
                sess.run(model, feed_dict={x: batch[0], y_: batch[1]})
                if i % 100 == 0:
                    summary_str, acc = sess.run([merged, accuracy], feed_dict={x: mnist.test.images, y_: mnist.test.labels})
                    writer.add_summary(summary_str, i)
                    print('[Iter: {}] Validation Accuracy : {:.4f}'.format(i,acc))

def train_a_student_network_deeper_rand_init():
    with tf.Graph().as_default():
        with tf.Session(config=tf.ConfigProto(allow_soft_placement=True)) as sess:
            x = tf.placeholder(tf.float32, shape=[None, 784])
            y_ = tf.placeholder(tf.float32, shape=[None, 10])
            x_image = tf.reshape(x, [-1,28,28,1])
            net = ops.conv2d(x_image, 32, [5, 5], scope='conv1', stddev=0.1, bias=0.1)
            net = ops.conv2d(net, 32, [5, 5], scope='conv1_new', stddev=0.1, bias=0.1, restore=False)
            net = ops.max_pool(net, [2, 2], scope='pool1')
            net = ops.conv2d(net, 64, [5, 5], scope='conv2', stddev=0.1, bias=0.1)
            net = ops.max_pool(net, [2, 2], scope='pool2')
            net = ops.flatten(net, scope='pool2_flat')
            net = ops.fc(net, 1024, scope='fc1', stddev=0.1, bias=0.1)
            net = ops.fc(net, 10, activation=None, scope='fc2', stddev=0.1, bias=0.1)
            y_conv = tf.nn.softmax(net)
            cross_entropy = tf.reduce_mean(-tf.reduce_sum(y_ * tf.log(y_conv), axis=[1]))
            model = tf.train.AdamOptimizer(1e-4).minimize(cross_entropy)
            correct_prediction = tf.equal(tf.argmax(y_conv,1), tf.argmax(y_,1))
            accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))
            tf.summary.scalar('loss', cross_entropy)
            tf.summary.scalar('acc', accuracy)
            merged = tf.summary.merge_all()
            saver = tf.train.Saver()
            writer = tf.summary.FileWriter('./logs-deeper-rand', sess.graph)
            sess.run(tf.global_variables_initializer())
            variables_to_restore = tf.get_collection(variables.VARIABLES_TO_RESTORE)
            saver = tf.train.Saver(variables_to_restore)
            saver.restore(sess, WEIGHT)
            print('Net2Deeper Baseline (Rand init)...')
            for i in range(MAX_ITER):
                batch = mnist.train.next_batch(BATCH_SIZE)
                sess.run(model, feed_dict={x: batch[0], y_: batch[1]})
                if i % 100 == 0:
                    summary_str, acc = sess.run([merged, accuracy], feed_dict={x: mnist.test.images, y_: mnist.test.labels})
                    writer.add_summary(summary_str, i)
                    print('[Iter: {}] Validation Accuracy : {:.4f}'.format(i,acc))
# Use MNIST by default. To switch to any web dataset, replace with e.g.:
#   mnist = AddNIST()
# Note: the network architecture below is sized for MNIST (28x28, 10 classes).
# If you switch datasets update the model builders (input size, num_classes) accordingly.
mnist = MultNIST()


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
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # CrossEntropyLoss = log_softmax + NLLLoss. Replaces the original:
    #   y_conv = tf.nn.softmax(net)
    #   cross_entropy = -sum(y_ * log(y_conv))
    # It expects integer class indices as targets, not one-hot vectors.
    loss_fn = nn.CrossEntropyLoss()
    writer  = SummaryWriter(log_dir) if _TENSORBOARD else None

    print(f'{label}...')
    for i in range(MAX_ITER):
        x_np, y_np = mnist.train.next_batch(BATCH_SIZE)
        x = torch.from_numpy(x_np).to(DEVICE)
        # Dataset stores one-hot labels; convert to class indices for CrossEntropyLoss.
        y = torch.from_numpy(y_np).argmax(dim=1).to(DEVICE)

        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

        if i % 100 == 0 or i == MAX_ITER-1:
            # model.eval() disables dropout / batchnorm running-stats updates during eval.
            # model.train() re-enables them afterwards.
            model.eval()
            with torch.no_grad():  # disable gradient tracking for inference
                x_test = torch.from_numpy(mnist.test.images).to(DEVICE)
                y_test = torch.from_numpy(mnist.test.labels).argmax(dim=1).to(DEVICE)
                logits = model(x_test)
                acc      = (logits.argmax(dim=1) == y_test).float().mean().item()
                loss_val = loss_fn(logits, y_test).item()
            model.train()
            if writer:
                writer.add_scalar('loss', loss_val, i)
                writer.add_scalar('acc',  acc,      i)
            print(f'[Iter: {i}] Validation Accuracy : {acc:.4f}')

    if writer:
        writer.close()


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def train_a_teacher_network():
    model = _TeacherNet()
    _train(model, 'Teacher Network', './logs')
    # state_dict() is a plain dict of {layer_name: tensor}. Replaces tf.train.Saver
    # which saved a TF1 checkpoint (.meta + .index + .data files).
    torch.save(model.state_dict(), WEIGHT)


def train_a_student_network_wider():
    new_width = 128

    # Load teacher and extract conv1/conv2 weights for the Net2Wider transformation.
    teacher = _TeacherNet().to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    n2n = Net2Net()
    w1, b1 = _get_conv_weights(teacher.conv1)  # (5,5,1,32)
    w2, b2 = _get_conv_weights(teacher.conv2)  # (5,5,32,64)
    nw1, nb1, nw2 = n2n.wider(w1, b1, w2, new_width, True)

    student = _WiderNet(new_width)
    # Restore fc1/fc2 from teacher (same shapes); conv1/conv2 are set manually below.
    _load_teacher_weights(student)
    _set_conv_weights(student.conv1, nw1, nb1)
    _set_conv_weights(student.conv2, nw2, b2)   # b2 unchanged
    _train(student, 'Net2Wider', './logs-wider')


def train_a_student_network_wider_rand_pad():
    new_width = 128

    teacher = _TeacherNet().to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    n2n = Net2Net()
    w1, b1 = _get_conv_weights(teacher.conv1)
    w2, b2 = _get_conv_weights(teacher.conv2)
    nw1, nb1, nw2 = n2n.wider_rand(w1, b1, w2, new_width)

    student = _WiderNet(new_width)
    _load_teacher_weights(student)
    _set_conv_weights(student.conv1, nw1, nb1)
    _set_conv_weights(student.conv2, nw2, b2)
    _train(student, 'Net2Wider Baseline (Rand pad)', './logs-wider-rand')


def train_a_student_network_deeper():
    # Step 1: compute identity weights for the new layer from teacher's conv1 kernel.
    teacher = _TeacherNet().to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    n2n = Net2Net()
    w1, _ = _get_conv_weights(teacher.conv1)  # (5,5,1,32)
    new_w, new_b = n2n.deeper(w1, True)       # identity: (5,5,32,32)

    # Step 2: build deeper student. _load_teacher_weights restores conv1, conv2,
    # fc1, fc2 (all match). conv1_new is absent from the checkpoint so it keeps
    # its default random init until we overwrite it below.
    student = _DeeperNet()
    _load_teacher_weights(student)

    # Step 3: seed conv1_new with the identity kernel so the student starts
    # function-equivalent to the teacher.
    _set_conv_weights(student.conv1_new, new_w, new_b)
    _train(student, 'Net2Deeper', './logs-deeper')


def train_a_student_network_deeper_rand_init():
    # Baseline: same deeper architecture but conv1_new keeps random init.
    teacher = _TeacherNet().to('cpu')
    teacher.load_state_dict(torch.load(WEIGHT, map_location='cpu'))
    student = _DeeperNet()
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

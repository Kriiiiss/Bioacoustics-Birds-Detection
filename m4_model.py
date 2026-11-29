"""Context models over the 4 clips [t-3, t-2, t-1, t]; only clip t is predicted.

Shared-encoder models (default, ``--encoder m2``):

ContextCNN (M4) uses the M1/M2 architecture (model.ImprovedBirdCNN) as the clip encoder and as the classifier
of clip t. Only the architecture is shared: the CNN starts from new random weights and is trained with the
context layers; no trained M1/M2 checkpoint is loaded. Each real clip is encoded once into frequency-aware frame
features; clip t is classified from its frames by the CNN's temporal-attention head, and every clip's frames,
averaged over time, go through an LSTM cell (a padded step keeps the previous state). The final state gives a
correction that is added to the CNN's logits of clip t only when at least one earlier clip is real:
    logits = CNN_logits(t) + has_history * correction(state).
The correction layer is initialized to zero, so at the start of training the model computes exactly what its
randomly initialized CNN computes. With context disabled every sequence lacks history and the model has
exactly the M2 architecture: the "no history" control.

GatedContextCNN (M5) adds a learned per-output gate g in [0, 1], computed from the history state and the
embedding of clip t, that scales the correction:
    logits = CNN_logits(t) + has_history * g * correction(state).

Earlier models (``--encoder clip``; kept to reproduce earlier results):

CNNLSTM uses ClipEncoder (four conv blocks, mean over frequency, then max+mean pooling over time). The 4 clip
embeddings go through an LSTM cell, and the final state feeds the known and Unknown heads. GatedCNNLSTM mixes
the current-clip-only state with the history state: h = (1 - g) * h_current + g * h_history.

All encoders run only on real (unmasked) clips so padding does not enter BatchNorm.
"""
import torch
import torch.nn as nn

from model import ImprovedBirdCNN, conv_block


def masked_lstm(cell, e, mask, hidden):
    """Run an LSTM cell over e (B, L, D), keeping the previous state at padded steps; returns (B, hidden)."""
    h = e.new_zeros(e.shape[0], hidden)
    c = torch.zeros_like(h)
    for t in range(mask.shape[1]):
        h_new, c_new = cell(e[:, t], (h, c))
        keep = mask[:, t, None]
        h, c = torch.where(keep, h_new, h), torch.where(keep, c_new, c)
    return h


class ContextCNN(nn.Module):
    def __init__(self, n_known, hidden=256, dropout=0.3):
        super().__init__()
        self.cnn = ImprovedBirdCNN(n_known, dropout=dropout)
        embed_dim = self.cnn.frame_scores.in_channels
        self.cell = nn.LSTMCell(embed_dim, hidden)
        self.hidden = hidden
        self.dropout = nn.Dropout(dropout)
        self.correction = nn.Linear(hidden, n_known + 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.n_known = n_known

    def encode(self, x, mask):
        """-> M2 logits of clip t (B, K+1), history state (B, hidden), clip t embedding, has_history (B, 1)."""
        B, L = mask.shape
        h = self.cnn.frames(x[mask].unsqueeze(1))
        frames = h.new_zeros(B, L, *h.shape[1:])
        frames[mask] = h
        base = torch.cat(self.cnn.classify(frames[:, -1]), dim=1)
        e = frames.mean(-1)                         # (B, L, 128); padded slots stay zero
        state = masked_lstm(self.cell, e, mask, self.hidden)
        has_history = mask[:, :-1].any(1, keepdim=True).to(base.dtype)
        return base, state, e[:, -1], has_history

    def split(self, logits):
        return logits[:, :self.n_known], logits[:, self.n_known:]

    def forward(self, x, mask):
        base, state, _, has_history = self.encode(x, mask)
        return self.split(base + has_history * self.correction(self.dropout(state)))


class GatedContextCNN(ContextCNN):
    def __init__(self, n_known, hidden=256, dropout=0.3):
        super().__init__(n_known, hidden=hidden, dropout=dropout)
        self.gate = nn.Linear(hidden + self.cell.input_size, n_known + 1)

    def forward(self, x, mask, return_gate=False):
        base, state, current, has_history = self.encode(x, mask)
        g = torch.sigmoid(self.gate(torch.cat((state, current), dim=1)))
        known, unknown = self.split(base + has_history * g * self.correction(self.dropout(state)))
        if return_gate:
            return known, unknown, g
        return known, unknown


class ClipEncoder(nn.Module):
    """Clip-level CNN: (N, 1, 128, 500) log-mel -> (N, 256) embedding."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv_block(1, 16, 1), conv_block(16, 32), conv_block(32, 128), conv_block(128, 256))

    def forward(self, x):                           # x: (N, 1, 128, 500)
        h = self.features(x).mean(2)                # mean over frequency -> (N, 256, T)
        return h.max(2).values + h.mean(2)          # max + mean over time -> (N, 256)


class CNNLSTM(nn.Module):
    def __init__(self, n_known, hidden=256, dropout=0.3, embed_dim=256):
        super().__init__()
        self.encoder = ClipEncoder()
        self.cell = nn.LSTMCell(embed_dim, hidden)
        self.hidden = hidden
        self.embed_dim = embed_dim
        self.dropout = nn.Dropout(dropout)
        self.known_head = nn.Linear(hidden, n_known)
        self.unknown_head = nn.Linear(hidden, 1)

    def embed_clips(self, x, mask):
        """x (B, L, 128, 500), mask (B, L) -> (B, L, embed_dim); zeros for padded slots."""
        B, L = mask.shape
        e = x.new_zeros(B, L, self.embed_dim)
        e[mask] = self.encoder(x[mask].unsqueeze(1))
        return e

    def history_state(self, e, mask):
        return masked_lstm(self.cell, e, mask, self.hidden)

    def forward(self, x, mask):
        h = self.dropout(self.history_state(self.embed_clips(x, mask), mask))
        return self.known_head(h), self.unknown_head(h)


class GatedCNNLSTM(CNNLSTM):
    def __init__(self, n_known, hidden=256, dropout=0.3, embed_dim=256):
        super().__init__(n_known, hidden=hidden, dropout=dropout, embed_dim=embed_dim)
        self.gate = nn.Linear(2 * hidden, hidden)

    def forward(self, x, mask, return_gate=False):
        e = self.embed_clips(x, mask)
        h_history = self.history_state(e, mask)
        h_current, _ = self.cell(e[:, -1])          # the target clip t is always real
        g = torch.sigmoid(self.gate(torch.cat((h_current, h_history), dim=1)))
        h = self.dropout((1 - g) * h_current + g * h_history)
        if return_gate:
            return self.known_head(h), self.unknown_head(h), g
        return self.known_head(h), self.unknown_head(h)


# checkpoint model_name -> class; (encoder, gated) -> model_name
MODELS = {"m4_context_cnn": ContextCNN, "m5_gated_context_cnn": GatedContextCNN,
          "m4_cnn_lstm": CNNLSTM, "m5_gated_cnn_lstm": GatedCNNLSTM}
MODEL_NAME = {("m2", False): "m4_context_cnn", ("m2", True): "m5_gated_context_cnn",
              ("clip", False): "m4_cnn_lstm", ("clip", True): "m5_gated_cnn_lstm"}

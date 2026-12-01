"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    def __init__(self, frame, folder, targets, sample=False, repeats=1):
        self.frame, self.folder = frame.reset_index(drop=True), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        self.sample, self.repeats = sample, repeats

    def __len__(self):
        return len(self.frame) * self.repeats

    def __getitem__(self, i):
        row, slot = divmod(i, self.repeats)
        with np.load(self.folder / f'{self.frame.iloc[row].key}.npz') as d:
            z, pos = d['z'], d['pos']
            if pos.ndim == 2:
                pos = pos[None]
            k = int(np.random.randint(len(pos))) if self.sample else slot % len(pos)
            return {'atomic_numbers': torch.tensor(z, dtype=torch.long),
                    'node_coordinates': torch.tensor(pos[k], dtype=torch.float32),
                    'y': torch.tensor(self.y[row])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'conformers'
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)
        # Conformer handling; the defaults reproduce single-conformer behaviour.
        self.sample_conformers = bool(cfg.get('sample_conformers', False))
        self.eval_conformers = int(cfg.get('eval_conformers', 1))
        # Staged freezing: train the readout until unfreeze_epoch, then both.
        self.unfreeze_epoch = int(cfg.get('unfreeze_epoch', 0))
        self._set_encoder_trainable(not cfg.freeze_encoder and self.unfreeze_epoch <= 1)

    def _set_encoder_trainable(self, trainable):
        self._encoder_trainable = trainable
        self.encoder.requires_grad_(trainable)
        self.encoder.set_grad_checkpointing(trainable)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if not self._encoder_trainable:
            self.encoder.eval()
        return self

    def on_epoch_start(self, epoch, optimizer):
        #Release the encoder at unfreeze_epoch
        if self.cfg.freeze_encoder or self.unfreeze_epoch <= 1:
            return
        trainable = epoch >= self.unfreeze_epoch
        if trainable == self._encoder_trainable:
            return
        self._set_encoder_trainable(trainable)
        # Identify the encoder group by parameter identity rather than by position.
        first = next(self.encoder.parameters())
        for group in optimizer.param_groups:
            if any(p is first for p in group['params']):
                group['lr'] = self.cfg.encoder_lr if trainable else 0.
                break
        print(f'Encoder unfrozen epoch {epoch}', flush=True)

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        repeats = 1 if shuffle else self.eval_conformers
        dataset = Conformers(frame, self.folder, targets,
                             sample=shuffle and self.sample_conformers, repeats=repeats)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          collate_fn=self.encoder.collate, num_workers=0)

    def fold_predictions(self, values):
        #Average the eval_conformers predictions per molecule
        if self.eval_conformers == 1:
            return values
        return values.reshape(-1, self.eval_conformers, values.shape[-1]).mean(axis=1)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            # encoder held at lr 0
            # on_epoch_start can releases with no optimiser rebuilding lr 0 means no update. This should allow us to begin training the econder when we unfreeze the encoder
            lr = self.cfg.encoder_lr if self._encoder_trainable else 0.
            groups.append({'params': list(self.encoder.parameters()), 'lr': lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().

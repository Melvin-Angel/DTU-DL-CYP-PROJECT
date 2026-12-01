"""Pretrained ChemBERTa with the same model interface as models/atom_jepa.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.readouts import build_readout


class Smiles(Dataset):
    def __init__(self, frame, targets):
        self.smiles = frame.SMILES.tolist()
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        return {'smiles': self.smiles[i], 'y': torch.tensor(self.y[i])}


class ChemBERTaModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        # Keep Transformers optional for the existing models.
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint, revision=cfg.revision)
        self.encoder, loading = AutoModel.from_pretrained(
            cfg.checkpoint, revision=cfg.revision, add_pooling_layer=False,
            output_loading_info=True)
        if loading['missing_keys'] or loading['mismatched_keys'] or loading['error_msgs']:
            raise RuntimeError(f'Incomplete pretrained backbone: {loading}')
        print(f'ChemBERTa discarded pretraining keys: {loading["unexpected_keys"]}', flush=True)
        self.encoder.to(device)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.config.hidden_size, n_targets).to(device)
        limit = self.encoder.config.max_position_embeddings - self.encoder.embeddings.padding_idx - 1
        if not 1 <= cfg.max_length <= limit:
            raise ValueError(f'model.max_length must be between 1 and {limit}')

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def collate(self, samples):
        tokens = self.tokenizer([s['smiles'] for s in samples], padding=True,
                                truncation=False, return_tensors='pt',
                                return_token_type_ids=False)
        if tokens['input_ids'].shape[1] > self.cfg.max_length:
            raise ValueError('SMILES exceeds model.max_length; no molecule was silently truncated')
        tokens['y'] = torch.stack([s['y'] for s in samples])
        return tokens

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(Smiles(frame, targets), batch_size=batch_size, shuffle=shuffle,
                          collate_fn=self.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        ids, mask = (batch[k].to(self.device) for k in ('input_ids', 'attention_mask'))
        # This checkpoint's tokenizer pads with 0 but its RoBERTa config uses 1.
        # Preserve the pretrained position offset and derive padding from the mask.
        positions = mask.cumsum(dim=1) * mask + self.encoder.embeddings.padding_idx
        hidden = self.encoder(input_ids=ids, attention_mask=mask,
                              position_ids=positions).last_hidden_state
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.readout(pooled)

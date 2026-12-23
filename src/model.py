from torch import nn


class AttentionBiLSTM(nn.Module):
    def __init__(self, input_dim=30):
        super().__init__()
        self.input_dim = input_dim
        self.bilstm_1 = nn.LSTM(1, 128, batch_first=True, bidirectional=True)
        self.bn_1 = nn.BatchNorm1d(256)
        self.bilstm_2 = nn.LSTM(256, 64, batch_first=True, bidirectional=True)
        self.bn_2 = nn.BatchNorm1d(128)
        self.sequence_dropout = nn.Dropout(0.2)
        self.attention = nn.MultiheadAttention(128, num_heads=4, dropout=0.1, batch_first=True)
        self.layer_norm = nn.LayerNorm(128)
        self.head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1),
        )

    def forward(self, features):
        sequence, _ = self.bilstm_1(features.unsqueeze(-1))
        sequence = self.bn_1(sequence.transpose(1, 2)).transpose(1, 2)
        sequence, _ = self.bilstm_2(self.sequence_dropout(sequence))
        sequence = self.bn_2(sequence.transpose(1, 2)).transpose(1, 2)
        attended, _ = self.attention(sequence, sequence, sequence, need_weights=False)
        pooled = self.layer_norm(sequence + attended).mean(dim=1)
        return self.head(pooled).squeeze(-1)

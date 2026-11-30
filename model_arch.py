import torch
import torch.nn as nn

class TransX_NIDS(nn.Module):
    def __init__(self, input_dim, d_model, n_heads, num_layers, lstm_hidden, num_classes, dropout=0.2):
        super(TransX_NIDS, self).__init__()
        
        self.feature_embedding = nn.Linear(input_dim, d_model)
        self.embedding_activation = nn.GELU()
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, 
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        self.lstm = nn.LSTM(
            input_size=d_model, hidden_size=lstm_hidden, 
            num_layers=1, batch_first=True, bidirectional=True
        )
        
        self.fc1 = nn.Linear(lstm_hidden * 2, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, num_classes)
    def forward(self, x):
        x_emb = self.feature_embedding(x)
        x_emb = self.embedding_activation(x_emb)
        trans_out = self.transformer_encoder(x_emb)
        lstm_out, (h_n, c_n) = self.lstm(trans_out)
        
        h_n_concat = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        
        out = self.fc1(h_n_concat)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.classifier(out)
        return logits
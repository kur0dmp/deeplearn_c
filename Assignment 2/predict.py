import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

torch.set_num_threads(4)
models = Path(__file__).resolve().parent / "models"

class URLNet(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Embedding(size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, 5)
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(128, 1))

    def forward(self, x):
        features = self.embed(x).transpose(1, 2)
        peaks = self.conv(features).relu().amax(dim=2)
        return self.head(peaks).flatten()

class LogNet(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Embedding(size, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        lengths = (x != 0).sum(dim=1)
        packed = pack_padded_sequence(self.embed(x), lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).flatten()

def encode(rows, vocab, length):
    x = np.zeros((len(rows), length), dtype=np.int64)
    for i, row in enumerate(rows):
        short = row[:length]
        if not len(short):
            raise ValueError("Empty input at row " + str(i+1))
        x[i,:len(short)] = [vocab.get(token, 1) for token in short]
    return torch.from_numpy(x)

@torch.inference_mode()
def scores(net, x):
    net.eval()
    return torch.cat([net(batch).sigmoid() for batch in x.split(512)]).numpy()

def predict(source, destination):
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    columns = [name for name in ("url","events") if name in frame]
    if len(columns) != 1 or frame.empty:
        raise ValueError("Supply a nonempty CSV with either url or events.")
    key = columns[0]
    saved = torch.load(models / (key+".pt"), map_location="cpu", weights_only=True)
    net = (URLNet if key == "url" else LogNet)(len(saved["vocab"])+2)
    net.load_state_dict(saved["weights"])
    rows = frame[key].tolist()
    if key == "events":
        rows = [re.findall(r"E[0-9]+", row) for row in rows]
    x = encode(rows, saved["vocab"], saved["length"])
    frame["score"] = scores(net,x)
    frame["alert"] = (frame.score >= saved["threshold"]).astype(int)
    frame.to_csv(destination,index=False)
    print(key, len(frame), "rows scored")
    print(frame[["score","alert"]].head().to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    predict(args.source,args.destination)


import pandas as pd
import torch
from torch_geometric.data import HeteroData
from pathlib import Path
from config.config import Config
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tx_df = None
        self.user_map = {}
        self.merch_map = {}

    def prepare(self):
        # download CSVs if URLs provided
        self.cfg.download_if_needed(self.cfg.TRANSACTIONS_URL, self.cfg.TRANSACTIONS_PATH)

    def load_transactions(self):
        if self.tx_df is not None:
            return self.tx_df
        logger.info(f"Loading transactions from {self.cfg.TRANSACTIONS_PATH}")
        df = pd.read_csv(self.cfg.TRANSACTIONS_PATH)
        df["time"] = pd.to_datetime(df["time"])
        self.tx_df = df
        return df

    def build_graph(self) -> HeteroData:
        tx = self.load_transactions()
        users   = tx["user_id"].unique().tolist()
        merchants = tx["merchant_id"].unique().tolist()
        self.user_map  = {u:i for i,u in enumerate(users)}
        self.merch_map = {m:i for i,m in enumerate(merchants)}

        src = [self.user_map[u] for u in tx["user_id"]]
        dst = [self.merch_map[m] for m in tx["merchant_id"]]
        edge_index = torch.tensor([src, dst], dtype=torch.long)

        time_delta = (tx["time"] - tx["time"].shift()).dt.total_seconds()
        tx["time_delta"] = time_delta.fillna(time_delta.mean())
        edge_attr  = torch.tensor(tx[["amount","time_delta"]].values, dtype=torch.float)
        edge_label = torch.tensor(tx["label"].values, dtype=torch.long)

        # derive node features
        u_feats = tx.groupby("user_id")["amount"].agg(["mean","count"]).reindex(users).fillna(0).values
        m_feats = tx.groupby("merchant_id")["amount"].agg(["mean","count"]).reindex(merchants).fillna(0).values

        data = HeteroData()
        data["user"].x      = torch.tensor(u_feats, dtype=torch.float)
        data["merchant"].x  = torch.tensor(m_feats, dtype=torch.float)
        data["user","transacts","merchant"].edge_index = edge_index
        data["user","transacts","merchant"].edge_attr  = edge_attr
        data["user","transacts","merchant"].edge_label = edge_label

        logger.info("HeteroData graph built")
        return data

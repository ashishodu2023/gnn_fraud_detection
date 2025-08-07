import torch
import logging
from torch_geometric.nn import SAGEConv, to_hetero

logger = logging.getLogger(__name__)

class BaseGNN(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_dim)
        self.conv2 = SAGEConv((hidden_dim, hidden_dim), hidden_dim)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)

class GNNModel:
    def __init__(self, data, cfg):
        self.data = data
        self.cfg  = cfg
        self.device = cfg.DEVICE
        self._build()

    def _build(self):
        hid = self.cfg.HIDDEN_DIM
        edge_dim = self.data["user","transacts","merchant"].edge_attr.size(1)
        base = BaseGNN(hid)
        self.gnn = to_hetero(base, self.data.metadata(), aggr="mean").to(self.device)
        self.lin1 = torch.nn.Linear(hid*2 + edge_dim, hid).to(self.device)
        self.lin2 = torch.nn.Linear(hid, 2).to(self.device)
        logger.info("GNN + MLP initialized")

    def train(self):
        from torch_geometric.loader import LinkNeighborLoader
        loader = LinkNeighborLoader(
            self.data, num_neighbors={('user','transacts','merchant'):self.cfg.NEIGHBORS},
            batch_size=self.cfg.BATCH_SIZE,
            edge_label_index=('user','transacts','merchant'),
            edge_label=self.data['user','transacts','merchant'].edge_label,
            shuffle=True
        )
        opt = torch.optim.Adam(list(self.gnn.parameters()) + 
                               list(self.lin1.parameters()) + 
                               list(self.lin2.parameters()), lr=self.cfg.LR)
        crit = torch.nn.CrossEntropyLoss()

        for ep in range(self.cfg.NUM_EPOCHS):
            self.gnn.train(); total=0
            for batch in loader:
                batch = batch.to(self.device)
                emb = self.gnn(batch.x_dict, batch.edge_index_dict)
                u_idx,m_idx = batch['user','transacts','merchant'].edge_index
                h = torch.cat([emb['user'][u_idx],
                               emb['merchant'][m_idx],
                               batch['user','transacts','merchant'].edge_attr], dim=1)
                h = torch.relu(self.lin1(h))
                logits = self.lin2(h)
                loss = crit(logits, batch['user','transacts','merchant'].edge_label)
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item()
            logger.info(f"Epoch {ep+1}/{self.cfg.NUM_EPOCHS}, Loss {total/len(loader):.4f}")
        torch.save({
            'gnn': self.gnn.state_dict(),
            'lin1': self.lin1.state_dict(),
            'lin2': self.lin2.state_dict()
        }, self.cfg.MODEL_PATH)
        logger.info(f"Model saved to {self.cfg.MODEL_PATH}")

    def load(self):
        st = torch.load(self.cfg.MODEL_PATH, map_location=self.device)
        self.gnn.load_state_dict(st['gnn'])
        self.lin1.load_state_dict(st['lin1'])
        self.lin2.load_state_dict(st['lin2'])
        self.gnn.eval(); logger.info("Model loaded")

    def predict_proba(self, u_idx, m_idx, feat):
        with torch.no_grad():
            emb = self.gnn(self.data.x_dict, self.data.edge_index_dict)
            ue = emb['user'][u_idx].unsqueeze(0)
            me = emb['merchant'][m_idx].unsqueeze(0)
            ef = torch.tensor([feat], dtype=torch.float, device=self.device)
            h  = torch.cat([ue, me, ef], dim=1)
            h  = torch.relu(self.lin1(h))
            logit = self.lin2(h)
            return torch.softmax(logit, dim=1)[0,1].item()

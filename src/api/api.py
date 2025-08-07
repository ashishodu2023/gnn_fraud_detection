from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import logging

logger = logging.getLogger(__name__)

class FraudAPI:
    class Txn(BaseModel):
        user_id: int = Field(..., gt=0)
        merchant_id: int = Field(..., gt=0)
        amount: float = Field(..., gt=0)
        time: str

    def __init__(self, model, dl, cfg):
        self.app = FastAPI()
        self.model = model
        self.dl    = dl
        self.cfg   = cfg
        self._routes()

    def _routes(self):
        @self.app.post("/predict")
        async def predict(txn: FraudAPI.Txn):
            if txn.user_id not in self.dl.user_map or txn.merchant_id not in self.dl.merch_map:
                raise HTTPException(400, "Unknown IDs")
            u = self.dl.user_map[txn.user_id]
            m = self.dl.merch_map[txn.merchant_id]
            prob = self.model.predict_proba(u, m, [txn.amount, 0.0])
            return {"fraud_probability": prob}

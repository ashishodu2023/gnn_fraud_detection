import logging
from config.config      import Config
from dataloader.data_loader import DataLoader
from model.model       import GNNModel
from api.api         import FraudAPI

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    cfg = Config("config.json")
    dl  = DataLoader(cfg)
    dl.prepare()
    dl.load_transactions()
    data = dl.build_graph()

    model = GNNModel(data, cfg)
    if cfg.MODEL_PATH.exists():
        model.load()
    else:
        model.train()

    api = FraudAPI(model, dl, cfg)
    api.app.run(host=cfg.API_HOST, port=cfg.API_PORT)

if __name__ == "__main__":
    main()

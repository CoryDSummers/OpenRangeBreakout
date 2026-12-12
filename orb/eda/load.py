import sys
from pathlib import Path
import pandas as pd

ROOT       = Path(__file__).resolve().parents[2]
EVENT_PATH = ROOT / "data" / "events" / "events.parquet"
FIGURE_DIR = ROOT / "reports" / "figures"
def load_dev(path : str = EVENT_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        sys.exit(f"{str(path)} does not exist.")
    events_df = pd.read_parquet(path)
    dev_df    = events_df[events_df["split"] == "dev"]

    print(f"eda.load_dev: {len(dev_df)} rows loaded.", flush=True)
    
    return dev_df 


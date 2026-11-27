from kfp import dsl
from kfp import compiler

# ==========================================
# KFP Components (Containerized Steps)
# ==========================================

@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas>=2.1.0", "yfinance>=0.2.28"]
)
def fetch_data_component() -> str:
    """KFP Component: Fetches BTC data and returns the path to the CSV."""
    import os
    import yfinance as yf
    import pandas as pd
    
    btc = yf.download("BTC-USD", start="2022-01-01", end=pd.Timestamp.now().strftime("%Y-%m-%d"))
    if isinstance(btc.columns, pd.MultiIndex):
        btc.columns = btc.columns.get_level_values(0)
        
    btc['MA_7'] = btc['Close'].rolling(window=7).mean()
    btc.dropna(inplace=True)
    
    os.makedirs("/tmp/data", exist_ok=True)
    output_path = "/tmp/data/btc_features.csv"
    btc.to_csv(output_path)
    return output_path

@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas>=2.1.0", "statsmodels>=0.14.0", "scikit-learn>=1.3.0"]
)
def train_model_component(data_path: str) -> str:
    """KFP Component: Trains SARIMAX and returns the path to the model."""
    import os
    import pickle
    import pandas as pd
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    series = df['Close']
    
    model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
                    enforce_stationarity=False, enforce_invertibility=False)
    results = model.fit(disp=False)
    
    os.makedirs("/tmp/models", exist_ok=True)
    model_path = "/tmp/models/sarimax_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(results, f)
        
    return model_path

# ==========================================
# KFP Pipeline Definition
# ==========================================

@dsl.pipeline(
    name="btc-sarimax-training-pipeline",
    description="An MLOps pipeline for fetching BTC data and training a SARIMAX model."
)
def btc_mlops_pipeline():
    # Step 1: Fetch Data
    fetch_task = fetch_data_component()
    
    # Step 2: Train Model (Passes the output of Step 1 as input)
    train_task = train_model_component(data_path=fetch_task.output)

# ==========================================
# Compile Pipeline to YAML
# ==========================================
if __name__ == '__main__':
    compiler.Compiler().compile(
        pipeline_func=btc_mlops_pipeline,
        package_path='btc_kfp_pipeline.yaml'
    )
    print("Pipeline compiled successfully to btc_kfp_pipeline.yaml")
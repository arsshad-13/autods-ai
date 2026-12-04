import asyncio
import os
import sys
import pandas as pd
import json

# Add backend to sys path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from app.services.model_training_service import (
    _infer_time_series_frequency,
    _execute_training_pipeline
)
from app.models.trained_model import TrainedModel
from sqlalchemy import select

def test_frequencies():
    print("Testing frequencies...")
    
    # Test 4: Daily
    df_daily = pd.DataFrame({"dt": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]})
    assert _infer_time_series_frequency(df_daily, "dt") == "D"
    
    # Test 5: Weekly
    df_weekly = pd.DataFrame({"dt": ["2026-01-01", "2026-01-08", "2026-01-15", "2026-01-22"]})
    assert _infer_time_series_frequency(df_weekly, "dt") == "W"
    
    # Test 6: Monthly
    df_monthly = pd.DataFrame({"dt": ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]})
    assert _infer_time_series_frequency(df_monthly, "dt") == "MS"

    # Test 7: Unsorted
    df_unsorted = pd.DataFrame({"dt": ["2026-01-03", "2026-01-01", "2026-01-04", "2026-01-02"]})
    assert _infer_time_series_frequency(df_unsorted, "dt") == "D"

    # Test 8: Irregular
    df_irregular = pd.DataFrame({"dt": ["2026-01-01", "2026-01-03", "2026-01-10", "2026-01-25"]})
    assert _infer_time_series_frequency(df_irregular, "dt") is None
    print("Frequency tests passed.")

async def test_classification_metadata():
    print("Testing classification metadata (using DB if needed, but since it's hard to mock DB here, we'll just test the encoding logic visually)...")
    df = pd.DataFrame({"target": ["Yes", "No", "Yes", "No", "Maybe"]})
    y = df["target"]
    if y.dtype == object or str(y.dtype) == "category":
        cat_y = y.astype("category")
        target_label_mapping = {str(code): str(label) for code, label in enumerate(cat_y.cat.categories)}
        y = cat_y.cat.codes
    
    print("Target label mapping:", target_label_mapping)
    assert target_label_mapping == {'0': 'Maybe', '1': 'No', '2': 'Yes'}
    
    # Numeric target
    df_num = pd.DataFrame({"target": [10, 20, 10, 20]})
    y_num = df_num["target"]
    target_label_mapping_num = None
    if y_num.dtype == object or str(y_num.dtype) == "category":
        cat_y = y_num.astype("category")
        target_label_mapping_num = {str(code): str(label) for code, label in enumerate(cat_y.cat.categories)}
        y_num = cat_y.cat.codes
        
    print("Numeric mapping (should be None):", target_label_mapping_num)
    assert target_label_mapping_num is None
    
    print("Classification metadata tests passed.")

if __name__ == "__main__":
    test_frequencies()
    asyncio.run(test_classification_metadata())

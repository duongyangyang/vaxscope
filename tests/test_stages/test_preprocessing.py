"""Tests for DataPreprocessor stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd

from vaxscope.config.settings import PreprocessingConfig
from vaxscope.core.utils import get_numeric_columns


class TestPreprocessing:
    """Tests for DataPreprocessor."""

    def test_basic_preprocessing(self, synthetic_data):
        from vaxscope.stages.preprocessing import DataPreprocessor

        config = PreprocessingConfig(
            methods=["median_impute", "scale", "center"],
            grouping_variables=["group_var"],
        )
        preprocessor = DataPreprocessor(config=config)
        result = preprocessor.fit_transform(synthetic_data)

        assert result is not None
        assert len(result) <= len(synthetic_data)
        assert result.isnull().sum().sum() == 0

    def test_preprocessing_removes_zero_variance(self):
        from vaxscope.stages.preprocessing import DataPreprocessor

        df = pd.DataFrame({
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "f2": [0.0, 0.0, 0.0, 0.0, 0.0],  # Zero variance
            "f3": [1.5, 2.5, 3.5, 4.5, 5.5],
        })
        config = PreprocessingConfig(methods=["zv"])
        preprocessor = DataPreprocessor(config=config)
        result = preprocessor.fit_transform(df)

        assert "f2" not in result.columns or result["f2"].var() > 0

    def test_preprocessing_na_removal(self):
        from vaxscope.stages.preprocessing import DataPreprocessor

        df = pd.DataFrame(np.random.randn(20, 5), columns=[f"f{i}" for i in range(5)])
        df.loc[0:2, "f0"] = np.nan

        config = PreprocessingConfig(methods=["median_impute"], remove_na=False)
        preprocessor = DataPreprocessor(config=config)
        result = preprocessor.fit_transform(df)

        assert len(result) == 20
        assert result["f0"].isna().sum() == 0

    def test_preprocessing_column_selection(self, synthetic_data):
        from vaxscope.stages.preprocessing import DataPreprocessor

        selected = ["feature_0", "feature_1", "feature_2"]
        config = PreprocessingConfig(
            selected_columns=selected + ["group_var"],
            grouping_variables=["group_var"],
            methods=["median_impute"],
        )
        preprocessor = DataPreprocessor(config=config)
        result = preprocessor.fit_transform(synthetic_data)

        numeric_cols = get_numeric_columns(result, exclude=["group_var"])
        assert set(numeric_cols).issubset(set(selected))

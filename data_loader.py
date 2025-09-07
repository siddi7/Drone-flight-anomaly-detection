import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from alfa_config import ALFAConfig

logger = logging.getLogger(__name__)

class ALFADatasetLoader:
    """Data loader for ALFA UAV telemetry dataset"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        self.dataset_path = Path(config.config['data']['dataset_path'])
        self.fusion_data_file = self.dataset_path / config.config['data']['fusion_data_file']
        self.telemetry_columns = config.config['data']['telemetry_columns']
        
    def load_fusion_data(self) -> pd.DataFrame:
        """Load the main fusion data file"""
        if not self.fusion_data_file.exists():
            raise FileNotFoundError(f"Fusion data file not found: {self.fusion_data_file}")
        
        logger.info(f"Loading fusion data from {self.fusion_data_file}")
        df = pd.read_csv(self.fusion_data_file)
        
        # Validate columns
        missing_cols = set(self.telemetry_columns) - set(df.columns)
        if missing_cols:
            logger.warning(f"Missing columns in dataset: {missing_cols}")
            
        return df
    
    def load_fault_scenarios(self) -> Dict[str, pd.DataFrame]:
        """Load fault scenario data from subdirectories"""
        fault_scenarios = {}
        
        # Load engine failure data
        engine_fail_path = self.dataset_path / "ATT" / "ALL_FAIL_LOG_ATT.csv"
        if engine_fail_path.exists():
            fault_scenarios['engine_failure'] = pd.read_csv(engine_fail_path)
            
        # Load control surface faults
        control_dirs = ['AddNum', 'BARO', 'BAT', 'CTUN', 'GPS', 'IMU', 'MAG', 'MOTB', 'PSCD', 'RATE', 'VIBE']
        for dir_name in control_dirs:
            dir_path = self.dataset_path / dir_name
            if dir_path.exists():
                csv_files = list(dir_path.glob("*.csv"))
                for csv_file in csv_files:
                    scenario_name = f"{dir_name}_{csv_file.stem}"
                    fault_scenarios[scenario_name] = pd.read_csv(csv_file)
                    
        return fault_scenarios
    
    def preprocess_telemetry(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess raw telemetry data"""
        logger.info("Preprocessing telemetry data")
        
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Convert timestamp to datetime if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
            
        # Normalize numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std()
        
        # Remove outliers using IQR method
        df = self._remove_outliers(df, numeric_cols)
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset"""
        # Forward fill for time series data
        df = df.fillna(method='ffill')
        
        # Backward fill for remaining NaNs
        df = df.fillna(method='bfill')
        
        # Fill remaining NaNs with column means
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Remove outliers using IQR method"""
        for col in columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
                
        return df
    
    def create_training_sequences(self, df: pd.DataFrame, window_size: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for training from preprocessed data"""
        logger.info(f"Creating training sequences with window size {window_size}")
        
        sequences = []
        labels = []
        
        numeric_data = df.select_dtypes(include=[np.number]).values
        
        for i in range(len(numeric_data) - window_size):
            seq = numeric_data[i:i + window_size]
            sequences.append(seq)
            
            # For now, use synthetic labels (0 = normal, 1 = anomaly)
            # In real implementation, this would come from ground truth
            labels.append(0)
            
        return np.array(sequences), np.array(labels)

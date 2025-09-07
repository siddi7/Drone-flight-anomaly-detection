import os
import sys
import yaml
from pathlib import Path

# Project configuration
PROJECT_ROOT = Path(__file__).parent
DATASET_PATH = PROJECT_ROOT / "dataset"
CONFIG_PATH = PROJECT_ROOT / "config"

class ALFAConfig:
    def __init__(self):
        self.config = self.load_config()
        
    def load_config(self):
        config_file = CONFIG_PATH / "alfa_config.yaml"
        if config_file.exists():
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        return self.get_default_config()
    
    def get_default_config(self):
        return {
            'data': {
                'dataset_path': str(DATASET_PATH),
                'fusion_data_file': 'Fusion_Data.csv',
                'telemetry_columns': [
                    'timestamp', 'roll', 'pitch', 'yaw', 'roll_rate', 'pitch_rate', 'yaw_rate',
                    'altitude', 'velocity_x', 'velocity_y', 'velocity_z', 'accel_x', 'accel_y', 'accel_z',
                    'gps_lat', 'gps_lon', 'battery_voltage', 'throttle', 'aileron', 'elevator', 'rudder'
                ],
                'sampling_rate': 100,  # Hz
                'window_size': 1000,   # 10 seconds at 100Hz
            },
            'model': {
                'input_size': 45,    # Enhanced feature size
                'hidden_size': 128,
                'num_layers': 3,
                'dropout': 0.2,
                'learning_rate': 0.001,
                'batch_size': 32
            },
            'anomaly_detection': {
                'threshold_engine_failure': 0.95,
                'threshold_control_surface': 0.88,
                'threshold_general': 0.85,
                'adaptation_rate': 0.01
            },
            'real_time': {
                'processing_frequency': 100,  # Hz
                'max_latency': 10,            # ms
                'buffer_size': 1000
            }
        }

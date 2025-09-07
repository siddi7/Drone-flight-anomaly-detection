import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import logging
from alfa_config import ALFAConfig

logger = logging.getLogger(__name__)

class MultiScaleAnomalyDetector:
    """Multi-Scale Anomaly Detection System for ALFA-RT"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        
        # Immediate detection (< 1 second)
        self.immediate_detector = ImmediateAnomalyDetector(config)
        
        # Short-term detection (1-10 seconds)
        self.short_term_detector = ShortTermAnomalyDetector(config)
        
        # Mission-level detection (10 seconds - minutes)
        self.mission_detector = MissionLevelDetector(config)
        
        # Circular buffer for streaming data
        self.buffer_size = config.config['real_time']['buffer_size']
        self.data_buffer = deque(maxlen=self.buffer_size)
        
        # Detection thresholds
        self.thresholds = config.config['anomaly_detection']
        
    def detect_anomalies(self, current_telemetry: Dict[str, float]) -> Dict[str, Any]:
        """Multi-scale anomaly detection on current telemetry"""
        
        # Add to buffer
        self.data_buffer.append(current_telemetry)
        
        results = {
            'timestamp': current_telemetry.get('timestamp', 0),
            'immediate': {},
            'short_term': {},
            'mission_level': {},
            'overall_decision': {}
        }
        
        # Immediate detection
        if len(self.data_buffer) >= 1:
            results['immediate'] = self.immediate_detector.detect_immediate_threats(current_telemetry)
        
        # Short-term detection
        if len(self.data_buffer) >= 100:  # 1 second at 100Hz
            short_term_window = list(self.data_buffer)[-100:]
            results['short_term'] = self.short_term_detector.detect_evolving_anomalies(short_term_window)
        
        # Mission-level detection
        if len(self.data_buffer) >= 1000:  # 10 seconds at 100Hz
            mission_window = list(self.data_buffer)[-1000:]
            results['mission_level'] = self.mission_detector.analyze_mission_anomalies(mission_window)
        
        # Overall decision fusion
        results['overall_decision'] = self._fuse_decisions(results)
        
        return results
    
    def _fuse_decisions(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Fuse decisions from all detection scales"""
        overall_confidence = 0.0
        overall_severity = 'NORMAL'
        detected_anomalies = []
        
        # Immediate threats have highest priority
        immediate_threats = results['immediate']
        if immediate_threats:
            for threat in immediate_threats:
                if threat['severity'] in ['CRITICAL', 'HIGH']:
                    overall_severity = threat['severity']
                    overall_confidence = max(overall_confidence, threat['confidence'])
                    detected_anomalies.append(threat)
        
        # Short-term anomalies
        short_term = results['short_term']
        if short_term.get('combined_score', 0) > self.thresholds['threshold_general']:
            if overall_severity == 'NORMAL':
                overall_severity = 'MEDIUM'
            overall_confidence = max(overall_confidence, short_term['combined_score'])
            detected_anomalies.append({
                'type': 'SHORT_TERM_ANOMALY',
                'severity': 'MEDIUM',
                'confidence': short_term['combined_score']
            })
        
        # Mission-level anomalies
        mission_level = results['mission_level']
        if mission_level:
            deviation_score = mission_level.get('mission_deviation', 0)
            degradation_score = mission_level.get('system_degradation', 0)
            
            if max(deviation_score, degradation_score) > 0.7:
                if overall_severity in ['NORMAL', 'MEDIUM']:
                    overall_severity = 'HIGH'
                overall_confidence = max(overall_confidence, max(deviation_score, degradation_score))
                detected_anomalies.append({
                    'type': 'MISSION_LEVEL_ANOMALY',
                    'severity': 'HIGH',
                    'confidence': max(deviation_score, degradation_score)
                })
        
        return {
            'severity': overall_severity,
            'confidence': overall_confidence,
            'detected_anomalies': detected_anomalies
        }


class ImmediateAnomalyDetector:
    """Immediate Anomaly Detection (< 1 second)"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        self.thresholds = config.config['anomaly_detection']
        
    def detect_immediate_threats(self, current_telemetry: Dict[str, float]) -> List[Dict[str, Any]]:
        """Detect immediate critical threats"""
        threats = []
        
        # Engine failure detection
        if self._is_engine_failed(current_telemetry):
            threats.append({
                'type': 'ENGINE_FAILURE',
                'severity': 'CRITICAL',
                'confidence': self.thresholds['threshold_engine_failure'],
                'timestamp': current_telemetry.get('timestamp', 0)
            })
        
        # Control surface failure
        if self._is_control_lost(current_telemetry):
            threats.append({
                'type': 'CONTROL_SURFACE_FAILURE',
                'severity': 'HIGH',
                'confidence': self.thresholds['threshold_control_surface'],
                'timestamp': current_telemetry.get('timestamp', 0)
            })
        
        # Sensor integrity check
        if self._is_sensor_failed(current_telemetry):
            threats.append({
                'type': 'SENSOR_FAILURE',
                'severity': 'HIGH',
                'confidence': 0.9,
                'timestamp': current_telemetry.get('timestamp', 0)
            })
        
        return threats
    
    def _is_engine_failed(self, telemetry: Dict[str, float]) -> bool:
        """Check for engine failure indicators"""
        # Simplified engine failure detection
        throttle = telemetry.get('throttle', 0)
        battery_voltage = telemetry.get('battery_voltage', 12.0)
        
        # Engine failure if throttle is high but battery voltage drops significantly
        return throttle > 0.8 and battery_voltage < 10.0
    
    def _is_control_lost(self, telemetry: Dict[str, float]) -> bool:
        """Check for control surface failure"""
        # Check for stuck actuators or loss of control authority
        aileron = telemetry.get('aileron', 0)
        elevator = telemetry.get('elevator', 0)
        rudder = telemetry.get('rudder', 0)
        
        # Control loss if all surfaces are at extreme positions
        return abs(aileron) > 0.9 and abs(elevator) > 0.9 and abs(rudder) > 0.9
    
    def _is_sensor_failed(self, telemetry: Dict[str, float]) -> bool:
        """Check for sensor failures"""
        # Check for unrealistic sensor values
        altitude = telemetry.get('altitude', 0)
        velocity = telemetry.get('velocity_x', 0)
        
        # Sensor failure if altitude is negative or velocity is impossibly high
        return altitude < -100 or abs(velocity) > 100


class ShortTermAnomalyDetector:
    """Short-term Anomaly Detection (1-10 seconds)"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        
        # LSTM-based temporal anomaly detection
        input_size = config.config['model']['input_size']
        hidden_size = config.config['model']['hidden_size']
        self.lstm_detector = LSTMTemporalAnomalyDetector(input_size, hidden_size)
        
        # Autoencoder for pattern reconstruction
        self.autoencoder = ConvolutionalAutoencoder(input_size)
        
    def detect_evolving_anomalies(self, telemetry_window: List[Dict[str, float]]) -> Dict[str, float]:
        """Detect evolving anomalies in short-term window"""
        
        # Convert to tensor
        window_tensor = self._window_to_tensor(telemetry_window)
        
        # LSTM-based detection
        lstm_score = self.lstm_detector.detect_anomalies(window_tensor)
        
        # Reconstruction-based detection
        reconstruction_error = self.autoencoder.compute_reconstruction_error(window_tensor)
        
        # Combine scores
        combined_score = self._ensemble_scoring(lstm_score, reconstruction_error)
        
        return {
            'lstm_score': lstm_score,
            'reconstruction_error': reconstruction_error,
            'combined_score': combined_score
        }
    
    def _window_to_tensor(self, window: List[Dict[str, float]]) -> torch.Tensor:
        """Convert telemetry window to tensor"""
        # Extract numeric values (simplified)
        numeric_data = []
        for telemetry in window:
            values = [v for v in telemetry.values() if isinstance(v, (int, float))]
            numeric_data.append(values[:self.config.config['model']['input_size']])
        
        return torch.tensor(numeric_data, dtype=torch.float32).unsqueeze(0)
    
    def _ensemble_scoring(self, lstm_score: float, reconstruction_error: float) -> float:
        """Combine anomaly scores using ensemble method"""
        # Weighted combination
        return 0.6 * lstm_score + 0.4 * reconstruction_error


class LSTMTemporalAnomalyDetector(nn.Module):
    """LSTM-based Temporal Anomaly Detection"""
    
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2, batch_first=True)
        self.anomaly_head = nn.Linear(hidden_size, 1)
        
    def detect_anomalies(self, sequence: torch.Tensor) -> float:
        """Detect anomalies in sequence"""
        with torch.no_grad():
            lstm_out, _ = self.lstm(sequence)
            anomaly_score = self.anomaly_head(lstm_out[:, -1, :])
            return torch.sigmoid(anomaly_score).item()


class ConvolutionalAutoencoder(nn.Module):
    """Convolutional Autoencoder for Anomaly Detection"""
    
    def __init__(self, input_size: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * input_size, 128)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(128, 64 * input_size),
            nn.Unflatten(1, (64, input_size)),
            nn.ConvTranspose1d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def compute_reconstruction_error(self, x: torch.Tensor) -> float:
        """Compute reconstruction error"""
        with torch.no_grad():
            reconstructed = self.forward(x)
            error = torch.mean((x - reconstructed) ** 2).item()
            return min(error, 1.0)  # Cap at 1.0


class MissionLevelDetector:
    """Mission-level Anomaly Detection (10 seconds - minutes)"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        self.mission_analyzer = MissionContextAnalyzer()
        self.trend_detector = TrendAnomalyDetector()
        
    def analyze_mission_anomalies(self, extended_telemetry: List[Dict[str, float]]) -> Dict[str, float]:
        """Analyze mission-level anomalies"""
        
        # Mission deviation analysis
        mission_deviation = self.mission_analyzer.compute_deviation(extended_telemetry)
        
        # Long-term degradation detection
        degradation_score = self.trend_detector.detect_degradation(extended_telemetry)
        
        return {
            'mission_deviation': mission_deviation,
            'system_degradation': degradation_score
        }


class MissionContextAnalyzer:
    """Mission Context Analyzer"""
    
    def __init__(self):
        self.expected_trajectory = []  # Would be loaded from mission plan
        
    def compute_deviation(self, telemetry_window: List[Dict[str, float]]) -> float:
        """Compute deviation from expected mission trajectory"""
        # Simplified deviation calculation
        if not self.expected_trajectory:
            return 0.0
        
        # Compare current position with expected
        current_pos = telemetry_window[-1].get('gps_lat', 0), telemetry_window[-1].get('gps_lon', 0)
        expected_pos = self.expected_trajectory[-1] if len(self.expected_trajectory) > len(telemetry_window) else (0, 0)
        
        deviation = np.sqrt((current_pos[0] - expected_pos[0])**2 + (current_pos[1] - expected_pos[1])**2)
        return min(deviation / 1000.0, 1.0)  # Normalize


class TrendAnomalyDetector:
    """Long-term Trend Anomaly Detector"""
    
    def __init__(self):
        self.baseline_metrics = {}
        
    def detect_degradation(self, telemetry_window: List[Dict[str, float]]) -> float:
        """Detect long-term system degradation"""
        if len(telemetry_window) < 100:
            return 0.0
        
        # Analyze trends in key metrics
        battery_trend = self._analyze_trend([t.get('battery_voltage', 12.0) for t in telemetry_window])
        altitude_trend = self._analyze_trend([t.get('altitude', 0) for t in telemetry_window])
        
        # Combined degradation score
        degradation_score = (battery_trend + altitude_trend) / 2.0
        return min(degradation_score, 1.0)
    
    def _analyze_trend(self, values: List[float]) -> float:
        """Analyze trend in a time series"""
        if len(values) < 10:
            return 0.0
        
        # Simple linear trend
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        # Normalize slope to [0, 1] range
        return max(0, min(abs(slope) * 100, 1.0))

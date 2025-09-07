import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import signal
from scipy.fft import fft
import logging
from .alfa_config import ALFAConfig

logger = logging.getLogger(__name__)

class PhysicsInformedFeatureExtractor:
    """Physics-informed feature extraction for UAV telemetry data"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        self.gravity = 9.81  # m/s²
        self.air_density = 1.225  # kg/m³
        
    def compute_physics_features(self, telemetry_data: pd.DataFrame) -> np.ndarray:
        """Compute physics-based features from telemetry data"""
        logger.info("Computing physics-informed features")
        
        features = []
        
        # Aerodynamic consistency features
        aero_features = self._compute_aerodynamic_features(telemetry_data)
        features.extend(aero_features)
        
        # Control system response features
        control_features = self._compute_control_response_features(telemetry_data)
        features.extend(control_features)
        
        # Energy conservation features
        energy_features = self._compute_energy_features(telemetry_data)
        features.extend(energy_features)
        
        # Engine performance features
        engine_features = self._compute_engine_features(telemetry_data)
        features.extend(engine_features)
        
        return np.array(features).T  # Transpose to (n_samples, n_features)
    
    def _compute_aerodynamic_features(self, data: pd.DataFrame) -> List[np.ndarray]:
        """Compute aerodynamic consistency features"""
        features = []
        
        # Lift-Drag relationship analysis
        if all(col in data.columns for col in ['velocity_x', 'velocity_y', 'velocity_z', 'altitude']):
            velocity = np.sqrt(data['velocity_x']**2 + data['velocity_y']**2 + data['velocity_z']**2)
            
            # Simplified lift coefficient (placeholder - would need actual aerodynamic model)
            lift_coeff = self._estimate_lift_coefficient(data, velocity)
            features.append(lift_coeff)
            
            # Drag coefficient estimation
            drag_coeff = self._estimate_drag_coefficient(data, velocity)
            features.append(drag_coeff)
            
            # Lift-to-drag ratio
            ld_ratio = np.divide(lift_coeff, drag_coeff, out=np.zeros_like(lift_coeff), where=drag_coeff!=0)
            features.append(ld_ratio)
        
        # Control surface effectiveness
        if all(col in data.columns for col in ['roll', 'pitch', 'yaw', 'roll_rate', 'pitch_rate', 'yaw_rate']):
            roll_effectiveness = self._compute_roll_response(data)
            features.append(roll_effectiveness)
            
            pitch_effectiveness = self._compute_pitch_response(data)
            features.append(pitch_effectiveness)
            
            yaw_effectiveness = self._compute_yaw_response(data)
            features.append(yaw_effectiveness)
        
        return features
    
    def _compute_control_response_features(self, data: pd.DataFrame) -> List[np.ndarray]:
        """Compute control system response features"""
        features = []
        
        # PID controller performance metrics
        if 'throttle' in data.columns:
            pid_performance = self._evaluate_pid_performance(data)
            features.append(pid_performance)
        
        # Actuator response time analysis
        if all(col in data.columns for col in ['aileron', 'elevator', 'rudder']):
            actuator_lag = self._measure_actuator_response_time(data)
            features.append(actuator_lag)
        
        # Cross-coupling detection
        if all(col in data.columns for col in ['roll', 'pitch', 'yaw']):
            coupling = self._detect_control_coupling(data)
            features.append(coupling)
        
        return features
    
    def _compute_energy_features(self, data: pd.DataFrame) -> List[np.ndarray]:
        """Compute energy conservation features"""
        features = []
        
        if all(col in data.columns for col in ['velocity_x', 'velocity_y', 'velocity_z', 'altitude']):
            # Kinetic energy
            velocity = np.sqrt(data['velocity_x']**2 + data['velocity_y']**2 + data['velocity_z']**2)
            kinetic_energy = 0.5 * velocity**2  # Assuming unit mass
            features.append(kinetic_energy)
            
            # Potential energy
            potential_energy = self.gravity * data['altitude']
            features.append(potential_energy)
            
            # Total energy
            total_energy = kinetic_energy + potential_energy
            features.append(total_energy)
            
            # Energy conservation violation (rate of change)
            energy_rate = np.gradient(total_energy)
            features.append(energy_rate)
        
        return features
    
    def _compute_engine_features(self, data: pd.DataFrame) -> List[np.ndarray]:
        """Compute engine performance features"""
        features = []
        
        if 'throttle' in data.columns and 'battery_voltage' in data.columns:
            # Thrust to power ratio (simplified)
            thrust_power_ratio = data['throttle'] / (data['battery_voltage'] + 1e-6)
            features.append(thrust_power_ratio)
            
            # Engine efficiency indicator
            efficiency = self._calculate_engine_efficiency(data)
            features.append(efficiency)
        
        return features
    
    def _estimate_lift_coefficient(self, data: pd.DataFrame, velocity: np.ndarray) -> np.ndarray:
        """Estimate lift coefficient from telemetry data"""
        # Simplified estimation - in practice would use aerodynamic model
        lift_coeff = np.ones(len(velocity)) * 0.5  # Placeholder
        return lift_coeff
    
    def _estimate_drag_coefficient(self, data: pd.DataFrame, velocity: np.ndarray) -> np.ndarray:
        """Estimate drag coefficient from telemetry data"""
        # Simplified estimation
        drag_coeff = 0.02 + 0.1 * velocity / (velocity + 1e-6)  # Placeholder
        return drag_coeff
    
    def _compute_roll_response(self, data: pd.DataFrame) -> np.ndarray:
        """Compute roll control effectiveness"""
        if 'aileron' in data.columns and 'roll_rate' in data.columns:
            # Cross-correlation between aileron input and roll rate
            correlation = np.correlate(data['aileron'], data['roll_rate'], mode='same')
            return correlation
        return np.zeros(len(data))
    
    def _compute_pitch_response(self, data: pd.DataFrame) -> np.ndarray:
        """Compute pitch control effectiveness"""
        if 'elevator' in data.columns and 'pitch_rate' in data.columns:
            correlation = np.correlate(data['elevator'], data['pitch_rate'], mode='same')
            return correlation
        return np.zeros(len(data))
    
    def _compute_yaw_response(self, data: pd.DataFrame) -> np.ndarray:
        """Compute yaw control effectiveness"""
        if 'rudder' in data.columns and 'yaw_rate' in data.columns:
            correlation = np.correlate(data['rudder'], data['yaw_rate'], mode='same')
            return correlation
        return np.zeros(len(data))
    
    def _evaluate_pid_performance(self, data: pd.DataFrame) -> np.ndarray:
        """Evaluate PID controller performance"""
        # Simplified PID performance metric
        if 'throttle' in data.columns:
            throttle_variation = np.var(data['throttle'])
            return np.full(len(data), throttle_variation)
        return np.zeros(len(data))
    
    def _measure_actuator_response_time(self, data: pd.DataFrame) -> np.ndarray:
        """Measure actuator response time"""
        # Simplified response time measurement
        if 'throttle' in data.columns:
            response_time = np.full(len(data), 0.1)  # 100ms placeholder
            return response_time
        return np.zeros(len(data))
    
    def _detect_control_coupling(self, data: pd.DataFrame) -> np.ndarray:
        """Detect unwanted control coupling"""
        # Simplified coupling detection
        if all(col in data.columns for col in ['roll', 'pitch', 'yaw']):
            coupling_matrix = np.corrcoef(data[['roll', 'pitch', 'yaw']].T)
            coupling_strength = np.sum(np.abs(coupling_matrix - np.eye(3)))
            return np.full(len(data), coupling_strength)
        return np.zeros(len(data))
    
    def _calculate_engine_efficiency(self, data: pd.DataFrame) -> np.ndarray:
        """Calculate engine efficiency indicator"""
        if 'throttle' in data.columns and 'battery_voltage' in data.columns:
            efficiency = data['throttle'] * data['battery_voltage']
            return efficiency
        return np.zeros(len(data))

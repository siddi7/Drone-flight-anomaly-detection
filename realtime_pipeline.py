import asyncio
import threading
import time
from typing import Dict, List, Tuple, Optional, Any, Callable
from collections import deque
import logging
import json
from datetime import datetime

import numpy as np
from alfa_config import ALFAConfig
from data_loader import ALFADatasetLoader
from feature_engineering import PhysicsInformedFeatureExtractor
from anomaly_detectors import MultiScaleAnomalyDetector

logger = logging.getLogger(__name__)

class RealTimeAnomalyProcessor:
    """Real-Time Anomaly Processing Pipeline for ALFA-RT"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        
        # Core components
        self.data_loader = ALFADatasetLoader(config)
        self.feature_extractor = PhysicsInformedFeatureExtractor(config)
        self.anomaly_detector = MultiScaleAnomalyDetector(config)
        
        # Real-time processing components
        self.stream_processor = MAVLinkStreamProcessor(config)
        self.circular_buffer = CircularBuffer(config.config['real_time']['buffer_size'])
        self.feature_pipeline = FeaturePipeline()
        
        # Processing state
        self.is_running = False
        self.processing_thread = None
        self.alert_callbacks = []
        
        # Performance monitoring
        self.performance_monitor = PerformanceMonitor()
        
        logger.info("Real-Time Anomaly Processor initialized")
    
    def start_realtime_processing(self):
        """Start real-time anomaly detection"""
        if self.is_running:
            logger.warning("Real-time processing already running")
            return
        
        self.is_running = True
        self.processing_thread = threading.Thread(target=self._processing_loop)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
        logger.info("Real-time anomaly detection started")
    
    def stop_realtime_processing(self):
        """Stop real-time anomaly detection"""
        self.is_running = False
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        
        logger.info("Real-time anomaly detection stopped")
    
    def add_alert_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """Add callback for anomaly alerts"""
        self.alert_callbacks.append(callback)
    
    def process_telemetry_stream(self, mavlink_message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming MAVLink telemetry message"""
        
        # Parse telemetry data
        telemetry = self.stream_processor.parse_message(mavlink_message)
        if not telemetry:
            return None
        
        # Add timestamp if not present
        if 'timestamp' not in telemetry:
            telemetry['timestamp'] = time.time()
        
        # Add to circular buffer
        self.circular_buffer.append(telemetry)
        
        # Process if buffer is full
        if self.circular_buffer.is_full():
            return self._process_current_window()
        
        return None
    
    def _processing_loop(self):
        """Main real-time processing loop"""
        logger.info("Starting real-time processing loop")
        
        while self.is_running:
            try:
                # Get latest telemetry
                latest_telemetry = self.stream_processor.get_latest_telemetry()
                
                if latest_telemetry:
                    # Process telemetry
                    result = self.process_telemetry_stream(latest_telemetry)
                    
                    if result and result.get('overall_decision', {}).get('severity') != 'NORMAL':
                        # Send alerts
                        self._send_alerts(result)
                    
                    # Log performance
                    self.performance_monitor.log_processing_time()
                
                # Maintain target frequency
                target_frequency = self.config.config['real_time']['processing_frequency']
                time.sleep(1.0 / target_frequency)
                
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                time.sleep(0.1)  # Brief pause before retry
    
    def _process_current_window(self) -> Dict[str, Any]:
        """Process current telemetry window"""
        start_time = time.time()
        
        try:
            # Get current window
            current_window = self.circular_buffer.get_window()
            
            # Extract features
            features = self.feature_pipeline.extract_features(current_window)
            
            # Run anomaly detection
            current_telemetry = current_window[-1] if current_window else {}
            anomaly_result = self.anomaly_detector.detect_anomalies(current_telemetry)
            
            # Add processing metadata
            anomaly_result['processing_time'] = time.time() - start_time
            anomaly_result['window_size'] = len(current_window)
            
            return anomaly_result
            
        except Exception as e:
            logger.error(f"Error processing window: {e}")
            return {
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    def _send_alerts(self, result: Dict[str, Any]):
        """Send anomaly alerts to registered callbacks"""
        for callback in self.alert_callbacks:
            try:
                callback(result)
            except Exception as e:
                logger.error(f"Error in alert callback: {e}")
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return self.performance_monitor.get_stats()


class MAVLinkStreamProcessor:
    """MAVLink Stream Processing for Real-Time Telemetry"""
    
    def __init__(self, config: ALFAConfig):
        self.config = config
        self.telemetry_buffer = deque(maxlen=100)
        self.last_telemetry = None
        
        # MAVLink message mappings
        self.message_mappings = {
            'ATTITUDE': self._parse_attitude,
            'GPS_RAW_INT': self._parse_gps,
            'VFR_HUD': self._parse_vfr_hud,
            'SYS_STATUS': self._parse_sys_status,
            'BATTERY_STATUS': self._parse_battery,
            'SERVO_OUTPUT_RAW': self._parse_servo_output,
            'RC_CHANNELS': self._parse_rc_channels
        }
    
    def parse_message(self, mavlink_message: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """Parse MAVLink message into telemetry dict"""
        msg_type = mavlink_message.get('mavpackettype')
        
        if msg_type in self.message_mappings:
            return self.message_mappings[msg_type](mavlink_message)
        
        return None
    
    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        """Get latest telemetry data"""
        if self.telemetry_buffer:
            return self.telemetry_buffer[-1]
        return self.last_telemetry
    
    def _parse_attitude(self, msg: Dict[str, Any]) -> Dict[str, float]:
        """Parse ATTITUDE message"""
        return {
            'timestamp': time.time(),
            'roll': msg.get('roll', 0),
            'pitch': msg.get('pitch', 0),
            'yaw': msg.get('yaw', 0),
            'roll_rate': msg.get('rollspeed', 0),
            'pitch_rate': msg.get('pitchspeed', 0),
            'yaw_rate': msg.get('yawspeed', 0)
        }
    
    def _parse_gps(self, msg: Dict[str, Any]) -> Dict[str, float]:
        """Parse GPS_RAW_INT message"""
        return {
            'timestamp': time.time(),
            'gps_lat': msg.get('lat', 0) / 1e7,  # Convert to degrees
            'gps_lon': msg.get('lon', 0) / 1e7,
            'gps_alt': msg.get('alt', 0) / 1000,  # Convert to meters
            'gps_vel': msg.get('vel', 0) / 100   # Convert to m/s
        }
    
    def _parse_vfr_hud(self, msg: Dict[str, Any]) -> Dict[str, float]:
        """Parse VFR_HUD message"""
        return {
            'timestamp': time.time(),
            'altitude': msg.get('alt', 0),
            'velocity_x': msg.get('vx', 0),
            'velocity_y': msg.get('vy', 0),
            'velocity_z': msg.get('vz', 0),
            'heading': msg.get('heading', 0)
        }
    
    def _parse_sys_status(self, msg: Dict[str, Any]) -> Dict[str, float]:
        """Parse SYS_STATUS message"""
        return {
            'timestamp': time.time(),
            'battery_voltage': msg.get('voltage_battery', 0) / 1000,  # Convert to V
            'battery_current': msg.get('current_battery', 0) / 100,   # Convert to A
            'battery_remaining': msg.get('battery_remaining', 0)
        }
    
    def _parse_battery(self, msg: Dict[str, Any]) -> Dict[str, float]:
        """Parse BATTERY_STATUS message"""
        return {
            'timestamp': time.time(),
            'battery_voltage': msg.get('voltages', [0])[0] / 1000,
            'battery_current': msg.get('current_battery', 0) / 100,
            'battery_remaining': msg.get('battery_remaining', 0)
        }
    
    def _parse_servo_output(self, msg: Dict[str, Any]) -> Dict[str, float]:
        """Parse SERVO_OUTPUT_RAW message"""
        return {
            'timestamp': time.time(),
            'servo1': msg.get('servo1_raw', 0),
            'servo2': msg.get('servo2_raw', 0),
            'servo3': msg.get('servo3_raw', 0),
            'servo4': msg.get('servo4_raw', 0)
        }
    
    def _parse_rc_channels(self, msg: Dict[str, Any]) -> Dict[str, float]:
        """Parse RC_CHANNELS message"""
        return {
            'timestamp': time.time(),
            'aileron': (msg.get('chan1_raw', 0) - 1500) / 500,  # Normalize to [-1, 1]
            'elevator': (msg.get('chan2_raw', 0) - 1500) / 500,
            'throttle': (msg.get('chan3_raw', 0) - 1000) / 1000,  # Normalize to [0, 1]
            'rudder': (msg.get('chan4_raw', 0) - 1500) / 500
        }


class CircularBuffer:
    """Circular Buffer for Real-Time Data"""
    
    def __init__(self, size: int):
        self.buffer = deque(maxlen=size)
        self.size = size
    
    def append(self, item: Any):
        """Add item to buffer"""
        self.buffer.append(item)
    
    def get_window(self) -> List[Any]:
        """Get current buffer contents"""
        return list(self.buffer)
    
    def is_full(self) -> bool:
        """Check if buffer is full"""
        return len(self.buffer) == self.size
    
    def clear(self):
        """Clear buffer"""
        self.buffer.clear()


class FeaturePipeline:
    """Real-Time Feature Extraction Pipeline"""
    
    def __init__(self):
        self.feature_extractors = []
        self.feature_cache = {}
    
    def add_extractor(self, extractor: Callable):
        """Add feature extractor to pipeline"""
        self.feature_extractors.append(extractor)
    
    def extract_features(self, telemetry_window: List[Dict[str, float]]) -> Dict[str, Any]:
        """Extract features from telemetry window"""
        features = {}
        
        # Basic statistical features
        features.update(self._extract_statistical_features(telemetry_window))
        
        # Temporal features
        features.update(self._extract_temporal_features(telemetry_window))
        
        # Apply custom extractors
        for extractor in self.feature_extractors:
            try:
                custom_features = extractor(telemetry_window)
                features.update(custom_features)
            except Exception as e:
                logger.error(f"Error in custom feature extractor: {e}")
        
        return features
    
    def _extract_statistical_features(self, window: List[Dict[str, float]]) -> Dict[str, float]:
        """Extract statistical features"""
        if not window:
            return {}
        
        features = {}
        numeric_keys = ['roll', 'pitch', 'yaw', 'altitude', 'velocity_x', 'battery_voltage']
        
        for key in numeric_keys:
            values = [t.get(key, 0) for t in window if key in t]
            if values:
                features[f'{key}_mean'] = np.mean(values)
                features[f'{key}_std'] = np.std(values)
                features[f'{key}_min'] = np.min(values)
                features[f'{key}_max'] = np.max(values)
        
        return features
    
    def _extract_temporal_features(self, window: List[Dict[str, float]]) -> Dict[str, float]:
        """Extract temporal features"""
        if len(window) < 2:
            return {}
        
        features = {}
        
        # Rate of change features
        for key in ['altitude', 'velocity_x', 'battery_voltage']:
            values = [t.get(key, 0) for t in window if key in t]
            if len(values) >= 2:
                derivatives = np.gradient(values)
                features[f'{key}_rate_mean'] = np.mean(derivatives)
                features[f'{key}_rate_std'] = np.std(derivatives)
        
        return features


class PerformanceMonitor:
    """Performance Monitoring for Real-Time Processing"""
    
    def __init__(self):
        self.processing_times = deque(maxlen=1000)
        self.start_time = time.time()
        self.total_processed = 0
    
    def log_processing_time(self, processing_time: Optional[float] = None):
        """Log processing time"""
        if processing_time is None:
            processing_time = 0.01  # Default if not provided
        
        self.processing_times.append(processing_time)
        self.total_processed += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        if not self.processing_times:
            return {}
        
        return {
            'avg_processing_time': np.mean(self.processing_times),
            'max_processing_time': np.max(self.processing_times),
            'min_processing_time': np.min(self.processing_times),
            'total_processed': self.total_processed,
            'uptime_seconds': time.time() - self.start_time,
            'processing_rate_hz': self.total_processed / (time.time() - self.start_time)
        }

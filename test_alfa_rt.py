#!/usr/bin/env python3
"""
Simple test script for ALFA-RT system
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test if all modules can be imported"""
    try:
        import alfa_config
        print("✅ alfa_config imported successfully")
        
        import data_loader
        print("✅ data_loader imported successfully")
        
        import feature_engineering
        print("✅ feature_engineering imported successfully")
        
        import model_architectures
        print("✅ model_architectures imported successfully")
        
        import anomaly_detectors
        print("✅ anomaly_detectors imported successfully")
        
        import realtime_pipeline
        print("✅ realtime_pipeline imported successfully")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_config():
    """Test configuration loading"""
    try:
        import alfa_config
        config = alfa_config.ALFAConfig()
        print("✅ Configuration loaded successfully")
        print(f"   Dataset path: {config.config['data']['dataset_path']}")
        print(f"   Processing frequency: {config.config['real_time']['processing_frequency']} Hz")
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_data_loader():
    """Test data loader"""
    try:
        import alfa_config
        import data_loader
        
        config = alfa_config.ALFAConfig()
        loader = data_loader.ALFADatasetLoader(config)
        print("✅ Data loader initialized successfully")
        
        # Check if dataset files exist
        fusion_file = loader.dataset_path / loader.config.config['data']['fusion_data_file']
        if fusion_file.exists():
            print(f"✅ Fusion data file found: {fusion_file}")
        else:
            print(f"⚠️  Fusion data file not found: {fusion_file}")
            
        return True
    except Exception as e:
        print(f"❌ Data loader error: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 ALFA-RT System Test")
    print("=" * 50)
    
    tests = [
        ("Module Imports", test_imports),
        ("Configuration", test_config),
        ("Data Loader", test_data_loader),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔍 Testing {test_name}...")
        if test_func():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! ALFA-RT system is ready to run.")
        print("\n🚀 To run the system:")
        print("   python alfa_rt_main.py --mode realtime")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

#!/usr/bin/env python
"""
Test script for the ResembleEnhance ComfyUI node
"""

import sys
import os
import torch

# Add the resemble-enhance package to the path
sys.path.insert(0, '../resemble-enhance')

# Import the node
from src.nodes import ResembleEnhance

def test_node_creation():
    """Test that the node can be created and has the correct properties"""
    print("Testing node creation...")
    
    # Create node instance
    node = ResembleEnhance()
    
    # Check properties
    assert node.CATEGORY == "audio", f"Expected category 'audio', got '{node.CATEGORY}'"
    assert node.FUNCTION == "process_audio", f"Expected function 'process_audio', got '{node.FUNCTION}'"
    assert node.RETURN_TYPES == ("AUDIO",), f"Expected return types ('AUDIO',), got {node.RETURN_TYPES}"
    
    print("✓ Node creation test passed")

def test_input_types():
    """Test that the node has the correct input types"""
    print("\nTesting input types...")
    
    input_types = ResembleEnhance.INPUT_TYPES()
    required_inputs = input_types["required"]
    
    # Check required inputs
    expected_inputs = ["audio", "cfm_solver", "cfm_nfe", "cfm_prior_temperature", "denoise_before_enhancement"]
    for expected in expected_inputs:
        assert expected in required_inputs, f"Missing input: {expected}"
    
    # Check solver options
    solver_options = required_inputs["cfm_solver"]
    assert "Midpoint" in solver_options[0], "Midpoint solver option missing"
    assert "RK4" in solver_options[0], "RK4 solver option missing"
    assert "Euler" in solver_options[0], "Euler solver option missing"
    
    # Check numeric ranges
    nfe_config = required_inputs["cfm_nfe"][1]
    assert nfe_config["default"] == 64, f"Expected default NFE 64, got {nfe_config['default']}"
    assert nfe_config["min"] == 1, f"Expected min NFE 1, got {nfe_config['min']}"
    assert nfe_config["max"] == 128, f"Expected max NFE 128, got {nfe_config['max']}"
    
    temp_config = required_inputs["cfm_prior_temperature"][1]
    assert temp_config["default"] == 0.5, f"Expected default temperature 0.5, got {temp_config['default']}"
    assert temp_config["min"] == 0.0, f"Expected min temperature 0.0, got {temp_config['min']}"
    assert temp_config["max"] == 1.0, f"Expected max temperature 1.0, got {temp_config['max']}"
    
    print("✓ Input types test passed")

def test_node_mappings():
    """Test that the node is properly registered"""
    print("\nTesting node mappings...")
    
    from src.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    
    assert "ResembleEnhance" in NODE_CLASS_MAPPINGS, "ResembleEnhance not in NODE_CLASS_MAPPINGS"
    assert NODE_CLASS_MAPPINGS["ResembleEnhance"] == ResembleEnhance, "Wrong class mapping"
    
    assert "ResembleEnhance" in NODE_DISPLAY_NAME_MAPPINGS, "ResembleEnhance not in NODE_DISPLAY_NAME_MAPPINGS"
    assert NODE_DISPLAY_NAME_MAPPINGS["ResembleEnhance"] == "Resemble Enhance", "Wrong display name"
    
    print("✓ Node mappings test passed")

def test_download_utils():
    """Test the download utilities"""
    print("\nTesting download utilities...")
    
    from src.download_utils import ModelDownloader, ensure_models_downloaded
    
    # Test downloader creation
    downloader = ModelDownloader()
    assert downloader.base_dir.exists(), "Downloader base directory doesn't exist"
    
    # Test model path
    model_path = downloader.get_model_path()
    assert model_path.name == "enhancer_stage2", f"Expected model path 'enhancer_stage2', got '{model_path.name}'"
    
    print("✓ Download utilities test passed")

if __name__ == "__main__":
    print("Running ResembleEnhance node tests...\n")
    
    try:
        test_node_creation()
        test_input_types()
        test_node_mappings()
        test_download_utils()
        
        print("\n🎉 All tests passed! The ResembleEnhance node is ready for use.")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
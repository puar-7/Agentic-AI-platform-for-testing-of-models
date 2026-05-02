"""
backend/analysis/spurious/result_serializer.py

Utility to convert nested dictionaries containing PyTorch tensors
and Numpy arrays (produced by the spurious pipeline) into pure
JSON-serializable Python types for MongoDB storage.
"""

import math
import numpy as np
import torch


def make_json_safe(obj):
    """
    Recursively converts tensors, ndarrays, and floats to standard Python types.
    Handles NaN and Infinity.
    """
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            val = obj.item()
            return val if not math.isnan(val) and not math.isinf(val) else None
        return make_json_safe(obj.detach().cpu().numpy())
        
    if isinstance(obj, np.ndarray):
        # Convert arrays to lists. Note: very large arrays should not be 
        # serialized to DB; the caller should drop them if they are heatmaps.
        if obj.size == 1:
            val = obj.item()
            return val if not math.isnan(val) and not math.isinf(val) else None
        return [make_json_safe(x) for x in obj.tolist()]
        
    if isinstance(obj, (np.float32, np.float64, float)):
        return obj if not math.isnan(obj) and not math.isinf(obj) else None
        
    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, tuple):
        return [make_json_safe(v) for v in obj]
        
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
        
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
        
    return obj

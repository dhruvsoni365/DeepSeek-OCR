"""
Memory management utilities for DeepSeek OCR
Provides functions for monitoring and managing memory during large PDF processing
"""

import gc
import os
import json
import psutil
import torch
from typing import List, Dict, Any, Optional
from PIL import Image


class MemoryMonitor:
    """Monitor system and GPU memory usage"""
    
    def __init__(self, enable_logging: bool = True):
        self.enable_logging = enable_logging
        self.process = psutil.Process(os.getpid())
        
    def get_memory_info(self) -> Dict[str, float]:
        """Get current memory usage information"""
        memory_info = {
            'ram_used_gb': self.process.memory_info().rss / (1024 ** 3),
            'ram_percent': self.process.memory_percent(),
        }
        
        if torch.cuda.is_available():
            memory_info['gpu_allocated_gb'] = torch.cuda.memory_allocated() / (1024 ** 3)
            memory_info['gpu_reserved_gb'] = torch.cuda.memory_reserved() / (1024 ** 3)
            memory_info['gpu_max_allocated_gb'] = torch.cuda.max_memory_allocated() / (1024 ** 3)
        
        return memory_info
    
    def log_memory(self, stage: str = ""):
        """Log current memory usage"""
        if not self.enable_logging:
            return
            
        info = self.get_memory_info()
        log_msg = f"[Memory {stage}] RAM: {info['ram_used_gb']:.2f}GB ({info['ram_percent']:.1f}%)"
        
        if torch.cuda.is_available():
            log_msg += f" | GPU: {info['gpu_allocated_gb']:.2f}GB allocated, {info['gpu_reserved_gb']:.2f}GB reserved"
        
        print(log_msg)
        
    def check_memory_threshold(self, ram_threshold_percent: float = 85.0) -> bool:
        """Check if memory usage exceeds threshold"""
        info = self.get_memory_info()
        return info['ram_percent'] > ram_threshold_percent


def cleanup_memory(images: Optional[List[Image.Image]] = None, 
                   tensors: Optional[List[torch.Tensor]] = None,
                   clear_cuda_cache: bool = True,
                   force_gc: bool = True) -> None:
    """
    Comprehensive memory cleanup
    
    Args:
        images: List of PIL images to close and delete
        tensors: List of torch tensors to delete
        clear_cuda_cache: Whether to clear CUDA cache
        force_gc: Whether to force garbage collection
    """
    # Close and delete PIL images
    if images:
        for img in images:
            if img is not None:
                try:
                    img.close()
                except:
                    pass
        images.clear()
    
    # Delete tensors
    if tensors:
        for tensor in tensors:
            if tensor is not None:
                del tensor
        tensors.clear()
    
    # Clear CUDA cache
    if clear_cuda_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # Force garbage collection
    if force_gc:
        gc.collect()


class CheckpointManager:
    """Manage processing checkpoints for resumable processing"""
    
    def __init__(self, checkpoint_dir: str, pdf_name: str):
        self.checkpoint_dir = checkpoint_dir
        self.pdf_name = pdf_name
        self.checkpoint_file = os.path.join(checkpoint_dir, f"{pdf_name}_checkpoint.json")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
    def save_checkpoint(self, chunk_idx: int, total_chunks: int, 
                       processed_pages: List[int], results: List[str]) -> None:
        """Save processing checkpoint"""
        checkpoint_data = {
            'chunk_idx': chunk_idx,
            'total_chunks': total_chunks,
            'processed_pages': processed_pages,
            'results_count': len(results),
            'pdf_name': self.pdf_name
        }
        
        with open(self.checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        
        # Save results separately
        results_file = os.path.join(self.checkpoint_dir, f"{self.pdf_name}_results_{chunk_idx}.json")
        with open(results_file, 'w') as f:
            json.dump(results, f)
    
    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load existing checkpoint if available"""
        if not os.path.exists(self.checkpoint_file):
            return None
        
        try:
            with open(self.checkpoint_file, 'r') as f:
                return json.load(f)
        except:
            return None
    
    def load_results(self, chunk_idx: int) -> List[str]:
        """Load results from a specific chunk"""
        results_file = os.path.join(self.checkpoint_dir, f"{self.pdf_name}_results_{chunk_idx}.json")
        if not os.path.exists(results_file):
            return []
        
        try:
            with open(results_file, 'r') as f:
                return json.load(f)
        except:
            return []
    
    def clear_checkpoint(self) -> None:
        """Clear checkpoint files after successful completion"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
        
        # Remove all result files
        for file in os.listdir(self.checkpoint_dir):
            if file.startswith(f"{self.pdf_name}_results_"):
                os.remove(os.path.join(self.checkpoint_dir, file))


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """Split a list into chunks of specified size"""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def estimate_memory_requirement(num_pages: int, dpi: int = 144, 
                                image_size: int = 640, base_size: int = 1024) -> Dict[str, float]:
    """
    Estimate memory requirements for processing
    
    Args:
        num_pages: Number of PDF pages
        dpi: DPI for PDF rendering
        image_size: Image size for processing
        base_size: Base size for processing
    
    Returns:
        Dictionary with estimated memory requirements in GB
    """
    # Rough estimates based on typical document sizes
    # Average page at 144 DPI: ~8-10 MB per image
    avg_image_size_mb = 10
    
    # Processing overhead (tensors, intermediate results)
    processing_overhead_multiplier = 3
    
    total_image_memory_gb = (num_pages * avg_image_size_mb * processing_overhead_multiplier) / 1024
    
    # Model memory (roughly 8-12 GB for the model itself)
    model_memory_gb = 10
    
    # Recommended chunk size to stay under 16GB RAM
    max_ram_gb = 16
    available_for_images = max_ram_gb - model_memory_gb
    recommended_chunk_size = int((available_for_images * 1024) / (avg_image_size_mb * processing_overhead_multiplier))
    recommended_chunk_size = max(10, min(recommended_chunk_size, 100))  # Between 10-100 pages
    
    return {
        'estimated_total_memory_gb': total_image_memory_gb + model_memory_gb,
        'estimated_image_memory_gb': total_image_memory_gb,
        'model_memory_gb': model_memory_gb,
        'recommended_chunk_size': recommended_chunk_size
    }


def print_memory_recommendation(num_pages: int) -> None:
    """Print memory recommendations for processing"""
    estimates = estimate_memory_requirement(num_pages)
    
    print("\n" + "="*60)
    print("MEMORY USAGE ESTIMATION")
    print("="*60)
    print(f"Total pages: {num_pages}")
    print(f"Estimated total memory: {estimates['estimated_total_memory_gb']:.2f} GB")
    print(f"  - Model memory: {estimates['model_memory_gb']:.2f} GB")
    print(f"  - Image processing: {estimates['estimated_image_memory_gb']:.2f} GB")
    print(f"\nRecommended chunk size: {estimates['recommended_chunk_size']} pages")
    print("="*60 + "\n")

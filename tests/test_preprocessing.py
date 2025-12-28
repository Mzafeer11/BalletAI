"""
Tests for preprocessing module.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessing.joint_mapper import (
    JointMapper, 
    UNIFIED_SKELETON, 
    SKELETON_EDGES,
    get_joint_groups,
    get_mirror_mapping
)
from preprocessing.normalizers import (
    root_center,
    scale_normalize,
    orient_normalize,
    temporal_resample,
    normalize_skeleton
)


class TestJointMapper:
    """Tests for JointMapper class."""
    
    def test_unified_skeleton_has_25_joints(self):
        """Verify unified skeleton has exactly 25 joints."""
        assert len(UNIFIED_SKELETON) == 25
    
    def test_skeleton_edges_valid(self):
        """Verify all skeleton edges reference valid joints."""
        for i, j in SKELETON_EDGES:
            assert 0 <= i < 25, f"Invalid joint index: {i}"
            assert 0 <= j < 25, f"Invalid joint index: {j}"
    
    def test_smpl_mapper_initialization(self):
        """Test SMPL joint mapper initialization."""
        mapper = JointMapper(source_format="smpl")
        assert mapper.source_format == "smpl"
    
    def test_smpl_to_unified_mapping(self):
        """Test mapping from SMPL to unified format."""
        mapper = JointMapper(source_format="smpl")
        
        # Create dummy SMPL skeleton (24 joints)
        smpl_skeleton = np.random.randn(100, 24, 3)
        
        # Map to unified format
        unified = mapper.map_joints(smpl_skeleton)
        
        # Should have 25 joints
        assert unified.shape == (100, 25, 3)
    
    def test_adjacency_matrix_shape(self):
        """Test adjacency matrix has correct shape."""
        mapper = JointMapper()
        adj = mapper.get_adjacency_matrix()
        
        assert adj.shape == (25, 25)
    
    def test_adjacency_matrix_symmetric(self):
        """Test adjacency matrix is symmetric."""
        mapper = JointMapper()
        adj = mapper.get_adjacency_matrix()
        
        np.testing.assert_array_equal(adj, adj.T)
    
    def test_normalized_adjacency(self):
        """Test normalized adjacency computation."""
        mapper = JointMapper()
        norm_adj = mapper.get_normalized_adjacency()
        
        assert norm_adj.shape == (25, 25)
        assert norm_adj.dtype == np.float32


class TestNormalizers:
    """Tests for normalization functions."""
    
    def test_root_center(self):
        """Test root centering moves root to origin."""
        # Create skeleton with non-zero root
        skeleton = np.random.randn(50, 25, 3)
        skeleton[:, 0, :] = [1, 2, 3]  # Set root position
        
        centered = root_center(skeleton, root_joint=0)
        
        # Root should be at origin
        np.testing.assert_allclose(centered[:, 0, :], 0, atol=1e-7)
    
    def test_root_center_single_frame(self):
        """Test root centering works on single frame."""
        skeleton = np.random.randn(25, 3)
        skeleton[0] = [1, 2, 3]
        
        centered = root_center(skeleton, root_joint=0)
        
        assert centered.shape == (25, 3)
        np.testing.assert_allclose(centered[0], 0, atol=1e-7)
    
    def test_scale_normalize(self):
        """Test scale normalization."""
        skeleton = np.random.randn(50, 25, 3) * 100  # Large scale
        
        normalized, scale = scale_normalize(skeleton)
        
        # Scale factor should be computed
        assert scale > 0
        
        # Normalized skeleton should have reasonable scale
        assert np.abs(normalized).max() < 10
    
    def test_temporal_resample_upsample(self):
        """Test temporal resampling (upsampling)."""
        skeleton = np.random.randn(30, 25, 3)
        
        resampled = temporal_resample(skeleton, target_frames=90)
        
        assert resampled.shape == (90, 25, 3)
    
    def test_temporal_resample_downsample(self):
        """Test temporal resampling (downsampling)."""
        skeleton = np.random.randn(120, 25, 3)
        
        resampled = temporal_resample(skeleton, target_frames=90)
        
        assert resampled.shape == (90, 25, 3)
    
    def test_temporal_resample_same_length(self):
        """Test temporal resampling with same length."""
        skeleton = np.random.randn(90, 25, 3)
        
        resampled = temporal_resample(skeleton, target_frames=90)
        
        assert resampled.shape == (90, 25, 3)
        np.testing.assert_allclose(resampled, skeleton, atol=1e-7)
    
    def test_normalize_skeleton_full_pipeline(self):
        """Test full normalization pipeline."""
        skeleton = np.random.randn(60, 25, 3) * 50
        
        normalized, stats = normalize_skeleton(skeleton, target_frames=90)
        
        assert normalized.shape == (90, 25, 3)
        assert 'scale_factor' in stats


class TestJointGroups:
    """Tests for joint grouping utilities."""
    
    def test_get_joint_groups(self):
        """Test joint groups are valid."""
        groups = get_joint_groups()
        
        assert 'spine' in groups
        assert 'left_arm' in groups
        assert 'right_arm' in groups
        assert 'left_leg' in groups
        assert 'right_leg' in groups
        
        # All indices should be valid
        for group_name, indices in groups.items():
            for idx in indices:
                assert 0 <= idx < 25, f"Invalid index {idx} in group {group_name}"
    
    def test_mirror_mapping_symmetric(self):
        """Test mirror mapping is symmetric."""
        mapping = get_mirror_mapping()
        
        for i, j in mapping.items():
            assert mapping[j] == i, f"Mirror mapping not symmetric: {i} -> {j}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

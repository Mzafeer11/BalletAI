"""
Visualization utilities for skeleton motion data.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from typing import List, Optional, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

# Import skeleton configuration
try:
    from src.preprocessing.joint_mapper import SKELETON_EDGES, JOINT_NAMES, get_joint_groups
except ImportError:
    SKELETON_EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 24),
        (3, 22), (22, 6), (6, 7), (7, 8), (8, 9),
        (3, 23), (23, 10), (10, 11), (11, 12), (12, 13),
        (0, 14), (14, 15), (15, 16), (16, 17),
        (0, 18), (18, 19), (19, 20), (20, 21),
    ]
    JOINT_NAMES = {i: f"joint_{i}" for i in range(25)}


def plot_skeleton_2d(
    pose: np.ndarray,
    ax: Optional[plt.Axes] = None,
    color: str = 'blue',
    title: Optional[str] = None,
    show_labels: bool = False
) -> plt.Axes:
    """
    Plot a single skeleton pose in 2D (XY projection).
    
    Args:
        pose: Joint positions, shape (J, 3) or (J, 2)
        ax: Matplotlib axes (created if None)
        color: Color for skeleton
        title: Optional title
        show_labels: Whether to show joint labels
        
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    # Use X and Y coordinates
    x = pose[:, 0]
    y = pose[:, 1]
    
    # Plot joints
    ax.scatter(x, y, c=color, s=50, zorder=3)
    
    # Plot bones
    for i, j in SKELETON_EDGES:
        if i < len(x) and j < len(x):
            ax.plot([x[i], x[j]], [y[i], y[j]], c=color, linewidth=2)
    
    # Add labels
    if show_labels:
        for idx, (xi, yi) in enumerate(zip(x, y)):
            label = JOINT_NAMES.get(idx, str(idx))
            ax.annotate(label, (xi, yi), fontsize=6)
    
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    
    if title:
        ax.set_title(title)
    
    return ax


def plot_skeleton_3d(
    pose: np.ndarray,
    ax: Optional[plt.Axes] = None,
    color: str = 'blue',
    title: Optional[str] = None
) -> plt.Axes:
    """
    Plot a single skeleton pose in 3D.
    
    Args:
        pose: Joint positions, shape (J, 3)
        ax: Matplotlib 3D axes (created if None)
        color: Color for skeleton
        title: Optional title
        
    Returns:
        Matplotlib 3D axes
    """
    if ax is None:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
    
    x, y, z = pose[:, 0], pose[:, 1], pose[:, 2]
    
    # Plot joints
    ax.scatter(x, y, z, c=color, s=50)
    
    # Plot bones
    for i, j in SKELETON_EDGES:
        if i < len(x) and j < len(x):
            ax.plot([x[i], x[j]], [y[i], y[j]], [z[i], z[j]], c=color, linewidth=2)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    if title:
        ax.set_title(title)
    
    return ax


def animate_skeleton(
    motion: np.ndarray,
    fps: int = 30,
    color: str = 'blue',
    title: Optional[str] = None,
    save_path: Optional[str] = None
) -> animation.FuncAnimation:
    """
    Create animation of skeleton motion.
    
    Args:
        motion: Motion sequence, shape (T, J, 3) or (T, J, 2)
        fps: Frames per second
        color: Skeleton color
        title: Animation title
        save_path: Optional path to save animation
        
    Returns:
        Matplotlib animation object
    """
    T, J, C = motion.shape
    is_3d = C == 3
    
    fig = plt.figure(figsize=(10, 10))
    
    if is_3d:
        ax = fig.add_subplot(111, projection='3d')
    else:
        ax = fig.add_subplot(111)
    
    def init():
        ax.clear()
        return []
    
    def update(frame):
        ax.clear()
        
        pose = motion[frame]
        
        if is_3d:
            plot_skeleton_3d(pose, ax=ax, color=color)
            # Set consistent limits
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
            ax.set_zlim(-1.5, 1.5)
        else:
            plot_skeleton_2d(pose, ax=ax, color=color)
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
        
        frame_title = f"{title} - Frame {frame}/{T}" if title else f"Frame {frame}/{T}"
        ax.set_title(frame_title)
        
        return []
    
    anim = animation.FuncAnimation(
        fig, update, frames=T, init_func=init,
        interval=1000/fps, blit=False
    )
    
    if save_path:
        anim.save(save_path, writer='pillow', fps=fps)
        logger.info(f"Saved animation to {save_path}")
    
    return anim


def plot_motion_comparison(
    motion1: np.ndarray,
    motion2: np.ndarray,
    frame_idx: int = 0,
    labels: Tuple[str, str] = ('Motion 1', 'Motion 2'),
    title: Optional[str] = None
) -> plt.Figure:
    """
    Plot two motions side by side for comparison.
    
    Args:
        motion1: First motion, shape (T, J, 3)
        motion2: Second motion, shape (T, J, 3)
        frame_idx: Frame index to plot
        labels: Labels for the two motions
        title: Optional title
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    plot_skeleton_2d(motion1[frame_idx], ax=axes[0], color='blue', title=labels[0])
    plot_skeleton_2d(motion2[frame_idx], ax=axes[1], color='red', title=labels[1])
    
    if title:
        fig.suptitle(title)
    
    plt.tight_layout()
    return fig


def plot_joint_trajectory(
    motion: np.ndarray,
    joint_idx: int,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None
) -> plt.Axes:
    """
    Plot trajectory of a single joint over time.
    
    Args:
        motion: Motion sequence, shape (T, J, 3)
        joint_idx: Index of joint to plot
        ax: Matplotlib axes
        title: Optional title
        
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))
    
    T = motion.shape[0]
    times = np.arange(T)
    
    ax.plot(times, motion[:, joint_idx, 0], label='X', color='red')
    ax.plot(times, motion[:, joint_idx, 1], label='Y', color='green')
    if motion.shape[2] >= 3:
        ax.plot(times, motion[:, joint_idx, 2], label='Z', color='blue')
    
    ax.set_xlabel('Frame')
    ax.set_ylabel('Position')
    ax.legend()
    
    joint_name = JOINT_NAMES.get(joint_idx, f"Joint {joint_idx}")
    title = title or f"Trajectory of {joint_name}"
    ax.set_title(title)
    
    return ax


def plot_deviation_heatmap(
    deviations: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None
) -> plt.Axes:
    """
    Plot heatmap of joint deviations.
    
    Args:
        deviations: Deviation values, shape (J, 3) or (J,)
        ax: Matplotlib axes
        title: Optional title
        
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    if deviations.ndim == 1:
        deviations = deviations.reshape(-1, 1)
    
    J = deviations.shape[0]
    
    # Create heatmap
    im = ax.imshow(deviations.T, aspect='auto', cmap='RdYlGn_r')
    
    # Labels
    joint_labels = [JOINT_NAMES.get(i, str(i)) for i in range(J)]
    ax.set_xticks(range(J))
    ax.set_xticklabels(joint_labels, rotation=45, ha='right', fontsize=8)
    
    if deviations.shape[1] == 3:
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['X', 'Y', 'Z'])
    
    plt.colorbar(im, ax=ax, label='Deviation')
    
    title = title or 'Joint Deviations'
    ax.set_title(title)
    
    return ax

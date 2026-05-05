"""
Visualization utilities for ReasoningDemonstration and DemonstrationFile.

This module provides tools to visualize demonstrations created for VLA training,
including base64-encoded images and conversation messages.
"""

import base64
import re
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from PIL import Image

from nuplan.planning.simulation.reasoning_demonstration import DemonstrationFile, ReasoningDemonstration


def extract_camera_direction(image_path: str) -> str:
    """
    Extract camera direction from image path.
    
    Camera naming convention:
    - CAM_F0: Front camera
    - CAM_L0, CAM_L1: Left cameras
    - CAM_R0, CAM_R1: Right cameras
    - CAM_B0: Back camera
    
    :param image_path: Path to image containing camera code.
    :return: Human-readable camera direction (e.g., "Front (F0)").
    
    Example:
        >>> extract_camera_direction("/path/to/CAM_F0/image.jpg")
        "Front (F0)"
    """
    # Extract CAM_XX from path
    match = re.search(r'CAM_([FLRB]\d+)', str(image_path))
    if match:
        cam_code = match.group(1)
        # Map to readable names
        direction_map = {
            'F': 'Front',
            'L': 'Left',
            'R': 'Right',
            'B': 'Back'
        }
        direction = direction_map.get(cam_code[0], 'Unknown')
        return f"{direction} ({cam_code})"
    return "Camera"


def decode_base64_image(base64_string: str) -> Image.Image:
    """
    Decode a base64-encoded image string to PIL Image, or load from file path.
    
    This function handles both:
    - Base64-encoded image strings (e.g., "data:image/png;base64,...")
    - File paths to image files (e.g., "/path/to/image.jpg")
    
    :param base64_string: Base64-encoded image string or file path.
    :return: PIL Image object.
    """
    # Check if it's a file path
    if base64_string.startswith('/') or base64_string.startswith('./') or base64_string.startswith('../'):
        # It's a file path
        try:
            image_path = Path(base64_string)
            if image_path.exists():
                return Image.open(image_path)
            else:
                raise FileNotFoundError(f"Image file not found: {image_path}")
        except Exception as e:
            raise ValueError(f"Failed to load image from path '{base64_string}': {e}")
    
    # Otherwise, treat as base64
    try:
        # Remove data URI prefix if present (e.g., "data:image/png;base64,")
        if "base64," in base64_string:
            base64_string = base64_string.split("base64,")[1]
        
        image_bytes = base64.b64decode(base64_string)
        image = Image.open(BytesIO(image_bytes))
        return image
    except Exception as e:
        raise ValueError(f"Failed to decode base64 image: {e}")


def visualize_demonstration(
    demonstration: ReasoningDemonstration,
    max_images_per_row: int = 4,
    figsize: Optional[Tuple[int, int]] = None,
    show_messages: bool = True,
    max_message_length: int = 100,
) -> plt.Figure:
    """
    Visualize a single ReasoningDemonstration with images and messages.
    
    :param demonstration: The demonstration to visualize.
    :param max_images_per_row: Maximum number of images to display per row.
    :param figsize: Figure size (width, height). If None, automatically determined.
    :param show_messages: Whether to show conversation messages.
    :param max_message_length: Maximum length of message text to display.
    :return: Matplotlib figure.
    """
    num_images = len(demonstration.images)
    num_messages = len(demonstration.messages)
    
    # Decode all images
    images = [decode_base64_image(img_str) for img_str in demonstration.images]
    
    # Calculate grid layout
    num_rows = (num_images + max_images_per_row - 1) // max_images_per_row
    num_cols = min(num_images, max_images_per_row)
    
    # Determine figure size
    if figsize is None:
        fig_width = 4 * num_cols
        fig_height = 4 * num_rows
        if show_messages and num_messages > 0:
            fig_height += 3  # Extra space for messages
        figsize = (fig_width, fig_height)
    
    # Create figure with gridspec for flexible layout
    if show_messages and num_messages > 0:
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(num_rows + 1, num_cols, figure=fig, height_ratios=[1] * num_rows + [0.3])
    else:
        fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize, squeeze=False)
    
    # Plot images with camera direction labels
    for idx, img in enumerate(images):
        row = idx // max_images_per_row
        col = idx % max_images_per_row
        
        if show_messages and num_messages > 0:
            ax = fig.add_subplot(gs[row, col])
        else:
            ax = axes[row, col]
        
        ax.imshow(np.array(img))
        
        # Show camera direction
        camera_dir = extract_camera_direction(demonstration.images[idx])
        ax.set_title(camera_dir, fontsize=10, fontweight='bold', color='darkblue')
        ax.axis('off')
    
    # Hide empty subplots
    if not (show_messages and num_messages > 0):
        for idx in range(num_images, num_rows * num_cols):
            row = idx // max_images_per_row
            col = idx % max_images_per_row
            axes[row, col].axis('off')
    
    # Add messages section
    if show_messages and num_messages > 0:
        ax_msg = fig.add_subplot(gs[num_rows, :])
        ax_msg.axis('off')
        
        # Format messages
        msg_text = f"Demonstration ID: {demonstration.id}\n\n"
        for i, msg in enumerate(demonstration.messages):
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            
            # Truncate long messages
            if len(content) > max_message_length:
                content = content[:max_message_length] + "..."
            
            msg_text += f"[{role}]: {content}\n"
        
        ax_msg.text(
            0.05, 0.95, msg_text,
            verticalalignment='top',
            fontsize=8,
            family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
        )
    
    fig.suptitle(f"Reasoning Demonstration: {demonstration.id}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def visualize_demonstration_grid(
    demonstration: ReasoningDemonstration,
    max_images: Optional[int] = None,
    grid_cols: int = 4,
    figsize: Tuple[int, int] = (16, 12),
) -> plt.Figure:
    """
    Visualize demonstration images in a compact grid layout.
    
    :param demonstration: The demonstration to visualize.
    :param max_images: Maximum number of images to display. If None, show all.
    :param grid_cols: Number of columns in the grid.
    :param figsize: Figure size (width, height).
    :return: Matplotlib figure.
    """
    images = [decode_base64_image(img_str) for img_str in demonstration.images]
    
    if max_images:
        images = images[:max_images]
    
    num_images = len(images)
    grid_rows = (num_images + grid_cols - 1) // grid_cols
    
    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=figsize)
    
    if grid_rows == 1 and grid_cols == 1:
        axes = np.array([[axes]])
    elif grid_rows == 1 or grid_cols == 1:
        axes = axes.reshape(grid_rows, grid_cols)
    
    for idx, img in enumerate(images):
        row = idx // grid_cols
        col = idx % grid_cols
        ax = axes[row, col]
        ax.imshow(np.array(img))
        
        # Show camera direction instead of frame number
        camera_dir = extract_camera_direction(demonstration.images[idx])
        ax.set_title(camera_dir, fontsize=9, fontweight='bold', color='darkblue')
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(num_images, grid_rows * grid_cols):
        row = idx // grid_cols
        col = idx % grid_cols
        axes[row, col].axis('off')
    
    fig.suptitle(f"Demonstration Grid: {demonstration.id}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def visualize_demonstration_file(
    demonstration_file: Union[DemonstrationFile, str, Path],
    max_demonstrations: Optional[int] = None,
    images_per_demo: int = 4,
    output_pdf: Optional[Path] = None,
) -> List[plt.Figure]:
    """
    Visualize all demonstrations in a DemonstrationFile.
    
    :param demonstration_file: DemonstrationFile object or path to file.
    :param max_demonstrations: Maximum number of demonstrations to visualize. If None, show all.
    :param images_per_demo: Maximum number of images to show per demonstration.
    :param output_pdf: Optional path to save visualizations as PDF.
    :return: List of matplotlib figures.
    """
    # Load file if path is provided
    if isinstance(demonstration_file, (str, Path)):
        demonstration_file = DemonstrationFile.load_data(Path(demonstration_file))
    
    demonstrations = demonstration_file.demonstrations
    
    if max_demonstrations:
        demonstrations = demonstrations[:max_demonstrations]
    
    figures = []
    
    # Create figures for each demonstration
    for demo in demonstrations:
        fig = visualize_demonstration_grid(
            demo,
            max_images=images_per_demo,
            grid_cols=4,
            figsize=(16, 10)
        )
        figures.append(fig)
    
    # Save to PDF if requested
    if output_pdf:
        output_pdf = Path(output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        
        with PdfPages(output_pdf) as pdf:
            for fig in figures:
                pdf.savefig(fig, bbox_inches='tight')
        
        print(f"Saved {len(figures)} demonstrations to {output_pdf}")
    
    return figures


def create_demonstration_summary(
    demonstration_file: Union[DemonstrationFile, str, Path],
    figsize: Tuple[int, int] = (14, 10),
) -> plt.Figure:
    """
    Create a summary visualization of a DemonstrationFile showing statistics and samples.
    
    :param demonstration_file: DemonstrationFile object or path to file.
    :param figsize: Figure size (width, height).
    :return: Matplotlib figure with summary information.
    """
    # Load file if path is provided
    if isinstance(demonstration_file, (str, Path)):
        demonstration_file = DemonstrationFile.load_data(Path(demonstration_file))
    
    demonstrations = demonstration_file.demonstrations
    num_demos = len(demonstrations)
    
    # Collect statistics
    num_images_per_demo = [len(demo.images) for demo in demonstrations]
    num_messages_per_demo = [len(demo.messages) for demo in demonstrations]
    
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle(
        f"Demonstration File Summary\n{demonstration_file.file_path.name}",
        fontsize=14,
        fontweight='bold'
    )
    
    # Statistics text
    ax_stats = fig.add_subplot(gs[0, :])
    ax_stats.axis('off')
    stats_text = f"""
    File: {demonstration_file.file_path}
    Compression: {'Enabled' if demonstration_file.use_compression else 'Disabled'}
    Total Demonstrations: {num_demos}
    
    Images per demonstration:
        Mean: {np.mean(num_images_per_demo):.1f}
        Min: {np.min(num_images_per_demo)}
        Max: {np.max(num_images_per_demo)}
    
    Messages per demonstration:
        Mean: {np.mean(num_messages_per_demo):.1f}
        Min: {np.min(num_messages_per_demo)}
        Max: {np.max(num_messages_per_demo)}
    """
    ax_stats.text(
        0.05, 0.95, stats_text,
        verticalalignment='top',
        fontsize=10,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3)
    )
    
    # Histogram of images per demonstration
    ax_img_hist = fig.add_subplot(gs[1, 0:2])
    ax_img_hist.hist(num_images_per_demo, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    ax_img_hist.set_xlabel('Number of Images', fontsize=10)
    ax_img_hist.set_ylabel('Frequency', fontsize=10)
    ax_img_hist.set_title('Distribution of Images per Demonstration', fontsize=11)
    ax_img_hist.grid(True, alpha=0.3)
    
    # Histogram of messages per demonstration
    ax_msg_hist = fig.add_subplot(gs[1, 2])
    ax_msg_hist.hist(num_messages_per_demo, bins=10, color='coral', edgecolor='black', alpha=0.7)
    ax_msg_hist.set_xlabel('Number of Messages', fontsize=10)
    ax_msg_hist.set_ylabel('Frequency', fontsize=10)
    ax_msg_hist.set_title('Messages Distribution', fontsize=11)
    ax_msg_hist.grid(True, alpha=0.3)
    
    # Sample images from first few demonstrations
    sample_demos = demonstrations[:min(3, num_demos)]
    for i, demo in enumerate(sample_demos):
        if demo.images:
            ax_sample = fig.add_subplot(gs[2, i])
            img = decode_base64_image(demo.images[0])
            ax_sample.imshow(np.array(img))
            ax_sample.set_title(f"Sample: {demo.id[:20]}...", fontsize=8)
            ax_sample.axis('off')
    
    return fig


def export_demonstration_images(
    demonstration: ReasoningDemonstration,
    output_dir: Path,
    image_format: str = 'png',
) -> List[Path]:
    """
    Export all images from a demonstration to individual files.
    
    :param demonstration: The demonstration to export.
    :param output_dir: Directory to save images.
    :param image_format: Image format (png, jpg, etc.).
    :return: List of saved image paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    
    for idx, img_str in enumerate(demonstration.images):
        img = decode_base64_image(img_str)
        
        # Create filename
        filename = f"{demonstration.id}_frame_{idx:04d}.{image_format}"
        filepath = output_dir / filename
        
        # Save image
        img.save(filepath)
        saved_paths.append(filepath)
    
    print(f"Exported {len(saved_paths)} images to {output_dir}")
    return saved_paths


def create_demonstration_video(
    demonstration: ReasoningDemonstration,
    output_path: Path,
    fps: int = 10,
    codec: str = 'mp4v',
) -> Path:
    """
    Create a video from demonstration images.
    
    Requires opencv-python to be installed.
    
    :param demonstration: The demonstration to convert.
    :param output_path: Path to save video file.
    :param fps: Frames per second.
    :param codec: Video codec to use.
    :return: Path to saved video.
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python is required for video creation. Install with: pip install opencv-python")
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Decode images
    images = [decode_base64_image(img_str) for img_str in demonstration.images]
    
    if not images:
        raise ValueError("No images to create video from")
    
    # Get dimensions from first image
    first_img = np.array(images[0])
    height, width = first_img.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    video_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Write frames
    for img in images:
        frame = np.array(img)
        # Convert RGB to BGR for OpenCV
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame)
    
    video_writer.release()
    
    print(f"Created video: {output_path} ({len(images)} frames at {fps} FPS)")
    return output_path

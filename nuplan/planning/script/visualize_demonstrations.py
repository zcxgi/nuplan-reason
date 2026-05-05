#!/usr/bin/env python3
"""
Command-line script to visualize DemonstrationFile objects.

This script provides a quick way to visualize demonstration files without
opening a Jupyter notebook.

Usage examples:

    # Create a summary visualization
    python visualize_demonstrations.py --file path/to/demo.json --summary

    # Visualize specific demonstrations
    python visualize_demonstrations.py --file path/to/demo.json --demo-indices 0 1 2

    # Export to PDF
    python visualize_demonstrations.py --file path/to/demo.json --output report.pdf

    # Export images from a demonstration
    python visualize_demonstrations.py --file path/to/demo.json --demo-index 0 --export-images output_dir/

    # Create a video
    python visualize_demonstrations.py --file path/to/demo.json --demo-index 0 --video output.mp4
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt

from nuplan.planning.simulation.reasoning_demonstration import DemonstrationFile
from nuplan.planning.simulation.visualization.demonstration_visualization import (
    create_demonstration_summary,
    create_demonstration_video,
    export_demonstration_images,
    visualize_demonstration,
    visualize_demonstration_file,
    visualize_demonstration_grid,
)
from nuplan.planning.simulation.visualization.demonstration_map_visualization import (
    ScenarioFinder,
    visualize_demonstration_with_map,
    visualize_demonstration_file_with_maps,
    create_side_by_side_visualization,
)


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    :return: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Visualize DemonstrationFile objects",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--file', '-f',
        type=str,
        required=True,
        help='Path to demonstration file (.json or .json.xz)'
    )
    
    parser.add_argument(
        '--summary', '-s',
        action='store_true',
        help='Create a summary visualization of the entire file'
    )
    
    parser.add_argument(
        '--demo-index', '-d',
        type=int,
        help='Index of a specific demonstration to visualize'
    )
    
    parser.add_argument(
        '--demo-indices',
        type=int,
        nargs='+',
        help='Indices of multiple demonstrations to visualize'
    )
    
    parser.add_argument(
        '--max-demos',
        type=int,
        default=None,
        help='Maximum number of demonstrations to visualize (default: all)'
    )
    
    parser.add_argument(
        '--images-per-demo',
        type=int,
        default=8,
        help='Maximum number of images per demonstration (default: 8)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output path for PDF report'
    )
    
    parser.add_argument(
        '--export-images',
        type=str,
        help='Directory to export images (requires --demo-index)'
    )
    
    parser.add_argument(
        '--image-format',
        type=str,
        default='png',
        choices=['png', 'jpg', 'jpeg', 'bmp'],
        help='Image format for export (default: png)'
    )
    
    parser.add_argument(
        '--video',
        type=str,
        help='Output path for video file (requires --demo-index)'
    )
    
    parser.add_argument(
        '--fps',
        type=int,
        default=10,
        help='Frames per second for video (default: 10)'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Do not display plots (useful when only saving to file)'
    )
    
    parser.add_argument(
        '--grid-cols',
        type=int,
        default=4,
        help='Number of columns in image grid (default: 4)'
    )
    
    # Map visualization arguments
    parser.add_argument(
        '--with-map',
        action='store_true',
        help='Include map and trajectory visualization (requires data-root and map-root)'
    )
    
    parser.add_argument(
        '--data-root',
        type=str,
        help='Path to nuPlan data root (contains .db files)'
    )
    
    parser.add_argument(
        '--map-root',
        type=str,
        help='Path to map database root'
    )
    
    parser.add_argument(
        '--map-version',
        type=str,
        default='nuplan-maps-v1.0',
        help='Map version to use (default: nuplan-maps-v1.0)'
    )
    
    parser.add_argument(
        '--map-radius',
        type=float,
        default=80.0,
        help='Radius for map visualization in meters (default: 80.0)'
    )
    
    return parser.parse_args()


def main() -> int:
    """
    Main function for the visualization script.
    
    :return: Exit code (0 for success, 1 for error).
    """
    args = parse_args()
    
    # Validate file path
    file_path = Path(args.file)
    if not file_path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        return 1
    
    try:
        # Load demonstration file
        print(f"Loading demonstration file: {file_path}")
        demo_file = DemonstrationFile.load_data(file_path)
        print(f"Loaded {len(demo_file.demonstrations)} demonstrations")
        
        # Initialize scenario finder if map visualization requested
        scenario_finder = None
        if args.with_map:
            if not args.data_root or not args.map_root:
                print("Error: --with-map requires both --data-root and --map-root", file=sys.stderr)
                return 1
            
            print(f"Initializing scenario finder...")
            print(f"  Data root: {args.data_root}")
            print(f"  Map root: {args.map_root}")
            scenario_finder = ScenarioFinder(
                data_root=args.data_root,
                map_root=args.map_root,
                map_version=args.map_version,
            )
        
        # Summary visualization
        if args.summary:
            print("Creating summary visualization...")
            fig = create_demonstration_summary(demo_file)
            
            if not args.no_display:
                plt.show()
            
            if args.output:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(output_path, bbox_inches='tight', dpi=150)
                print(f"Saved summary to: {output_path}")
        
        # Visualize specific demonstration by index
        elif args.demo_index is not None:
            idx = args.demo_index
            
            if idx < 0 or idx >= len(demo_file.demonstrations):
                print(f"Error: Invalid demo index {idx}. Valid range: 0-{len(demo_file.demonstrations)-1}",
                      file=sys.stderr)
                return 1
            
            demo = demo_file.demonstrations[idx]
            print(f"Visualizing demonstration {idx}: {demo.id}")
            print(f"  Images: {len(demo.images)}")
            print(f"  Messages: {len(demo.messages)}")
            
            # Export images if requested
            if args.export_images:
                output_dir = Path(args.export_images)
                print(f"Exporting images to: {output_dir}")
                saved_paths = export_demonstration_images(
                    demo,
                    output_dir=output_dir,
                    image_format=args.image_format
                )
                print(f"Exported {len(saved_paths)} images")
            
            # Create video if requested
            if args.video:
                video_path = Path(args.video)
                print(f"Creating video: {video_path}")
                create_demonstration_video(
                    demo,
                    output_path=video_path,
                    fps=args.fps
                )
                print(f"Video created successfully")
            
            # Create visualization
            if scenario_finder:
                # Use map visualization
                fig = visualize_demonstration_with_map(
                    demo,
                    scenario_finder,
                    max_images=args.images_per_demo,
                    map_radius=args.map_radius,
                )
            else:
                # Use regular grid visualization
                fig = visualize_demonstration_grid(
                    demo,
                    max_images=args.images_per_demo,
                    grid_cols=args.grid_cols
                )
            
            if fig:
                if not args.no_display:
                    plt.show()
                
                if args.output:
                    output_path = Path(args.output)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    fig.savefig(output_path, bbox_inches='tight', dpi=150)
                    print(f"Saved visualization to: {output_path}")
            else:
                print(f"Warning: Could not create visualization for demo {idx}")
        
        # Visualize multiple demonstrations by indices
        elif args.demo_indices:
            print(f"Visualizing demonstrations: {args.demo_indices}")
            
            for idx in args.demo_indices:
                if idx < 0 or idx >= len(demo_file.demonstrations):
                    print(f"Warning: Skipping invalid demo index {idx}", file=sys.stderr)
                    continue
                
                demo = demo_file.demonstrations[idx]
                print(f"  Demo {idx}: {demo.id} ({len(demo.images)} images)")
                
                if scenario_finder:
                    # Use map visualization
                    fig = visualize_demonstration_with_map(
                        demo,
                        scenario_finder,
                        max_images=args.images_per_demo,
                        map_radius=args.map_radius,
                    )
                else:
                    # Use regular grid visualization
                    fig = visualize_demonstration_grid(
                        demo,
                        max_images=args.images_per_demo,
                        grid_cols=args.grid_cols
                    )
                
                if fig and not args.no_display:
                    plt.show()
        
        # Visualize all/multiple demonstrations
        else:
            print(f"Visualizing demonstrations (max: {args.max_demos or 'all'})...")
            
            if scenario_finder:
                # Use map visualization
                figures = visualize_demonstration_file_with_maps(
                    demo_file,
                    scenario_finder,
                    max_demonstrations=args.max_demos,
                    images_per_demo=args.images_per_demo,
                    output_pdf=Path(args.output) if args.output else None,
                    map_radius=args.map_radius,
                )
            else:
                # Use regular visualization
                figures = visualize_demonstration_file(
                    demo_file,
                    max_demonstrations=args.max_demos,
                    images_per_demo=args.images_per_demo,
                    output_pdf=Path(args.output) if args.output else None
                )
            
            if not args.no_display:
                for fig in figures:
                    plt.show()
        
        print("Visualization complete!")
        return 0
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())

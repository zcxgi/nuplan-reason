# Demonstration Visualization

Comprehensive visualization tools for `DemonstrationFile` objects with camera images, maps, and agent trajectories.

## Quick Links

- **📖 Complete Guide:** See `DEMONSTRATION_VISUALIZATION_GUIDE.md` in project root
- **💻 Unified Script:** `nuplan/planning/script/visualize_demonstrations.py`
- **📝 Examples:** `nuplan/planning/simulation/visualization/examples.py`

## Overview

The `DemonstrationFile` format stores:
- **Multiple demonstrations** per file
- Each demonstration contains:
  - `id`: Unique identifier (e.g., scenario token)
  - `images`: Image sequences as either:
    - File paths to image files (e.g., `/path/to/image.jpg`)
    - Base64-encoded image strings (e.g., `data:image/png;base64,...`)
  - `messages`: Conversation messages for VLA training

The visualization module automatically handles both image formats.

## Features

### 1. Core Visualization Functions (Basic)

#### `visualize_demonstration()`
Visualize a single demonstration with images and conversation messages.

```python
from nuplan.planning.simulation.visualization.demonstration_visualization import visualize_demonstration

fig = visualize_demonstration(
    demonstration,
    max_images_per_row=4,
    show_messages=True,
    max_message_length=100
)
plt.show()
```

#### `visualize_demonstration_grid()`
Display images in a compact grid layout.

```python
fig = visualize_demonstration_grid(
    demonstration,
    max_images=16,
    grid_cols=4,
    figsize=(16, 12)
)
```

#### `visualize_demonstration_file()`
Visualize all demonstrations in a file.

```python
figures = visualize_demonstration_file(
    demo_file,
    max_demonstrations=10,
    images_per_demo=8,
    output_pdf="report.pdf"  # Optional: save to PDF
)
```

#### `create_demonstration_summary()`
Create a summary with statistics and sample images.

```python
fig = create_demonstration_summary(demo_file)
plt.show()
```

### 2. Map and Trajectory Visualization Functions (Advanced)

**NEW:** Enhanced visualizations that show camera images alongside map views and agent trajectories.

#### `ScenarioFinder` Class
Find and load scenarios from demonstration IDs.

```python
from nuplan.planning.simulation.visualization.demonstration_map_visualization import ScenarioFinder

scenario_finder = ScenarioFinder(
    data_root="dataset/nuplan-v1.1",  # Contains .db files
    map_root="dataset/maps",           # Contains map database
    map_version="nuplan-maps-v1.0"
)
```

#### `visualize_demonstration_with_map()`
Visualize demonstration with camera images AND map view showing ego trajectory and agents.

```python
from nuplan.planning.simulation.visualization.demonstration_map_visualization import (
    visualize_demonstration_with_map
)

fig = visualize_demonstration_with_map(
    demonstration,
    scenario_finder,
    max_images=8,
    map_radius=80.0,  # meters
)
plt.show()
```

#### `create_side_by_side_visualization()`
Camera image and map view side-by-side.

```python
fig = create_side_by_side_visualization(
    demonstration,
    scenario_finder,
    frame_index=0
)
```

#### `visualize_demonstration_file_with_maps()`
Visualize all demonstrations with maps.

```python
figures = visualize_demonstration_file_with_maps(
    demo_file,
    scenario_finder,
    max_demonstrations=10,
    output_pdf="report_with_maps.pdf"
)
```

### 3. Export Functions

#### `export_demonstration_images()`
Export images as individual files.

```python
from nuplan.planning.simulation.visualization.demonstration_visualization import export_demonstration_images

saved_paths = export_demonstration_images(
    demonstration,
    output_dir=Path("output/images"),
    image_format='png'
)
```

#### `create_demonstration_video()`
Create a video from the image sequence.

```python
from nuplan.planning.simulation.visualization.demonstration_visualization import create_demonstration_video

video_path = create_demonstration_video(
    demonstration,
    output_path=Path("demo.mp4"),
    fps=10,
    codec='mp4v'
)
```

**Note:** Requires `opencv-python` to be installed.

### 4. Utility Functions

#### `decode_base64_image()`
Decode a base64-encoded image string.

```python
from nuplan.planning.simulation.visualization.demonstration_visualization import decode_base64_image

image = decode_base64_image(base64_string)  # Returns PIL.Image
```

## Usage Examples

### Python API - Basic Visualization

```python
from pathlib import Path
from nuplan.planning.simulation.reasoning_demonstration import DemonstrationFile
from nuplan.planning.simulation.visualization.demonstration_visualization import (
    visualize_demonstration_file,
    create_demonstration_summary,
)

# Load demonstration file
demo_file = DemonstrationFile.load_data(Path("demo.json"))

# Create summary
summary_fig = create_demonstration_summary(demo_file)

# Visualize demonstrations and save to PDF
figures = visualize_demonstration_file(
    demo_file,
    max_demonstrations=5,
    images_per_demo=8,
    output_pdf=Path("report.pdf")
)
```

### Python API - With Map Visualization

```python
from pathlib import Path
from nuplan.planning.simulation.reasoning_demonstration import DemonstrationFile
from nuplan.planning.simulation.visualization.demonstration_map_visualization import (
    ScenarioFinder,
    visualize_demonstration_with_map,
    visualize_demonstration_file_with_maps,
)

# Load demonstration file
demo_file = DemonstrationFile.load_data(Path("demo.json"))

# Initialize scenario finder
scenario_finder = ScenarioFinder(
    data_root="dataset/nuplan-v1.1",
    map_root="dataset/maps",
    map_version="nuplan-maps-v1.0"
)

# Visualize with map
fig = visualize_demonstration_with_map(
    demo_file.demonstrations[0],
    scenario_finder,
    max_images=8,
    map_radius=80.0
)

# Batch visualize with maps and save to PDF
figures = visualize_demonstration_file_with_maps(
    demo_file,
    scenario_finder,
    max_demonstrations=5,
    output_pdf=Path("report_with_maps.pdf")
)
```

### Command-Line Interface

The `visualize_demonstrations.py` script provides quick command-line access:

#### Basic Visualization

```bash
# Create a summary
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json --summary

# Visualize specific demonstrations
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json --demo-indices 0 1 2

# Export to PDF
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json --output report.pdf --max-demos 10

# Export images
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json --demo-index 0 --export-images output_dir/

# Create video
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json --demo-index 0 --video demo.mp4 --fps 10
```

#### With Map Visualization (NEW)

```bash
# Visualize with map overlay
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json \
    --demo-index 0 \
    --with-map \
    --data-root dataset/nuplan-v1.1 \
    --map-root dataset/maps

# Batch visualize with maps and export to PDF
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json \
    --with-map \
    --data-root dataset/nuplan-v1.1 \
    --map-root dataset/maps \
    --max-demos 5 \
    --output report_with_maps.pdf

# Adjust map visualization radius
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json \
    --demo-index 0 \
    --with-map \
    --data-root dataset/nuplan-v1.1 \
    --map-root dataset/maps \
    --map-radius 100.0
```

### Jupyter Notebook

See the comprehensive tutorial:
- `tutorials/demonstration_visualization_tutorial.ipynb`

## Integration with Existing Visualization

This module follows the visualization patterns established in nuPlan:

### Similar to:
- **NuBoard** (`nuplan.planning.nuboard`) - Interactive Bokeh visualizations
- **Training Callbacks** (`nuplan.planning.training.callbacks.visualization_callback`) - Raster visualizations
- **Database Visualization** (`nuplan.database.utils.plot`) - Image and mask utilities

### Design Patterns Used:
1. **Matplotlib** for static plots (consistent with metric visualizations)
2. **PIL** for image manipulation (consistent with database utilities)
3. **PDF export** using `PdfPages` (consistent with metric reports)
4. **Grid layouts** using `GridSpec` (consistent with scenario visualizations)

## File Format Support

Both compressed and uncompressed formats are supported:

```python
# JSON format (uncompressed, human-readable)
demo_file = DemonstrationFile.load_data("demo.json")

# Compressed format (LZMA/XZ compression)
demo_file = DemonstrationFile.load_data("demo.json.xz")
```

The loader automatically detects the format based on file extension.

## Dependencies

### Required:
- `matplotlib` - Plotting and visualization
- `numpy` - Array operations
- `Pillow (PIL)` - Image decoding and manipulation

### Optional:
- `opencv-python` - Video creation (`create_demonstration_video`)
- `pandas` - Statistics and analysis (tutorial examples)

## Performance Considerations

### Large Files:
- Use `max_demonstrations` parameter to limit visualizations
- Use `images_per_demo` to limit images per demonstration
- Consider exporting to PDF for batch processing

### Memory:
- Base64-decoded images can consume significant memory
- Process demonstrations in batches for large files
- Use the command-line script with `--no-display` for headless processing

### Example:
```python
# Process large file in batches
demo_file = DemonstrationFile.load_data("large_file.json")
batch_size = 10

for i in range(0, len(demo_file.demonstrations), batch_size):
    batch_demos = demo_file.demonstrations[i:i+batch_size]
    # Process batch...
```

## Related Modules

- `nuplan.planning.simulation.reasoning_demonstration` - Data structures
- `nuplan.planning.simulation.callback.reasoning_demonstration_callback` - Generation callback
- `nuplan.planning.nuboard` - Interactive web visualization
- `nuplan.database.utils.plot` - General plotting utilities

## Future Enhancements

Potential additions:
- **Interactive Bokeh visualizations** (similar to NuBoard)
- **Side-by-side comparisons** of multiple demonstrations
- **Message highlighting** based on content analysis
- **Video export with message overlays**
- **Batch processing utilities** for large datasets
- **HTML report generation** with embedded images

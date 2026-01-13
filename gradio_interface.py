import os
import sys
import gc
import torch
import numpy as np
import gradio as gr
from PIL import Image
from ultralytics import SAM

# --- Setup Paths & Imports ---
sys.path.append("notebook")
from inference import Inference, make_scene

# --- Global Configuration ---
CHECKPOINT_PATH = "checkpoints/hf/pipeline.yaml"
SAM_CHECKPOINT = "sam2.1_l.pt"
TEMP_DIR = "gradio_temp"
os.makedirs(TEMP_DIR, exist_ok=True)

# --- Load Models Once (Global State) ---
print(" Loading SAM 3D Pipeline...")
# Initialize inference pipeline
inference_pipeline = Inference(CHECKPOINT_PATH, compile=False)

print(" Loading SAM 2.1 Model...")
# Initialize SAM model for mask segmentation
sam_model = SAM(SAM_CHECKPOINT)

# --- Helper Functions ---

def cleanup_gpu():
    """Aggressive memory cleanup to prevent OOM during interactive sessions."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

def recursive_to_cpu(data):
    """Moves output data to CPU to avoid pickling issues and save VRAM."""
    if isinstance(data, torch.Tensor):
        return data.detach().cpu()
    elif isinstance(data, dict):
        return {k: recursive_to_cpu(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [recursive_to_cpu(v) for v in data]
    elif hasattr(data, '__dict__'):
        for key, value in data.__dict__.items():
            if isinstance(value, torch.Tensor):
                setattr(data, key, value.detach().cpu())
        return data
    return data

def save_ply_to_temp(splat_data, filename):
    """Saves the Gaussian Splat to a PLY file."""
    path = os.path.join(TEMP_DIR, filename)
    # The 'gaussian' key usually contains a list of splats, we take the first one
    splat_data.save_ply(path)
    return path

def save_cutout_to_temp(image_np, mask, filename):
    """
    Saves the object as an RGBA PNG (transparent background).
    image_np: (H, W, 3) RGB numpy array
    mask: (H, W) binary numpy array (0 or 1)
    """
    # Create an Alpha channel based on the mask (0=transparent, 255=opaque)
    alpha = (mask * 255).astype(np.uint8)
    
    # Stack RGB and Alpha to get RGBA
    rgba = np.dstack((image_np, alpha))
    
    # Save
    path = os.path.join(TEMP_DIR, filename)
    Image.fromarray(rgba).save(path)
    return path

# --- Core Logic Functions ---

def generate_3d_from_point(image_pil, evt: gr.SelectData):
    """
    Triggered when the user CLICKS on the image.
    1. Gets click coordinates.
    2. Runs SAM to get the mask at that point.
    3. Runs SAM 3D inference.
    """
    if image_pil is None:
        return None, None
    image_np = np.array(image_pil)
    cleanup_gpu()
    
    # 1. Get Coordinates from Gradio Event
    x, y = evt.index
    print(f"📍 User clicked at: {x}, {y}")

    # 2. Run SAM (Point Prompt)
    # Ultralytics SAM expects points as [[x, y]]
    results = sam_model(image_pil, points=[[x, y]], labels=[1], verbose=False)
    
    if not results or not results[0].masks:
        print(" No mask found at this location.")
        return None, None

    # Get the best mask (first one) and convert to numpy uint8
    mask = results[0].masks.data[0].cpu().numpy().astype(np.uint8) 
    cutout_path = save_cutout_to_temp(image_np, mask, "latest_cutout.png")

    try:
        print(f" Running 3D Inference...")
        output = inference_pipeline(image_np, mask, seed=42)
        single_splat = output["gaussian"][0]
        ply_path = save_ply_to_temp(single_splat, "latest_click.ply")
        
        cleanup_gpu()
        # Return: 3D view path, PLY download path, IMAGE download path
        return ply_path, ply_path, cutout_path 
        
    except Exception as e:
        print(f" Error: {e}")
        cleanup_gpu()
        return None, None, None
    
    

def generate_full_scene(image_pil):
    """
    Triggered when clicking 'Generate All'.
    1. Segment Everything.
    2. Loop through masks -> 3D Inference.
    3. Merge Scene.
    """
    if image_pil is None:
        return None, None
    
    image_np = np.array(image_pil)
    
    cleanup_gpu()
    print(" Starting Full Scene Reconstruction...")
    
    # 1. Segment Everything
    results = sam_model(image_pil, verbose=False)
    
    scene_objects = []
    
    # 2. Iterate and Reconstruct
    if results[0].masks is None:
        return None, None

    masks_data = results[0].masks.data
    total = len(masks_data)
    
    print(f"found {total} masks")

    # Limit to top 10 largest objects to prevent browser crash/long waits in demo
    # You can remove this limit if you have powerful hardware
    for i, mask_tensor in enumerate(masks_data):
        mask = (mask_tensor > 0).cpu().numpy().astype(np.uint8)
        
        # Simple noise filter
        if mask.sum() < 500: 
            continue
            
        try:
            output = inference_pipeline(image_np, mask, seed=42)
            
            # Move to CPU immediately to save VRAM for next iteration
            output_cpu = recursive_to_cpu(output)
            scene_objects.append(output_cpu)
            
            # Clean VRAM
            del output
            cleanup_gpu()
            
        except Exception as e:
            print(f"Skipping object {i}: {e}")
            
    if not scene_objects:
        return None, None

    # 3. Merge Scene
    print(" Merging objects...")
    try:
        full_scene = make_scene(*scene_objects)
        ply_path = save_ply_to_temp(full_scene, "full_scene.ply")
        return ply_path, ply_path
    except Exception as e:
        print(f"Error merging scene: {e}")
        return None, None

def reset_view():
    """Resets the outputs."""
    return None, None

# --- UI Construction ---

with gr.Blocks(title="SAM 3D Object Editor", theme=gr.themes.Soft()) as app:
    
    gr.Markdown(
        """
        #  SAM 3D Objects
        **Click on an object** in the image to reconstruct it in 3D, or generate the whole scene.\n
        **Warning:** Full scene generation may take a while and can be resource-intensive. Wait between 3 to 10 minutes.
        """
    )
    
    with gr.Row():
        # Left Column: Input
        with gr.Column(scale=1):
            input_image = gr.Image(
                label="Input Image", 
                type="pil", 
                sources=["upload", "clipboard"],
                interactive=True
            )
            
            with gr.Row():
                btn_gen_all = gr.Button(" Generate Full Scene", variant="primary")
                btn_reset = gr.Button("Start Over", variant="secondary")

            gr.Markdown("Tip: Single-click extraction is faster than full scene generation.")

        # Right Column: Output
        with gr.Column(scale=2):
            # Model3D displays the PLY pointcloud
            output_3d = gr.Model3D(
                label="3D Gaussian Splat", 
                clear_color=[0.0, 0.0, 0.0, 0.0], # Transparent bg
                camera_position=[0, 0, 3]
            )
            # File component allows downloading the .ply
            download_file = gr.File(label="Download .ply")
        
        # Bottom Row: 2D Cutout
        with gr.Column(scale=1):
            output_cutout = gr.Image(label="2D Cutout", type="filepath")
    # --- Event Wiring ---
    
    # 1. Single Object Click Event
    # The .select() method captures the click coordinates
    input_image.select(
        fn=generate_3d_from_point,
        inputs=[input_image],
        outputs=[output_3d, download_file, output_cutout]
    )
    
    # 2. Generate All Event
    btn_gen_all.click(
        fn=generate_full_scene,
        inputs=[input_image],
        outputs=[output_3d, download_file]
    )
    
    # 3. Reset Event
    btn_reset.click(
        fn=reset_view,
        inputs=None,
        outputs=[output_3d, download_file, output_cutout]
    )

# --- Launch ---
if __name__ == "__main__":
    # Allowed paths helps Gradio serve the temp PLY files.
    # Force Gradio to bind to all interfaces (0.0.0.0) and use port 7860 by default.
    # This makes the server accessible from outside containers when using docker run -p.
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", 7862))
    app.queue().launch(
        share=False,
        allowed_paths=[TEMP_DIR],
        server_name=server_name,
        server_port=server_port,
    )
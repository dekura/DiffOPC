import os
import io
import cv2
import torch
import pickle
import shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from omegaconf import OmegaConf, ListConfig


color_map = {
    "V": '#386641',  # Blue
    "H": '#386641',  # Red
    "CV": '#fb8500',  # Orange
    "CH": '#fb8500',  # Orange
}

MARKER_SIZE = 6
LINE_WIDTH = 4
PA_COLOR = '#76b900'

def get_best_epe_action(action_dir):
    # Set the path to the directory
    min_epe = float('inf')
    min_epe_file_path = ""

    # Iterate over files in the specified directory
    min_epe_file_name = ""
    for file in os.listdir(action_dir):
        if file.endswith(".pt") and file.startswith("action"):
            # Extract epe value from the filename
            epe_value = float(file.split('_epe_')[1].split('.pt')[0])
            # Check if this epe value is the smallest we've encountered
            if epe_value < min_epe:
                min_epe = epe_value
                min_epe_file_path = os.path.join(action_dir, file)
                min_epe_file_name = file
    # print(f"Best EPE file: {min_epe_file_name}")
    return min_epe_file_path, min_epe_file_name, min_epe


def get_vertices_by_action(action, action_mask, metadata):
    max_action = metadata['max_action']
    movable_indices = torch.where(~metadata['vertices_fixed_list'])[0]
    mesure_indices = torch.where(metadata['vertices_fixed_list'])[0]
    original_vertices = metadata['original_vertices'].clone()
    original_measure_points = metadata['epe_points'].clone()
    opt_measure_points = original_measure_points.clone()
    opt_vertices = original_vertices.clone()
    opt_vertices[movable_indices] = original_vertices[movable_indices] + (action[movable_indices] - max_action).unsqueeze(1) * action_mask[movable_indices]
    opt_measure_points[mesure_indices] = original_measure_points[mesure_indices] + (action[mesure_indices] - max_action).unsqueeze(1) * action_mask[mesure_indices]
    return opt_vertices, opt_measure_points

def vertices_to_edges(vertices, polygon_ids):
    edges = []
    polygon_ids = polygon_ids.clone().to(vertices.device)
    unique_ids = torch.unique(polygon_ids)
    for idx in unique_ids:
        poly_vertices = vertices[polygon_ids == idx]
        poly_vertices = torch.cat([poly_vertices, poly_vertices[0].unsqueeze(0)])
        start_vertices = poly_vertices[:-1]
        end_vertices = poly_vertices[1:]
        poly_edges = torch.stack([start_vertices, end_vertices], dim=2)
        edges.append(poly_edges)
    edges = torch.cat(edges, dim=0)
    return edges

def simplify_polygon(poly_vertices, polygon_id):
    # Check if the input is valid
    if poly_vertices.shape[0] < 3:
        return poly_vertices  # If there are less than three vertices, return the input as is

    # Initialize the list of simplified vertices with the first vertex
    simplified_vertices = [poly_vertices[0]]
    for i in range(1, poly_vertices.shape[0] - 1):
        # Get the previous, current, and next points
        prev, current, next = poly_vertices[i - 1], poly_vertices[i], poly_vertices[i + 1]

        # Compute the direction vectors for the segments
        vector1 = current - prev
        vector2 = next - current

        # Check if the vectors are not collinear (cross product not equal to zero)
        if (vector1[0] * vector2[1] - vector1[1] * vector2[0]) != 0:
            simplified_vertices.append(current)

    # Add the last vertex to the list
    # simplified_vertices.append(poly_vertices[-1])
    simplified_vertices = torch.stack(simplified_vertices, dim=0)
    polygon_ids = torch.full((len(simplified_vertices),), polygon_id, dtype=torch.int32)
    # Convert the result to a torch.tensor
    return simplified_vertices, polygon_ids


def merge_vertices(vertices, polygon_ids):
    '''
    merge the vertices of the same polygon.
    Only keep the most important vertices that can represent the polygon.
    Not the vertices that are inside one edge.
    '''
    unique_ids = torch.unique(polygon_ids)
    new_vertices = []
    new_polygon_ids = []
    for idx in unique_ids:
        poly_vertices = vertices[polygon_ids == idx]
        poly_vertices = torch.cat([poly_vertices, poly_vertices[0].unsqueeze(0)])
        simplified_vertices, simplified_polygon_ids = simplify_polygon(poly_vertices, idx)
        new_vertices.append(simplified_vertices)
        new_polygon_ids.append(simplified_polygon_ids)
    new_vertices = torch.cat(new_vertices, dim=0)
    new_polygon_ids = torch.cat(new_polygon_ids, dim=0)
    return new_vertices, new_polygon_ids

def visualize_measures_center_epe(
    edge_params,
    measure_points,
    metadata,
    seg_name=None,
    vis_vertices=False,
    vis_epe=False,
    show=False,
):
    """Visualizes segments over an image, coloring them based on their type. Vertical segments are
    blue, horizontal segments are red, and corner segments are yellow.

    Args:
        image (numpy.ndarray): The original image on which to overlay the segments.
        segments (list): A list of dictionaries, each containing a 'segment' (torch.Tensor
                        representing the segmented part of a line with integer coordinates),
                        'type' (string label of the segment type), and 'id' (unique identifier).
    """
    polygon_ids = metadata["polygon_ids"]
    unique_ids = torch.unique(polygon_ids)
    w, h = metadata["img_shape"]
    # mask = torch.zeros((height, width), dtype=torch.bool, device=device)
    seg_types = metadata["seg_types"]
    velocities = metadata["velocities"]
    # print(seg_types)

    center_epe_types = metadata["center_epe_types"]
    for mp_idx, mp in enumerate(measure_points):
        if 'C' in center_epe_types[mp_idx]:
            fig, ax = plt.subplots(figsize=(6, 6))
            for idx in unique_ids:
                # Get the edges corresponding to the current polygon ID
                polygon_edge_indices = torch.where(polygon_ids == idx)[0]
                polygon_edges = edge_params[polygon_edge_indices]
                polygon_seg_types = seg_types[polygon_edge_indices[0]: polygon_edge_indices[-1] + 1]
                polygon_vels = velocities[polygon_edge_indices]
                for eid, edge in enumerate(polygon_edges):
                    start_point = edge[:, 0].int()
                    end_point = edge[:, 1].int()
                    start_point = [start_point[0].item(), h - start_point[1].item()]
                    end_point = [end_point[0].item(), h - end_point[1].item()]
                    x = [start_point[0], end_point[0]]
                    y = [start_point[1], end_point[1]]
                    ax.plot(x, y, color=color_map[polygon_seg_types[eid]], linewidth=LINE_WIDTH)
                    if vis_vertices:
                        ax.plot(start_point[0], start_point[1], 'o', color=PA_COLOR, markersize=MARKER_SIZE)
                        ax.plot(end_point[0], end_point[1], 'o', color=PA_COLOR, markersize=MARKER_SIZE)

            ax.plot(mp[0].item(), h - mp[1].item(), 'o', color='red', markersize=MARKER_SIZE)
            ax.axis('off')
            plt.savefig(f"{seg_name.replace('.png', '_'+str(mp_idx)+'.png')}", format='png', dpi=50, bbox_inches='tight')
            plt.close(fig)
    # ax.axis('off')
    # if show:
    #     plt.show()
    # else:
    #     plt.savefig(seg_name, format='png', dpi=50, bbox_inches='tight')
    # plt.close()



def merge_images_updown(image_path1, image_path2, output_path):
    # Open the images
    img1 = Image.open(image_path1)
    img2 = Image.open(image_path2)



    # Calculate dimensions for the new image
    # Assume text height is roughly the same height as the font size
    width = max(img1.width, img2.width)
    height = (img1.height + img2.height)

    # Create a new image with a white background
    new_image = Image.new('RGB', (width, height), "white")

    # Paste the images into the new image
    new_image.paste(img1, (0, 0))
    new_image.paste(img2, (0, img1.height))

    # Save the merged image
    new_image.save(output_path, "PNG")

def merge_images_with_text(image_path1, image_path2, output_path, original_epe, action_epe):
    # Open the images
    img1 = Image.open(image_path1)
    img2 = Image.open(image_path2)

    # Load a font
    font_size = 80
    try:
        # Adjust the path to your font file and the font size as needed
        font = ImageFont.truetype("Monaco.ttf", font_size)
    except IOError:
        # If the specific font is not found, use a default font
        font = ImageFont.load_default()

    # Calculate dimensions for the new image
    # Assume text height is roughly the same height as the font size
    text_height = int(font_size * 1.5)
    width = img1.width + img2.width
    height = max(img1.height, img2.height) + text_height

    # Create a new image with a white background
    new_image = Image.new('RGB', (width, height), "white")

    # Paste the images into the new image
    new_image.paste(img1, (0, 0))
    new_image.paste(img2, (img1.width, 0))

    # Draw the text under each image
    draw = ImageDraw.Draw(new_image)
    ratio = action_epe / original_epe
    draw.text((img1.width // 4 - font_size*2, img1.height + 5), f"original epe: {original_epe}", font=font, fill="black")
    draw.text((img1.width + img2.width // 4 - font_size*3, img2.height + 5), f"optimized epe: {action_epe} ({ratio:.2f})", font=font, fill="black")

    # Save the merged image
    new_image.save(output_path, "PNG")




def raycasting(points, edge_params, polygon_ids, width, height, device=None):
    if device is None:
        device = edge_params.device

    unique_ids = torch.unique(polygon_ids)
    mask = torch.zeros((height, width), dtype=torch.bool, device=device)

    for idx in unique_ids:
        # Get the indices of edges corresponding to the current polygon ID
        polygon_edge_indices = torch.where(polygon_ids == idx)[0]
        # Get the edges corresponding to the current polygon ID
        polygon_edges = edge_params[polygon_edge_indices]

        start_points = polygon_edges[:, :, 0]
        end_points = polygon_edges[:, :, 1]
        all_points = torch.cat((start_points, end_points), dim=0)
        # print(all_points)
        x_coords = all_points[:, 0]
        y_coords = all_points[:, 1]

        min_x = torch.min(x_coords)
        min_y = torch.min(y_coords)
        max_x = torch.max(x_coords)
        max_y = torch.max(y_coords)

        x = torch.arange(min_x, max_x + 1, dtype=torch.float32, device=device)
        y = torch.arange(min_y, max_y + 1, dtype=torch.float32, device=device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        points = torch.stack([grid_x, grid_y], dim=-1)

        count = torch.zeros_like(grid_x, dtype=torch.int32)
        # Iterate over each polygon ID
        v1s = []
        v2s = []
        # Iterate over the edges and add unique vertices to the polygon vertices list
        num_edges = polygon_edges.shape[0]
        for idx, edge in enumerate(polygon_edges):
            start_point = edge[:, 0]
            end_point = edge[:, 1]

            # vertical edge
            if not torch.equal(start_point[1], end_point[1]):
                if idx == num_edges - 1:
                    # last edge, don't need to check the next edge.
                    continue
                else:
                    next_start_point = polygon_edges[idx + 1, :, 0]
                    if not torch.equal(end_point, next_start_point):
                        v1 = end_point - points
                        v1s.append(v1)
                        v2 = next_start_point - points
                        v2s.append(v2)
                    else:
                        continue
            else:
                v1 = start_point - points
                v1s.append(v1)
                v2 = end_point - points
                v2s.append(v2)

        v1 = torch.stack(v1s, dim=0)
        v2 = torch.stack(v2s, dim=0)
        cross = v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]
        inside = ((v1[..., 0] < 0) & (v2[..., 0] >= 0) & (cross < 0)) | ((v1[..., 0] >= 0) & (v2[..., 0] < 0) & (cross > 0))
        count = torch.sum(inside, dim=0)
        mask[min_y.int() : max_y.int() + 1, min_x.int() : max_x.int() + 1] |= count % 2 == 1
    return mask



def convert_to_standard_types(data):
    if isinstance(data, dict):
        return {k: convert_to_standard_types(v) for k, v in data.items()}
    elif isinstance(data, ListConfig):
        return [convert_to_standard_types(item) for item in data]
    elif isinstance(data, list):
        return [convert_to_standard_types(item) for item in data]
    else:
        return data

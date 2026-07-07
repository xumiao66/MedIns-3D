from pathlib import Path
import torch
import argparse
import os
import cv2
import numpy as np
import json
from typing import Dict, List, Optional, Tuple

from wilor.models import load_wilor
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.utils.renderer import Renderer, cam_crop_to_full
from ultralytics import YOLO 
LIGHT_PURPLE=(0.25098039,  0.274117647,  0.65882353)

import ultralytics.nn.tasks as tasks
torch.serialization.add_safe_globals([tasks.PoseModel])

def main():
    parser = argparse.ArgumentParser(description='WiLoR demo code')
    parser.add_argument('--img_folder', type=str, default='images', help='Folder with input images')
    parser.add_argument('--out_folder', type=str, default='out_demo', help='Output folder to save rendered results')
    parser.add_argument('--save_mesh', dest='save_mesh', action='store_true', default=False, help='If set, save meshes to disk also')
    parser.add_argument('--rescale_factor', type=float, default=2.0, help='Factor for padding the bbox')
    parser.add_argument('--file_type', nargs='+', default=['*.jpg', '*.png', '*.jpeg'], help='List of file extensions to consider')
    parser.add_argument('--instrument_debug', action='store_true', default=True, help='Save object mask / 6DoF / hand alignment overlays')
    parser.add_argument('--no_instrument_debug', dest='instrument_debug', action='store_false', help='Disable instrument alignment overlay output')

    args = parser.parse_args()

    model, model_cfg = load_wilor(checkpoint_path = './pretrained_models/wilor_final.ckpt' , cfg_path= './pretrained_models/model_config.yaml')
    detector = YOLO('./pretrained_models/detector.pt')
    renderer = Renderer(model_cfg, faces=model.mano.faces)
    
    device   = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model    = model.to(device)
    detector = detector.to(device)
    model.eval()

    os.makedirs(args.out_folder, exist_ok=True)

    img_paths = [img for end in args.file_type for img in Path(args.img_folder).glob(end)]
    for img_path in img_paths:
        img_cv2 = cv2.imread(str(img_path))
        if img_cv2 is None:
            print(f'[skip] failed to read {img_path}')
            continue
        img_fn, _ = os.path.splitext(os.path.basename(img_path))
        detections = detector(img_cv2, conf = 0.6, verbose=False)[0]
        bboxes    = []
        is_right  = []
        for det in detections: 
            Bbox = det.boxes.data.cpu().detach().squeeze().numpy()
            is_right.append(det.boxes.cls.cpu().detach().squeeze().item())
            bboxes.append(Bbox[:4].tolist())
        
        if len(bboxes) == 0:
            continue
        boxes = np.stack(bboxes)
        right = np.stack(is_right)
        instrument_masks = segment_instruments_near_hands(img_cv2, boxes)
        instrument_poses = [
            estimate_instrument_6dof(mask, img_cv2.shape, boxes)
            for mask in instrument_masks
        ]
        dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=args.rescale_factor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

        all_verts = []
        all_cam_t = []
        all_right = []
        all_joints= []
        all_kpts  = []
        scaled_focal_length = None
        render_res = None
        
        for batch in dataloader: 
            batch = recursive_to(batch, device)
            print(f'[hand] {img_fn}: batch={batch["img"].shape[0]} device={device}')
    
            with torch.no_grad():
                out = model(batch) 
                
            multiplier    = (2*batch['right']-1)
            pred_cam      = out['pred_cam']
            pred_cam[:,1] = multiplier*pred_cam[:,1]
            box_center    = batch["box_center"].float()
            box_size      = batch["box_size"].float()
            img_size      = batch["img_size"].float()
            scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
            pred_cam_t_full     = cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_focal_length).detach().cpu().numpy()
            render_res = img_size[0].detach().cpu().numpy()

            
            batch_size = batch['img'].shape[0]
            for n in range(batch_size):
                verts  = out['pred_vertices'][n].detach().cpu().numpy()
                joints = out['pred_keypoints_3d'][n].detach().cpu().numpy()
                
                is_right    = batch['right'][n].cpu().numpy()
                verts[:,0]  = (2*is_right-1)*verts[:,0]
                joints[:,0] = (2*is_right-1)*joints[:,0]
                cam_t = pred_cam_t_full[n]
                kpts_2d = project_full_img(verts, cam_t, scaled_focal_length, img_size[n])
                
                all_verts.append(verts)
                all_cam_t.append(cam_t)
                all_right.append(is_right)
                all_joints.append(joints)
                all_kpts.append(kpts_2d)
                
                
                if args.save_mesh:
                    camera_translation = cam_t.copy()
                    tmesh = renderer.vertices_to_trimesh(verts, camera_translation, LIGHT_PURPLE, is_right=is_right)
                    tmesh.export(os.path.join(args.out_folder, f'{img_fn}_{n}.obj'))

        hand_tracks = build_hand_tracks(all_joints, all_kpts, all_cam_t, all_right)
        alignment_results = [
            align_instrument_to_hand(pose, hand_tracks)
            for pose in instrument_poses
        ]
        write_scene_metadata(
            args.out_folder,
            img_fn,
            hand_tracks,
            instrument_poses,
            alignment_results,
        )

        if len(all_verts) > 0:
            misc_args = dict(
                mesh_base_color=LIGHT_PURPLE,
                scene_bg_color=(1, 1, 1),
                focal_length=scaled_focal_length,
            )
            cam_view = renderer.render_rgba_multiple(all_verts, cam_t=all_cam_t, render_res=render_res, is_right=all_right, **misc_args)

            
            
            print('ok')
            
            cam_view = cam_view.astype(np.float32)
            
            white_bg = np.ones_like(cam_view[:, :, :3], dtype=np.float32)        

            
            alpha = cam_view[:, :, 3:4]
            output_img = cam_view[:, :, :3] * alpha + white_bg * (1 - alpha)

            
            output_bgr = (output_img[:, :, ::-1] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(args.out_folder, f"{img_fn}.jpg"), output_bgr)
            if args.instrument_debug:
                overlay = draw_instrument_alignment_overlay(
                    img_cv2,
                    instrument_masks,
                    instrument_poses,
                    alignment_results,
                    hand_tracks,
                )
                cv2.imwrite(os.path.join(args.out_folder, f"{img_fn}_instrument_alignment.jpg"), overlay)

            
            

def segment_instruments_near_hands(img_bgr: np.ndarray, hand_boxes: np.ndarray) -> List[np.ndarray]:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    sat_mask = cv2.inRange(hsv[:, :, 1], 35, 255)
    value_mask = cv2.inRange(hsv[:, :, 2], 25, 245)
    seed_mask = cv2.bitwise_or(edges, cv2.bitwise_and(sat_mask, value_mask))
    kernel = np.ones((5, 5), np.uint8)
    seed_mask = cv2.morphologyEx(seed_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    masks = []
    h, w = img_bgr.shape[:2]
    for box in hand_boxes:
        x1, y1, x2, y2 = box.astype(int)
        bw, bh = x2 - x1, y2 - y1
        rx1 = max(0, x1 - int(0.45 * bw))
        ry1 = max(0, y1 - int(0.45 * bh))
        rx2 = min(w, x2 + int(0.70 * bw))
        ry2 = min(h, y2 + int(0.70 * bh))
        roi = np.zeros((h, w), dtype=np.uint8)
        roi[ry1:ry2, rx1:rx2] = seed_mask[ry1:ry2, rx1:rx2]
        roi[y1:y2, x1:x2] = 0
        roi = keep_largest_elongated_component(roi)
        if int(roi.sum()) > 0:
            masks.append(roi)
    return masks


def keep_largest_elongated_component(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best_label = 0
    best_score = 0.0
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < 80:
            continue
        aspect = max(w, h) / max(1, min(w, h))
        score = float(area) * min(aspect, 6.0)
        if score > best_score:
            best_label = label
            best_score = score
    if best_label == 0:
        return np.zeros_like(mask)
    out = np.where(labels == best_label, 255, 0).astype(np.uint8)
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)


def estimate_instrument_6dof(mask: np.ndarray, image_shape: Tuple[int, int, int], hand_boxes: np.ndarray) -> Dict:
    ys, xs = np.where(mask > 0)
    if len(xs) < 8:
        return {"valid": False, "reason": "empty_mask"}

    points = np.column_stack([xs, ys]).astype(np.float32)
    center = points.mean(axis=0)
    cov = np.cov((points - center).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis_2d = eigvecs[:, np.argmax(eigvals)]
    yaw = float(np.arctan2(axis_2d[1], axis_2d[0]))

    area = float(len(points))
    image_diag = float(np.hypot(image_shape[1], image_shape[0]))
    depth = max(0.18, min(2.0, image_diag / np.sqrt(area + 1e-6) / 220.0))
    nearest_box = nearest_hand_box(center, hand_boxes)
    hand_scale = float(max(nearest_box[2] - nearest_box[0], nearest_box[3] - nearest_box[1])) if nearest_box is not None else 1.0
    pitch = float(np.clip((center[1] - image_shape[0] * 0.5) / max(1.0, image_shape[0]), -0.45, 0.45))
    roll = float(np.clip((area / max(1.0, hand_scale * hand_scale)) - 0.35, -0.5, 0.5))
    R = euler_xyz_to_matrix(roll, pitch, yaw)
    t = np.array([
        (center[0] - image_shape[1] * 0.5) / max(1.0, image_shape[1]),
        (center[1] - image_shape[0] * 0.5) / max(1.0, image_shape[0]),
        depth,
    ], dtype=np.float32)
    return {
        "valid": True,
        "center_2d": center.tolist(),
        "axis_2d": axis_2d.tolist(),
        "rpy": [roll, pitch, yaw],
        "rotation": R.tolist(),
        "translation": t.tolist(),
        "area_px": area,
    }


def nearest_hand_box(center: np.ndarray, hand_boxes: np.ndarray) -> Optional[np.ndarray]:
    if len(hand_boxes) == 0:
        return None
    centers = np.column_stack([
        (hand_boxes[:, 0] + hand_boxes[:, 2]) * 0.5,
        (hand_boxes[:, 1] + hand_boxes[:, 3]) * 0.5,
    ])
    return hand_boxes[int(np.argmin(np.linalg.norm(centers - center[None, :], axis=1)))]


def euler_xyz_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return rz @ ry @ rx


def build_hand_tracks(all_joints: List[np.ndarray], all_kpts: List[np.ndarray], all_cam_t: List[np.ndarray], all_right: List[float]) -> List[Dict]:
    tracks = []
    for idx, (joints, kpts, cam_t, is_right) in enumerate(zip(all_joints, all_kpts, all_cam_t, all_right)):
        palm_3d = joints[[0, 5, 9, 13, 17]].mean(axis=0)
        palm_2d = kpts[[0, 5, 9, 13, 17]].mean(axis=0)
        tracks.append({
            "id": idx,
            "side": "right" if float(is_right) > 0.5 else "left",
            "palm_3d": palm_3d.tolist(),
            "palm_2d": palm_2d.tolist(),
            "camera_translation": cam_t.tolist(),
        })
    return tracks


def align_instrument_to_hand(instrument_pose: Dict, hand_tracks: List[Dict]) -> Dict:
    if not instrument_pose.get("valid") or len(hand_tracks) == 0:
        return {"valid": False, "reason": "missing_pose_or_hand"}
    center = np.array(instrument_pose["center_2d"], dtype=np.float32)
    palms = np.array([track["palm_2d"] for track in hand_tracks], dtype=np.float32)
    hand_id = int(np.argmin(np.linalg.norm(palms - center[None, :], axis=1)))
    palm_3d = np.array(hand_tracks[hand_id]["palm_3d"], dtype=np.float32)
    t_obj = np.array(instrument_pose["translation"], dtype=np.float32)
    aligned_t = 0.65 * t_obj + 0.35 * palm_3d
    return {
        "valid": True,
        "hand_id": hand_id,
        "hand_side": hand_tracks[hand_id]["side"],
        "aligned_translation": aligned_t.tolist(),
        "handover_offset": (aligned_t - palm_3d).tolist(),
    }


def write_scene_metadata(out_folder: str, img_fn: str, hand_tracks: List[Dict], instrument_poses: List[Dict], alignments: List[Dict]) -> None:
    metadata = {
        "image": img_fn,
        "pipeline": "hand_mesh + heuristic_instrument_segmentation + coarse_6dof + hand_alignment",
        "hands": hand_tracks,
        "instruments": instrument_poses,
        "alignments": alignments,
    }
    with open(os.path.join(out_folder, f"{img_fn}_scene.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def draw_instrument_alignment_overlay(
    img_bgr: np.ndarray,
    masks: List[np.ndarray],
    poses: List[Dict],
    alignments: List[Dict],
    hand_tracks: List[Dict],
) -> np.ndarray:
    overlay = img_bgr.copy()
    for mask, pose, alignment in zip(masks, poses, alignments):
        color_mask = np.zeros_like(overlay)
        color_mask[:, :] = (35, 190, 105)
        overlay = np.where(mask[:, :, None] > 0, (0.6 * overlay + 0.4 * color_mask).astype(np.uint8), overlay)
        if not pose.get("valid"):
            continue
        center = tuple(np.round(pose["center_2d"]).astype(int))
        axis = np.array(pose["axis_2d"], dtype=np.float32)
        end = tuple(np.round(np.array(center) + axis * 70).astype(int))
        cv2.circle(overlay, center, 5, (20, 220, 120), -1)
        cv2.arrowedLine(overlay, center, end, (20, 220, 120), 3, tipLength=0.2)
        cv2.putText(overlay, "6DoF tool", (center[0] + 8, center[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 220, 120), 2)
        if alignment.get("valid"):
            hand = hand_tracks[alignment["hand_id"]]
            palm = tuple(np.round(hand["palm_2d"]).astype(int))
            cv2.circle(overlay, palm, 5, (245, 105, 35), -1)
            cv2.line(overlay, center, palm, (245, 105, 35), 2)
            cv2.putText(overlay, f'aligned->{hand["side"]}', (palm[0] + 8, palm[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 105, 35), 2)
    return overlay


def project_full_img(points, cam_trans, focal_length, img_res): 
    img_res = np.asarray(img_res.detach().cpu().numpy() if torch.is_tensor(img_res) else img_res, dtype=np.float32)
    focal_length = float(focal_length.detach().cpu().numpy() if torch.is_tensor(focal_length) else focal_length)
    camera_center = [img_res[0] / 2., img_res[1] / 2.]
    K = np.eye(3, dtype=np.float32)
    K[0,0] = focal_length
    K[1,1] = focal_length
    K[0,2] = camera_center[0]
    K[1,2] = camera_center[1]
    points = points + cam_trans
    points = points / points[..., -1:] 
    
    V_2d = (K @ points.T).T 
    return V_2d[..., :-1]

if __name__ == '__main__':
    main()

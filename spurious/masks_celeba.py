import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.vision import face_landmarker
import torch 
import torch
import cv2

def tensor_to_cv2(img_tensor: torch.Tensor):
    """
    Converts a torch.Tensor image to NumPy array for OpenCV.
    
    Args:
        img_tensor: [C,H,W] or [H,W,C], range [0,1] or [0,255], torch.Tensor
    
    Returns:
        np.uint8 array in H,W,C (RGB) for OpenCV
    """
    
    if img_tensor.ndim == 3:
        if img_tensor.shape[0] == 3:
            # [C,H,W] -> [H,W,C]
            img_np = img_tensor.permute(1,2,0).detach().cpu().numpy()
        else:
            # Already [H,W,C]
            img_np = img_tensor.detach().cpu().numpy()
    else:
        raise ValueError(f"Unsupported tensor shape: {img_tensor.shape}")
    # If in 0-1 range, convert to 0-255
    if img_np.max() <= 1.0:
        img_np = (img_np * 255).astype('uint8')
    else:
        img_np = img_np.astype('uint8')

    return img_np

class FaceRegionExtractor:

    def __init__(self, model_path="face_landmarker.task", visualize=False):
        self.visualize = visualize

        base = mp.tasks.BaseOptions(model_asset_path=model_path)
        opts = face_landmarker.FaceLandmarkerOptions(
            base_options=base,
            num_faces=1
        )
        self.detector = face_landmarker.FaceLandmarker.create_from_options(opts)

        # LEFT EYE (full contour: upper + lower)
        self.LEFT_EYE = [
            33, 7, 163, 144, 145, 153, 154, 155,   # lower
            133, 173, 157, 158, 159, 160, 161, 246  # upper
        ]

        # RIGHT EYE (mirror of left, completed)
        self.RIGHT_EYE = [
            362, 382, 381, 380, 374, 373, 390, 249,  # lower
            263, 466, 388, 387, 386, 385, 384, 398   # upper
        ]

        # NOSE (bridge + tip + sides)
        self.NOSE = [
            1, 2, 98, 327,        # mid + sides
            168,                  # bridge
            197, 195,             # mid-lower
            5, 4,                 # tip
            129, 358              # side wings (important!)
        ]

        # MOUTH (outer contour, symmetric)
        self.MOUTH = [
            61, 146, 91, 181, 84, 17,   # left to center
            314, 405, 321, 375, 291     # center to right
        ]

        # FOREHEAD (expanded — your version was too sparse)
        self.FOREHEAD = [
            10, 338, 297, 332, 284, 251,
            389, 356, 454, 323          # extend upward arc
        ]
    # --------------------------------------------------

    def get_landmarks(self, img):
        if isinstance(img, torch.Tensor):
            if img.ndim == 3 and img.shape[0] == 3:  # CHW
                H, W = img.shape[1], img.shape[2]
            else:  # HWC
                H, W = img.shape[0], img.shape[1]
        else:
            H, W = img.shape[:2]
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(tensor_to_cv2(img), cv2.COLOR_BGR2RGB)
        )
        res = self.detector.detect(mp_img)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        return np.array([[p.x * W, p.y * H] for p in lm])

    # --------------------------------------------------

    def extract_regions(self, img, lm):
        H, W = img.shape[1:]
        masks = {}

        # === FACE HULL ===
        face = self._convex_mask(lm, H, W)
        y_min, y_max = lm[:, 1].min(), lm[:, 1].max()
        face_h = y_max - y_min

        # === MOUTH ===
        mouth = self._convex_mask(lm[self.MOUTH], H, W, dilate=3)
        masks["mouth"] = mouth
        masks['nose'] = self._convex_mask(lm[self.NOSE], H, W, dilate=3)

        # === JAWLINE (LOWER 35% - MOUTH REMOVED) ===
        jaw_band = np.zeros((H, W), np.uint8)
        jaw_start = int(y_max - 0.35 * face_h)
        jaw_band[jaw_start:int(y_max), :] = 1

        jawline = jaw_band & face & (~mouth)
        jawline = self._expand(jawline, 3)
        masks["jawline"] = jawline

        # === MOUSTACHE (ABOVE MOUTH) ===
        m_pts = lm[self.MOUTH]
        m_top = int(m_pts[:, 1].min())
        m_left, m_right = int(m_pts[:, 0].min()), int(m_pts[:, 0].max())

        moustache = np.zeros((H, W), np.uint8)
        moustache[
            int(m_top - 0.12 * face_h):m_top,
            m_left:m_right
        ] = 1
        moustache = moustache & face
        moustache = self._expand(moustache, 2)

        # === BEARD ===
        beard = jawline | moustache
        masks["beard"] = beard

        # === MASK (MOUTH + BEARD) ===
        masks["cloth_mask"] = mouth | beard

        # === EYES ===
        masks["left_eye"] = self._eye_ellipse(lm[self.LEFT_EYE], H, W)
        masks["right_eye"] = self._eye_ellipse(lm[self.RIGHT_EYE], H, W)
        masks["glasses"] = self._expand(
            masks["left_eye"] | masks["right_eye"], 6
        )

        # === HAIR / HAT (STRICTLY OUTSIDE FACE) ===
        forehead_y = lm[self.FOREHEAD][:, 1].min()
        hair = np.zeros((H, W), np.uint8)

        hair[
            max(int(forehead_y - 0.50 * face_h), 0):
            int(forehead_y - 5),
            :
        ] = 1

        hair = hair & (~face)
        hair = self._expand(hair, 3)
        masks["hair"] = hair

        # === FACE ===
        masks["face"] = face

        if self.visualize:
            self._show_each(img, masks)

        for m,v in masks.items():
            if isinstance(v, (np.ndarray, int, float)):
                masks[m] = torch.tensor(v, dtype=torch.float32)

        return masks

    # --------------------------------------------------

    def _convex_mask(self, pts, H, W, dilate=0):
        mask = np.zeros((H, W), np.uint8)
        hull = cv2.convexHull(pts.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
        return self._expand(mask, dilate) if dilate else mask

    def _eye_ellipse(self, pts, H, W):
        center = pts.mean(axis=0)
        width = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
        rx, ry = int(1.4 * width), int(0.8 * width)

        mask = np.zeros((H, W), np.uint8)
        cv2.ellipse(
            mask,
            (int(center[0]), int(center[1])),
            (rx, ry),
            0, 0, 360, 1, -1
        )
        return mask

    def _expand(self, mask, k):
        return cv2.dilate(mask, np.ones((k, k), np.uint8), 1)

    def _show_each(self, img, masks):
        for k, m in masks.items():
            vis = img.clone()
            # tensor (C,H,W) → numpy (H,W,C)
            vis = vis.detach().cpu().permute(1, 2, 0).numpy()

            vis[m == 1] = (0.5 * vis[m == 1] + np.array([0, 255, 0])).astype(np.uint8)
            cv2.imshow(k, vis)
            cv2.waitKey(0)
            cv2.destroyWindow(k)
    
    def _show_keypoints(self, img, lm):
        # --- convert image to numpy HWC uint8 ---
        if isinstance(img, torch.Tensor):
            vis = img.detach().cpu()
            if vis.shape[0] == 3:
                vis = vis.permute(1, 2, 0)
            vis = vis.numpy()

            if vis.max() <= 1.0:
                vis = (vis * 255).clip(0, 255)

            vis = vis.astype(np.uint8)
        else:
            vis = img.copy()

        vis = vis.copy()

        # --- draw ALL landmarks (small white dots) ---
        for (x, y) in lm.astype(int):
            cv2.circle(vis, (x, y), 1, (255, 255, 255), -1)

        # --- helper to draw region ---
        def draw_region(indices, color, name):
            pts = lm[indices].astype(int)

            # draw points
            for (x, y) in pts:
                cv2.circle(vis, (x, y), 3, color, -1)

            # draw polygon
            cv2.polylines(
                vis,
                [pts.reshape(-1, 1, 2)],
                isClosed=True,
                color=color,
                thickness=2
            )

            # label
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(vis, name, (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # --- draw your regions ---
        draw_region(self.LEFT_EYE, (0,255,0), "L_EYE")
        draw_region(self.RIGHT_EYE, (255,0,0), "R_EYE")
        draw_region(self.NOSE, (0,0,255), "NOSE")
        draw_region(self.MOUTH, (255,255,0), "MOUTH")
        draw_region(self.FOREHEAD, (255,0,255), "FOREHEAD")

        # --- show ---
        cv2.imshow("landmarks_debug", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

'''img = cv2.imread("/home/mehak/Pictures/Screenshots/face2.png")
extractor = FaceRegionExtractor(model_path='face_landmarker.task', visualize=True)

landmarks = extractor.get_landmarks(img)
if landmarks is None:
    raise ValueError("No face detected")

masks = extractor.extract_regions(img, landmarks)'''

# masks now contains:
# 'eyes', 'nose', 'mouth', 'face', 'glasses', 'mask', 'hair_hat', 'beard_moustache'
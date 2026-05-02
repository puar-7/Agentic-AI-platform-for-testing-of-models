# models/multi_face_embeddings.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from transformers import AutoImageProcessor, AutoModel
import torchvision.transforms as transforms
import timm
from insightface.app import FaceAnalysis
class MultiFaceEmbedding(nn.Module):
    """
    Unified wrapper for multiple face embedding models:
    - FaceNet
    - ArcFace (ResNet-based)
    - VGGFace
    """

    def __init__(self, device=None, target_models=None):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.target_models = target_models or ["arcface", "facenet", "vggface"]
        self.models = {}
        self._load_models()

    def _load_models(self):
        """
        Load all models here.
        Replace dummy models with pretrained checkpoints.
        """
        # -------- FaceNet --------
        self.models["facenet"] = self._load_facenet()

        # -------- ArcFace (ResNet) --------
        self.models["arcface"] = self._load_arcface()
        # -------- ViTFace--------
        #self.models["vitface"] = self._load_vitface()#self._load_arcface(name="antelopev2")
        
        # -------- AdaFace (ResNet) --------
        #self.models["adaface"] = self._load_arcface(name='adaface_ir50')

        # -------- VGGFace --------
        self.models["vggface"] = self._load_vggface()

        for m in self.models.values():
            if hasattr(m, "eval"):
                m.eval().to(self.device)

    # --------------------------------------------------
    # Model loaders (replace with real pretrained code)
    # --------------------------------------------------

    def _load_vitface(self):
        processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
        vit_model = AutoModel.from_pretrained("google/vit-base-patch16-224")
        return processor, vit_model

    def _load_facenet(self):
        from facenet_pytorch import InceptionResnetV1
        return InceptionResnetV1(pretrained="vggface2")

    def _load_arcface(self,name="buffalo_l"):
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name='buffalo_l')  # strong ArcFace model
        app.prepare(ctx_id=0)
        return app
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(
        name=name,       # standard ArcFace model
        providers=["CPUExecutionProvider"], #["CUDAExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"],
        allowed_modules=["detection","recognition"]
        )
        app.prepare(ctx_id=-1,det_size=(1024, 1024))#=0 if self.device == "cuda" else -1)
        return app

    def _load_vggface(self):
        from torchvision.models import vgg16
        model = vgg16(pretrained=True)
        model.classifier = model.classifier[:-1]  # remove classification
        return model

    # --------------------------------------------------
    # Unified API
    # --------------------------------------------------
    @torch.no_grad()
    def embed(self, img, model_name, grad=False):
        """
        img: Tensor [3,H,W] or numpy [H,W,3]
        model_name: facenet | arcface_resnet | vitface | vggface
        """
        model = self.models[model_name]

        # Convert numpy to tensor if needed
        if not torch.is_tensor(img):
            img = torch.from_numpy(img).float()  # [H,W,3]

        # Move to correct device
        img = img.to(self.device)

        if model_name == "vitface":
            inputs = model[0](images=img, return_tensors="pt")
            # Ensure inputs are on the correct device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = model[1](**inputs)
            emb = outputs.last_hidden_state.mean(dim=1)

        elif model_name in ["arcface", "adaface"]:
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            faces = model.get(img_np)
            if len(faces) == 0:
                # Instead of crashing, we can pass or return zeros
                emb = torch.zeros(1, 512, device=self.device)
            else:
                emb = torch.from_numpy(faces[0].embedding).float().to(self.device)
                emb = emb.unsqueeze(0)  # [1,512]

        else:  # facenet, vggface
            emb = model(img.unsqueeze(0))

        return F.normalize(emb, dim=1)

    def similarity(self, img1, img2, model_name, grad = False):
        e1 = self.embed(img1, model_name)
        e2 = self.embed(img2, model_name)
        if grad:
            return F.cosine_similarity(e1, e2)
        return F.cosine_similarity(e1, e2).item()

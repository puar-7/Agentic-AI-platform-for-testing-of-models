# explainers/similarity_wrapper.py
import torch
class SimilarityWrapper:
    """
    Fixes image2 + model_name so RISE can perturb image1 only.
    """

    def __init__(self, embedder, img2, model_name):
        self.embedder = embedder
        self.img2 = img2
        self.model_name = model_name

    def __call__(self, img1, grad=False):
        #print("Wrapper called! img1 shape:", img1.shape, self.model_name,self.embedder,self.img2.shape)
        # If batch: img1 shape = (N, C, H, W)
        if isinstance(img1, torch.Tensor) and len(img1.shape) == 4:
            # batch of images
            scores = []
            for i in range(img1.shape[0]):
                score = self.embedder.similarity(img1[i], self.img2, self.model_name, grad)
                scores.append(score)
            return torch.tensor(scores)
        else:
            # single image
            return self.embedder.similarity(img1, self.img2, self.model_name, grad)

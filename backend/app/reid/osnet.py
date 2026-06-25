"""
OSNet-based Re-Identification Embedder.

Loads the OSNet x1.0 model pre-trained on Market-1501 (751 identities) from
backend/models/osnet_x1_0_market1501.pt.  Falls back to ResNet18 if the
weights are unavailable so the system always starts.
"""

import os
import numpy as np
from backend.config.config import settings, logger

# Resolved path to the pre-trained OSNet weights (mounted via docker volume)
_WEIGHTS_FILE = os.path.join(
    os.path.dirname(__file__),          # backend/app/reid/
    "..", "..", "..",                   # → project root
    "backend", "models",
    "osnet_x1_0_market1501.pt"
)
_WEIGHTS_PATH = os.path.normpath(_WEIGHTS_FILE)


class ReIDEmbedder:
    """
    Extracts 512-d L2-normalised appearance embeddings from person crops.

    Uses OSNet x1.0 pre-trained on Market-1501 when the weights file is
    available, otherwise falls back to a ResNet18 identity-projection head.
    """

    def __init__(self):
        self.mock_mode = settings.MOCK_INFERENCE
        self.device = None
        self.model = None
        self.transform = None
        self.model_name = "mock"

        if not self.mock_mode:
            try:
                import torch
                import torch.nn.functional as F
                import torchvision.transforms as T

                self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )

                if os.path.exists(_WEIGHTS_PATH):
                    self._load_osnet()
                else:
                    logger.warning(
                        f"OSNet weights not found at {_WEIGHTS_PATH}. "
                        "Falling back to ResNet18 feature extractor."
                    )
                    self._load_resnet_embedder()

            except Exception as e:
                logger.error(
                    f"Failed to initialise ReID embedder: {e}. "
                    "Switching to mock mode."
                )
                self.mock_mode = True

    # ------------------------------------------------------------------
    #  Model loading helpers
    # ------------------------------------------------------------------

    def _load_osnet(self):
        """Load OSNet x1.0 pretrained on Market-1501 (751 classes)."""
        import torch
        import torchvision.transforms as T
        from backend.app.reid.osnet_model import OSNet, OSBlock

        logger.info(f"Loading OSNet x1.0 weights from {_WEIGHTS_PATH} …")

        # Build OSNet x1.0 architecture (same hyper-params as the checkpoint)
        model = OSNet(
            num_classes=751,
            blocks=[OSBlock, OSBlock, OSBlock],
            layers=[2, 2, 2],
            channels=[64, 256, 384, 512],
            feature_dim=512,
            loss="softmax",
        )

        state_dict = torch.load(_WEIGHTS_PATH, map_location=self.device)

        # Handle state-dict vs full-model checkpoints
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        # Strip "module." prefix from DataParallel-saved checkpoints
        from collections import OrderedDict
        cleaned = OrderedDict()
        for k, v in state_dict.items():
            cleaned[k[7:] if k.startswith("module.") else k] = v

        model.load_state_dict(cleaned)
        model.eval()
        model.to(self.device)

        # Input transform matching OSNet training pipeline
        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        self.model = model
        self.model_name = "OSNet-x1.0-Market1501"
        logger.info("OSNet x1.0 (Market-1501) Re-ID embedder ready.")

    def _load_resnet_embedder(self):
        """Fallback: ResNet18 with identity-projection head."""
        import torch
        import torch.nn as nn
        import torchvision.models as models
        import torchvision.transforms as T

        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 512)
        nn.init.eye_(model.fc.weight)
        nn.init.constant_(model.fc.bias, 0.0)
        model.to(self.device)
        model.eval()

        self.model = model
        self.model_name = "ResNet18-fallback"
        logger.info("ResNet18 fallback Re-ID embedder initialised.")

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def extract_features(self, crop: np.ndarray) -> list:
        """
        Extracts a 512-dimensional L2-normalised embedding from a BGR crop.

        Parameters
        ----------
        crop : np.ndarray
            BGR image (H x W x 3).

        Returns
        -------
        list[float]  — 512-d unit-norm embedding vector.
        """
        if self.mock_mode or crop is None or crop.size == 0:
            return self._mock_embedding(crop)

        try:
            from PIL import Image
            import torch
            import torch.nn.functional as F

            # BGR → RGB → PIL
            crop_rgb = crop[:, :, ::-1]
            pil_img = Image.fromarray(crop_rgb.astype("uint8"))
            tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                features = self.model(tensor)
                # OSNet returns raw features in eval mode; ResNet18 also returns tensor
                if isinstance(features, (list, tuple)):
                    features = features[0]
                features = F.normalize(features, p=2, dim=1)
                embedding = features.squeeze(0).cpu().numpy()

            return embedding.tolist()

        except Exception as e:
            logger.error(f"ReID feature extraction error: {e}")
            return self._mock_embedding(crop)

    # ------------------------------------------------------------------
    #  Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _mock_embedding(crop: np.ndarray) -> list:
        """Deterministic mock embedding based on image mean (for testing)."""
        seed = int(crop.mean()) if (crop is not None and crop.size > 0) else 42
        rng = np.random.RandomState(seed)
        emb = rng.randn(512).astype("float32")
        emb /= np.linalg.norm(emb) + 1e-8
        return emb.tolist()

    @staticmethod
    def cosine_similarity(emb1: list, emb2: list) -> float:
        """Cosine similarity between two 512-d embeddings."""
        v1 = np.array(emb1, dtype="float32")
        v2 = np.array(emb2, dtype="float32")
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (n1 * n2))

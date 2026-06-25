import numpy as np
from backend.app.reid.osnet import ReIDEmbedder

def test_reid_embedder_mock():
    embedder = ReIDEmbedder()
    # Force mock mode
    embedder.mock_mode = True
    
    crop = np.zeros((256, 128, 3), dtype=np.uint8)
    embedding = embedder.extract_features(crop)
    
    assert len(embedding) == 512
    # Verify it is L2 normalized
    norm = np.linalg.norm(np.array(embedding))
    assert np.isclose(norm, 1.0)

def test_cosine_similarity():
    embedder = ReIDEmbedder
    emb1 = [1.0] + [0.0] * 511
    emb2 = [1.0] + [0.0] * 511
    sim = embedder.cosine_similarity(emb1, emb2)
    assert np.isclose(sim, 1.0)

    emb3 = [-1.0] + [0.0] * 511
    sim_opp = embedder.cosine_similarity(emb1, emb3)
    assert np.isclose(sim_opp, -1.0)
    
    emb4 = [0.0, 1.0] + [0.0] * 510
    sim_orth = embedder.cosine_similarity(emb1, emb4)
    assert np.isclose(sim_orth, 0.0)

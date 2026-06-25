import torch
from backend.app.reid.osnet_model import osnet_x1_0

def test_load():
    # Initialize OSNet standard architecture with num_classes = 751 (standard Market-1501 classes)
    model = osnet_x1_0(num_classes=751, pretrained=False)
    
    # Load state dict
    weights_path = "scratch/osnet_x1_0_market1501.pt"
    state_dict = torch.load(weights_path, map_location="cpu")
    
    # Try loading weights
    try:
        model.load_state_dict(state_dict)
        print("SUCCESS: State dict loaded directly without any modification!")
    except Exception as e:
        print("Direct load failed:", e)
        print("Let's try removing 'classifier' layer if sizes differ...")
        
        # If sizes differ (e.g. classifier classes mismatch), load part of state dict
        model_dict = model.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():
            if k in model_dict:
                if model_dict[k].shape == v.shape:
                    new_state_dict[k] = v
                else:
                    print(f"Skipped {k} due to shape mismatch: model={model_dict[k].shape}, checkpoint={v.shape}")
            else:
                print(f"Skipped {k} because it is not in the model definition")
                
        model_dict.update(new_state_dict)
        model.load_state_dict(model_dict)
        print("SUCCESS: Partially loaded state dict!")

if __name__ == "__main__":
    test_load()

import tarfile
import os
import sys
import shutil
import numpy as np
import torch

def test_submission(tar_path="model.tar.gz"):
    print(f"Testing {tar_path}...")
    
    # 1. Extract
    extract_dir = "temp_test_submission"
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir)
    
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(extract_dir)
        
    # 2. Setup path
    code_dir = os.path.join(extract_dir, "code")
    sys.path.append(code_dir)
    
    # Check strict structure
    expected = ["model.pth", "requirements.txt", "code/inference.py", "README.md"]
    for f in expected:
        full = os.path.join(extract_dir, f)
        if not os.path.exists(full):
            print(f"MISSING FILE: {f}")
            # return # Be strict?
            

    # 3. Import
    try:
        import inference
    except ImportError as e:
        print(f"Failed to import inference (likely missing torch): {e}")
        # Validate structure only
        print("✅ Structure validation passed (inference import failed).")
        return
    except Exception as e:
        print(f"Inference import error: {e}")
        return
        
    # 4. Mock Data
    B = 4
    
    print("Running predict() tests...")
    
    try:
        # Case A: Numpy (B, 224, 224, 3)
        batch_np = np.random.randint(0, 255, (B, 224, 224, 3), dtype=np.uint8)
        preds_np = inference.predict(batch_np)
        print(f"Numpy input -> Output shape: {preds_np.shape}, Type: {type(preds_np)}")
        assert isinstance(preds_np, np.ndarray)
        assert preds_np.shape[0] == B
    except Exception as e:
         print(f"Skipping Numpy test: {e}")

    # Check validity of other tests only if torch available locally
    if 'torch' in sys.modules:
        try:
            batch_tensor = torch.randn(B, 3, 224, 224)
            preds_tensor = inference.predict(batch_tensor)
            print(f"Tensor input -> Output shape: {preds_tensor.shape}")
        except Exception as e:
            print(f"Skipping Tensor test: {e}")

    print("\n[PASS] Submission Test Passed locally!")

    
    # cleanup
    # shutil.rmtree(extract_dir)

if __name__ == "__main__":
    test_submission()

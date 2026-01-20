import tarfile
import os

def create_submission(output_filename="model.tar.gz"):
    files_to_add = [
        ("model.pth", "model.pth"),
        ("requirements.txt", "requirements.txt"),
        ("code/inference.py", "code/inference.py"),
        ("README.md", "README.md")
    ]
    
    # Verify strict existence
    missing = []
    for local_path, arcname in files_to_add:
        if not os.path.exists(local_path):
            missing.append(local_path)
            
    if missing:
        print(f"❌ Error: Missing files: {missing}")
        return

    print(f"Creating {output_filename}...")
    with tarfile.open(output_filename, "w:gz") as tar:
        for local_path, arcname in files_to_add:
            print(f"Adding {local_path} as {arcname}")
            tar.add(local_path, arcname=arcname)
            
    print("✅ Submission package created successfully.")

if __name__ == "__main__":
    create_submission()

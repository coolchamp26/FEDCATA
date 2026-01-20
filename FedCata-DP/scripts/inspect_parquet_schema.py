import pandas as pd
import argparse
import sys
import os


def inspect(parquet_path):
    output_path = "inspection_result.txt"
    with open(output_path, "a") as f:
        f.write(f"\n--- Inspecting: {parquet_path} ---\n")
        if not os.path.exists(parquet_path):
            f.write(f"Error: File not found: {parquet_path}\n")
            return

        try:
            df = pd.read_parquet(parquet_path)
        except Exception as e:
            f.write(f"Error reading parquet: {e}\n")
            return

        f.write(f"Shape: {df.shape}\n")
        f.write("Columns & Dtypes:\n")
        f.write(str(df.dtypes) + "\n")
        
        f.write("\nFirst 3 rows:\n")
        f.write(str(df.head(3)) + "\n")

        # Check for specific expected columns
        possible_image_cols = ['image', 'img', 'bytes', 'image_bytes', 'image_b64', 'base64', 'path', 'filepath']
        possible_label_cols = ['label', 'target', 'class', 'y']
        
        found_img = [c for c in df.columns if c in possible_image_cols]
        found_lbl = [c for c in df.columns if c in possible_label_cols]
        
        f.write(f"\nDetected Potential Columns:\n")
        f.write(f"Image columns: {found_img}\n")
        f.write(f"Label columns: {found_lbl}\n")
        

        f.write(f"All Columns List: {df.columns.tolist()}\n")
        
        # Check image column content
        img_col = None
        if 'image_vector' in df.columns:
            img_col = 'image_vector'
        elif found_img:
            img_col = found_img[0]
        
        if img_col:
            first_val = df[img_col].iloc[0]
            f.write(f"\nImage Column '{img_col}' Analysis:\n")
            f.write(f"Type: {type(first_val)}\n")
            try:
                if isinstance(first_val, bytes):
                    f.write(f"First 50 bytes: {first_val[:50]}\n")
                else:
                    f.write(f"First 100 chars: {str(first_val)[:100]}\n")
            except:
                pass

        if found_lbl:
            lbl_col = found_lbl[0]
            f.write(f"\nLabel Distribution ({lbl_col}):\n")
            f.write(str(df[lbl_col].value_counts()) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True, help="Path to parquet file")
    args = parser.parse_args()
    inspect(args.file)

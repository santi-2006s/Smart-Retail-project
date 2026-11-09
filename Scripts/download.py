from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def main():
    downloaded_path = snapshot_download(
        repo_id='Dingdong-Inc/FreshRetailNet-50K',
        repo_type='dataset',
        allow_patterns='*.parquet',
        local_dir=PROJECT_ROOT / 'data' / 'raw',
    )

    print(f"Download to {downloaded_path}")

if __name__ == "__main__":
    main()
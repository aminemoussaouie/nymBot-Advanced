"""
CLIP Index Builder - NO CAPTIONS NEEDED (Images Only, No Videos)
Run: python build_drive_index_no_captions.py

This skips the 24-hour captioning process entirely!
CLIP encodes image pixels, not text captions.
"""
import os
import json
import torch
import clip
import pickle
import io
from PIL import Image
from tqdm import tqdm

# Google Drive API
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

SERVICE_ACCOUNT_FILE = 'service_account.json'
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
INPUT_JSON = 'drive_images.json'
OUTPUT_FILE = 'clip_memory_drive.pkl'

class DriveIndexBuilder:
    def __init__(self):
        """Initialize Drive API and CLIP"""
        # Drive API
        print("🔐 Initializing Google Drive API...")
        if not os.path.exists(SERVICE_ACCOUNT_FILE):
            raise FileNotFoundError(f"❌ {SERVICE_ACCOUNT_FILE} not found!")
        
        credentials = service_account.Credentials.from_service_account_file(
            SERVICE_ACCOUNT_FILE, scopes=SCOPES
        )
        self.drive_service = build('drive', 'v3', credentials=credentials)
        print("✅ Drive API ready!")
        
        # CLIP
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"💻 Device: {self.device}")
        print("📥 Loading CLIP model...")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        print("✅ CLIP loaded\n")
        
        # Load images
        if not os.path.exists(INPUT_JSON):
            raise FileNotFoundError(f"❌ {INPUT_JSON} not found! Run drive_scanner.py first")
        
        with open(INPUT_JSON, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # FILTER OUT VIDEOS!
        all_files = self.data['images']
        self.images = [f for f in all_files if f['type'] == 'image']
        videos = [f for f in all_files if f['type'] == 'video']
        
        print(f"📸 Found {len(self.images)} IMAGES")
        print(f"🎥 Found {len(videos)} VIDEOS (will be skipped)")
        print(f"✅ Processing {len(self.images)} images only\n")
    
    def download_image(self, file_id):
        """Download image using Drive API"""
        try:
            request = self.drive_service.files().get_media(fileId=file_id)
            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request)
            
            done = False
            while not done:
                status, done = downloader.next_chunk()
            
            fh.seek(0)
            return Image.open(fh).convert('RGB')
        except Exception as e:
            raise Exception(f"Download failed: {e}")
    
    def build_index(self):
        """Build CLIP index from Drive images"""
        print("🔄 Encoding images with CLIP...")
        print(f"   (This takes ~{len(self.images) * 2 / 60:.1f} minutes)\n")
        
        image_features_list = []
        urls = []
        captions = []
        metadata = []
        failed = 0
        
        for img_data in tqdm(self.images, desc="Processing"):
            try:
                # Download image
                img = self.download_image(img_data['id'])
                
                # Preprocess for CLIP
                img_input = self.preprocess(img).unsqueeze(0).to(self.device)
                
                # Encode with CLIP (PIXELS, not text!)
                with torch.no_grad():
                    features = self.model.encode_image(img_input)
                    features = features / features.norm(dim=-1, keepdim=True)
                
                # Store
                image_features_list.append(features.cpu())
                urls.append(img_data['direct_url'])
                captions.append(img_data['name'])  # Just use filename
                metadata.append({
                    'name': img_data['name'],
                    'path': img_data['path'],
                    'size': img_data['size'],
                    'extension': img_data['extension'],
                    'file_id': img_data['id']
                })
                
            except KeyboardInterrupt:
                print(f"\n\n⚠️  Interrupted! Saving {len(image_features_list)} embeddings...")
                break
                
            except Exception as e:
                print(f"\n⚠️  Failed: {img_data['name']} - {str(e)[:100]}")
                failed += 1
        
        if not image_features_list:
            print("\n❌ ERROR: No images processed!")
            return
        
        # Stack and save
        print(f"\n💾 Saving {len(image_features_list)} embeddings...")
        
        features_matrix = torch.cat(image_features_list, dim=0)
        
        with open(OUTPUT_FILE, 'wb') as f:
            pickle.dump({
                'embeddings': features_matrix.numpy(),
                'urls': urls,
                'captions': captions,  # Just filenames
                'metadata': metadata,
                'model': 'ViT-B/32',
                'type': 'image_embeddings',
                'source': 'google_drive'
            }, f)
        
        file_size = os.path.getsize(OUTPUT_FILE) / (1024**2)
        
        print(f"\n✅ SUCCESS!\n")
        print(f"📊 Stats:")
        print(f"   ✅ Encoded: {len(urls)}")
        print(f"   ❌ Failed: {failed}")
        print(f"   📁 Size: {file_size:.2f} MB")
        print(f"\n🎉 Now run: python main.py\n")

def main():
    print("\n" + "="*60)
    print("🖼️  CLIP Drive Index Builder (Images Only, No Captions)")
    print("="*60 + "\n")
    
    try:
        builder = DriveIndexBuilder()
        builder.build_index()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted")
        print("💾 Progress saved - you can run this again to continue\n")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}\n")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
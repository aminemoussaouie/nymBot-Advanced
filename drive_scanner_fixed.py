"""
Google Drive Scanner - FIXED VERSION (Properly separates images/videos)
Run: python drive_scanner_fixed.py
"""
import os
import json
from google.oauth2 import service_account
from googleapiclient.discovery import build

# Configuration
SERVICE_ACCOUNT_FILE = 'service_account.json'
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
OUTPUT_JSON = 'drive_images.json'

# Supported formats
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp', '.heic', '.heif'}
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.flv', '.wmv'}

class DriveScanner:
    def __init__(self):
        """Initialize Google Drive API client"""
        if not os.path.exists(SERVICE_ACCOUNT_FILE):
            raise FileNotFoundError(
                f"❌ {SERVICE_ACCOUNT_FILE} not found!\n"
                "   Download from Google Cloud Console"
            )
        
        print("🔐 Authenticating with Google Drive...")
        credentials = service_account.Credentials.from_service_account_file(
            SERVICE_ACCOUNT_FILE, scopes=SCOPES
        )
        self.service = build('drive', 'v3', credentials=credentials)
        print("✅ Authentication successful!\n")
    
    def find_folder_by_name(self, folder_name):
        """Find folder ID by name"""
        query = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        results = self.service.files().list(
            q=query,
            spaces='drive',
            fields='files(id, name)'
        ).execute()
        
        items = results.get('files', [])
        if not items:
            raise ValueError(f"❌ Folder '{folder_name}' not found or not shared with service account")
        
        return items[0]['id']
    
    def list_all_files(self, folder_id, path=""):
        """Recursively list all files in folder and subfolders"""
        all_files = []
        
        query = f"'{folder_id}' in parents and trashed=false"
        results = self.service.files().list(
            q=query,
            spaces='drive',
            fields='files(id, name, mimeType, size, webContentLink, webViewLink)',
            pageSize=1000
        ).execute()
        
        items = results.get('files', [])
        
        for item in items:
            current_path = f"{path}/{item['name']}" if path else item['name']
            
            # If it's a folder, recurse
            if item['mimeType'] == 'application/vnd.google-apps.folder':
                print(f"📁 Scanning: {current_path}")
                all_files.extend(self.list_all_files(item['id'], current_path))
            
            # If it's a file, categorize it properly
            else:
                file_ext = os.path.splitext(item['name'])[1].lower()
                
                # IMAGE FILE
                if file_ext in IMAGE_EXTENSIONS:
                    all_files.append({
                        'id': item['id'],
                        'name': item['name'],
                        'path': current_path,
                        'type': 'image',  # ← CRITICAL FIX
                        'size': int(item.get('size', 0)),
                        'extension': file_ext,
                        'download_url': item.get('webContentLink', ''),
                        'view_url': item.get('webViewLink', ''),
                        'direct_url': f"https://drive.google.com/uc?export=download&id={item['id']}"
                    })
                
                # VIDEO FILE
                elif file_ext in VIDEO_EXTENSIONS:
                    all_files.append({
                        'id': item['id'],
                        'name': item['name'],
                        'path': current_path,
                        'type': 'video',  # ← CRITICAL FIX
                        'size': int(item.get('size', 0)),
                        'extension': file_ext,
                        'download_url': item.get('webContentLink', ''),
                        'view_url': item.get('webViewLink', ''),
                        'direct_url': f"https://drive.google.com/uc?export=download&id={item['id']}"
                    })
        
        return all_files
    
    def scan_folder(self, folder_name):
        """Main scanning function"""
        print(f"🔍 Looking for folder: '{folder_name}'...\n")
        folder_id = self.find_folder_by_name(folder_name)
        print(f"✅ Found folder ID: {folder_id}\n")
        
        print("📂 Scanning all files (this may take a few minutes)...\n")
        all_files = self.list_all_files(folder_id)
        
        # PROPERLY SEPARATE IMAGES AND VIDEOS
        images = [f for f in all_files if f['type'] == 'image']
        videos = [f for f in all_files if f['type'] == 'video']
        
        # Calculate stats
        total_size_mb = sum(f['size'] for f in all_files) / (1024**2)
        image_size_mb = sum(f['size'] for f in images) / (1024**2)
        video_size_mb = sum(f['size'] for f in videos) / (1024**2)
        
        print(f"\n{'='*60}")
        print(f"📊 SCAN COMPLETE!")
        print(f"{'='*60}")
        print(f"📸 Images found: {len(images)} ({image_size_mb:.2f} MB)")
        print(f"🎥 Videos found: {len(videos)} ({video_size_mb:.2f} MB)")
        print(f"📦 Total size: {total_size_mb:.2f} MB")
        print(f"{'='*60}\n")
        
        # Save to JSON with CORRECT structure
        output_data = {
            'folder_name': folder_name,
            'folder_id': folder_id,
            'total_images': len(images),
            'total_videos': len(videos),
            'total_size_mb': round(total_size_mb, 2),
            'images': images,  # ← Images go here
            'videos': videos   # ← Videos go here
        }
        
        with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"💾 Saved to: {OUTPUT_JSON}")
        print(f"\n✅ Next step:")
        print(f"   Run: python build_drive_index_no_captions.py")
        print()
        
        return output_data

def main():
    print("\n" + "="*60)
    print("🔍 Google Drive Image Scanner (FIXED)")
    print("="*60 + "\n")
    
    try:
        scanner = DriveScanner()
        results = scanner.scan_folder("nym メ")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}\n")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
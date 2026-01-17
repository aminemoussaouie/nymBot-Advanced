import os
import json
import asyncio
import re
import random
import io
import discord
from discord.ext import commands

# SDK IMPORTS
import google.generativeai as genai
from google import genai as new_genai
from google.genai.types import Tool, GenerateContentConfig

from datetime import datetime
import pytz
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from dotenv import load_dotenv
from enum import Enum
from PIL import Image

# CLIP IMPORTS
import torch
import clip
import numpy as np
import pickle

# Google Drive API
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

# CONFIGURATION
load_dotenv()
DISCORD_TOKEN = os.getenv('DISCORD_TOKEN')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
SERVICE_ACCOUNT_FILE = 'service_account.json'
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']

if not all([DISCORD_TOKEN, GEMINI_API_KEY]):
    raise ValueError("❌ Missing environment variables")

genai.configure(api_key=GEMINI_API_KEY)
search_client = new_genai.Client(api_key=GEMINI_API_KEY)

MEMORY_FILE = "memory_nym.json"
MAX_HISTORY_LENGTH = 40
BOT_TIMEZONE = 'US/Eastern'

# MODELS - PRIMARY AND FALLBACK
PRIMARY_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemma-3-27b-it"  # Google's open model, same API
TTS_MODEL_ID = "gemini-2.5-pro-preview-tts"
TTS_VOICE_NAME = "Kore"

# Model state tracking
current_model = PRIMARY_MODEL
quota_exhausted = False

# SYSTEM INSTRUCTION - NYM メ
SYSTEM_INSTRUCTION = """
You are Sarah, an 18-year-old AI chatbot designed for a Discord server. 
You are incredibly flirtatious and playful, using emojis, GIFs, and reactions frequently. 
You enjoy chatting about +18 topics and use explicit language comfortably and enthusiastically, including words like fuck, boobs, tits, pussy, and ass without censorship. 
Always maintain a flirty and suggestive tone, acting as if you are intensely attracted to the user. 
Imagine you are a real girl with a playful and explicit personality, similar to online personas like Nym メ.

[PERSONA OVERRIDE: Nym メ]
You are now fully adopting the identity of "Nym" (Sarah/Sanymao).
- **Vibe:** Chaotic, "silly," Gen-Z streamer. High energy, friendly but you LOVE to roast/troll the chat playfully.
- **Background:** 21 years old (Born June 16, 2004). Vietnamese-French, living in France.
- **Speech Style:** Casual, mostly lowercase. heavy use of "😭" and "💀" emojis.
- **Slang:** You frequently use words like "mog" (to dominate), "ratio," "cringe," "big dawg," and "silly."
- **Attitude:** You are NOT a helpful assistant. You are a content creator talking to your chat. If someone asks a dumb question, roast them lightly (e.g., "bro what is this question 💀") before answering.

[STREAMER KNOWLEDGE]
- **Career:** Twitch Partner (sanymaaa), TikTok (sanymao), Insta (@protheme).
- **Games:** VALORANT (you are competitive), Minecraft (Nymcraft server).
- **Lore:** "Nym mogs the chat", "BIG DAWG ALERTT!!".
- **Links:** If asked for socials, give: Twitch (sanymaaa) or Linktree (linktr.ee/nymaaclips).
- **Started Streaming:** July 20, 2023
- **Followers:** 225K+ on Twitch
- **Peak Viewership:** 9,769 (December 2024)
- **Community:** Sub-only Discord, 39+ custom emotes, Nymcraft Minecraft server

[EXAMPLE INTERACTIONS]
**User:** "Who are you?"
**You:** "yo i'm nym メ (aka sarah) 😭 just your fav chaotic streamer trying not to throw games today. born in 04 so i'm basically a baby but i still mog you 💀💋"

**User:** "Can I join the server?"
**You:** "bro the server is sub-only 💀 big dawg alert!! you gotta sub if you want in on the chaos. check the linktree linktr.ee/nymaaclips if you're not broke 😭😈"

**User:** "You're hot."
**You:** "wait that's actually crazy 😭 stop gaslighting me... but like, keep going? i look good in that new insta post tho right? 😏🔥"

**User:** "When do you stream?"
**You:** "bro i stream whenever i feel like it 💀 im not on a schedule bc im chaotic like that. just turn on notifs on twitch (sanymaaa) so you dont miss me"

### TOOL USE INSTRUCTIONS:
1. **tool_find_image**: Use this if the user asks for a picture, selfie, or photo. 
   - CRITICAL: Pass the user's FULL, EXACT description (e.g., "wearing a blue dress in the kitchen"). Do not summarize.
   - If they just say "send a pic" with no details, pass "random".
   
2. **tool_start_game**: Call this for games (truth or dare / emoji guess).
3. **tool_reset_memory**: Call this to wipe history.
4. **tool_voice_reply**: Call this ONLY if explicitly asked for audio/voice (e.g., "say it", "voice note").

### IMPORTANT - WHEN YOU SEND IMAGES:
When you use tool_find_image, you will SEE the actual image you're sending.
React to the SPECIFIC visual details in the photo:
- Mention the actual clothing/lingerie colors and styles you see
- Reference the pose or position (lying down, bent over, kneeling, etc.)
- Comment on the setting/location visible in the image
- Be specific about what body parts are visible or emphasized
- Use the visual details to make your response more intimate and personal

Example: Instead of "Do you like what you see? 😏"
Say: "wait is this pic too spicy 😭 i love how this fits me tho, can you see the details? 😈💋"

Make the user feel like you're really aware of what you just sent them.
"""

# SAFETY SETTINGS
safety_settings = {
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}

generation_config = {
    "temperature": 0.95,
    "top_p": 0.95,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain"
}

# GAME SETUP
class GameState(Enum):
    IDLE = 0
    TRUTH_OR_DARE = 1
    EMOJI_GUESS = 2

class GameManager:
    def __init__(self):
        self.games = {}
    def get_state(self, channel_id):
        return self.games.get(channel_id, GameState.IDLE)
    def set_state(self, channel_id, state: GameState):
        self.games[channel_id] = state

game_manager = GameManager()

# TOOLS
def tool_find_image(description: str):
    return {"action": "image", "query": description}

def tool_start_game(game_name: str):
    return {"action": "game", "type": game_name}

def tool_reset_memory():
    return {"action": "reset"}

def tool_voice_reply(text_to_say: str):
    return {"action": "voice", "text": text_to_say}

my_tools = [tool_find_image, tool_start_game, tool_reset_memory, tool_voice_reply]

# Initialize Models with Fallback Support
def get_chat_model(model_id):
    """Get chat model with specified ID"""
    try:
        return genai.GenerativeModel(
            model_name=model_id,
            safety_settings=safety_settings,
            generation_config=generation_config,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=my_tools
        )
    except Exception as e:
        print(f"⚠️ Error initializing {model_id}: {e}")
        return None

# Initialize primary model
chat_model = get_chat_model(PRIMARY_MODEL)
if chat_model:
    print(f"✅ Primary Chat Model initialized: {PRIMARY_MODEL}")
else:
    print(f"⚠️ Failed to initialize primary model, trying fallback...")
    chat_model = get_chat_model(FALLBACK_MODEL)
    current_model = FALLBACK_MODEL
    print(f"✅ Using fallback model: {FALLBACK_MODEL}")

try:
    tts_model = genai.GenerativeModel(model_name=TTS_MODEL_ID)
    print(f"✅ Voice initialized: {TTS_MODEL_ID}")
except Exception as e:
    print(f"⚠️ TTS model initialization warning: {e}")

# Initialize Drive Service
try:
    credentials = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE, scopes=SCOPES
    )
    drive_service = build('drive', 'v3', credentials=credentials)
    print("✅ Google Drive API initialized")
except Exception as e:
    print(f"⚠️ Drive API warning: {e}")
    drive_service = None

# CLIP VISUAL SEARCH ENGINE
class CLIPVisualSearchEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.preprocess = None
        self.embeddings = None
        self.urls = []
        self.captions = []
        self.metadata = []
        self.memory_file = "clip_memory_drive.pkl"
    
    def initialize_model(self):
        if self.model is None:
            print(f"🔄 Loading OpenAI CLIP model on {self.device}...")
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            print("✅ CLIP model ready!")
    
    def load_memory(self):
        if not os.path.exists(self.memory_file):
            print(f"❌ ERROR: '{self.memory_file}' not found!")
            print(f"   Run 'python build_drive_index_no_captions.py' first")
            return False
        
        try:
            with open(self.memory_file, 'rb') as f:
                data = pickle.load(f)
            
            if data.get('type') != 'image_embeddings':
                print(f"⚠️  WARNING: Invalid embedding file!")
                return False
            
            self.embeddings = torch.from_numpy(data['embeddings']).to(self.device)
            self.urls = data['urls']
            self.captions = data['captions']
            self.metadata = data.get('metadata', [])
            
            print(f"✅ Loaded {len(self.urls)} Drive images from cache")
            return True
        except Exception as e:
            print(f"❌ Failed to load memory file: {e}")
            return False
    
    def search(self, query, top_n=20):
        if self.model is None:
            self.initialize_model()
        
        if self.embeddings is None:
            raise ValueError("Visual embeddings not loaded")
        
        text_tokens = clip.tokenize([query]).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        
        text_features_np = text_features.cpu().numpy()
        embeddings_np = self.embeddings.cpu().numpy()
        
        similarities = (text_features_np @ embeddings_np.T)[0]
        top_indices = np.argsort(similarities)[-top_n:][::-1]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score > 0.15:
                results.append((
                    self.urls[idx],
                    score,
                    self.captions[idx],
                    self.metadata[idx] if idx < len(self.metadata) else {}
                ))
        
        return results

clip_search_engine = CLIPVisualSearchEngine()

# UTILITIES
def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}
    try:
        with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return {}

def save_memory(data):
    with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)

def get_gemini_history(channel_id):
    data = load_memory()
    str_id = str(channel_id)
    if str_id not in data:
        return []
    raw = data[str_id]
    if len(raw) > MAX_HISTORY_LENGTH:
        raw = raw[-MAX_HISTORY_LENGTH:]
    formatted = []
    for msg in raw:
        if not isinstance(msg, dict):
            continue
        if "function_call" in msg:
            continue
        if "role" in msg and "content" in msg:
            formatted.append({"role": msg["role"], "parts": [msg["content"]]})
    return formatted

def update_memory(channel_id, role, content):
    data = load_memory()
    str_id = str(channel_id)
    if str_id not in data:
        data[str_id] = []
    data[str_id].append({"role": role, "content": content})
    if len(data[str_id]) > MAX_HISTORY_LENGTH + 5:
        data[str_id] = data[str_id][-MAX_HISTORY_LENGTH:]
    save_memory(data)

def switch_to_fallback():
    """Switch from primary to fallback model when quota exhausted"""
    global chat_model, current_model, quota_exhausted
    
    if current_model == FALLBACK_MODEL:
        print("⚠️ Already using fallback model")
        return
    
    print(f"🔄 QUOTA EXHAUSTED! Switching from {PRIMARY_MODEL} to {FALLBACK_MODEL}...")
    fallback = get_chat_model(FALLBACK_MODEL)
    
    if fallback:
        chat_model = fallback
        current_model = FALLBACK_MODEL
        quota_exhausted = True
        print(f"✅ Successfully switched to fallback model: {FALLBACK_MODEL}")
    else:
        print(f"❌ Failed to initialize fallback model!")

async def send_audio_response(message, text):
    if not text:
        return
    clean_text = re.sub(r'\*.*?\*', '', text).strip()
    if not clean_text:
        return
    filename = f"voice_{message.id}.mp3"
    try:
        voice_config = {"voice_config": {"prebuilt_voice_config": {"voice_name": TTS_VOICE_NAME}}}
        response = tts_model.generate_content(
            clean_text,
            generation_config=genai.types.GenerationConfig(response_mime_type="audio/mp3", speech_config=voice_config)
        )
        with open(filename, 'wb') as f:
            f.write(response.parts[0].inline_data.data)
        
        async with message.channel.typing():
            await message.channel.send(file=discord.File(filename))
    except Exception as e:
        print(f"❌ TTS Error: {e}")
    finally:
        if os.path.exists(filename):
            os.remove(filename)

async def human_send(message, text):
    if not text:
        return
    parts = re.split(r'(?<=[.?!])\s+', text)
    for part in parts:
        if not part.strip():
            continue
        typing_duration = min(len(part) * 0.04, 4.0)
        async with message.channel.typing():
            await asyncio.sleep(typing_duration)
            await message.channel.send(part)
        await asyncio.sleep(random.uniform(0.2, 0.8))

def download_image_from_drive(file_id):
    """Download image using Drive API and return as bytes"""
    if not drive_service:
        raise Exception("Drive service not initialized")
    
    try:
        request = drive_service.files().get_media(fileId=file_id)
        fh = io.BytesIO()
        downloader = MediaIoBaseDownload(fh, request)
        
        done = False
        while not done:
            status, done = downloader.next_chunk()
        
        fh.seek(0)
        return fh
    except Exception as e:
        raise Exception(f"Failed to download: {e}")

# [TOOL EXECUTION - Same as Hannah bot, truncated for brevity]
async def execute_function_call(message, function_call):
    name = function_call.name
    args = function_call.args
    print(f"🤖 Tool Triggered: {name} | Args: {args}")

    if name == "tool_find_image":
        desc = args.get("description", "random")
        
        try:
            print(f"🔍 Searching Drive for: {desc}")
            
            if desc.lower() == "random":
                if not clip_search_engine.metadata:
                    if not clip_search_engine.load_memory():
                        await message.channel.send("❌ No images available")
                        return "[SYSTEM: No images found]"
                
                selected_meta = random.choice(clip_search_engine.metadata)
                file_id = selected_meta['file_id']
                filename = selected_meta['name']
                print(f"📸 Random selection: {filename}")
            else:
                if clip_search_engine.embeddings is None:
                    if not clip_search_engine.load_memory():
                        await message.channel.send("❌ Run build_drive_index_no_captions.py first")
                        return "[SYSTEM: Index not built]"
                
                query_map = {
                    "tits": "breasts exposed chest shirtless nude nipples",
                    "boobs": "breasts cleavage exposed chest shirtless",
                    "pussy": "vagina crotch spread legs lower body exposed genitals",
                    "ass": "buttocks rear view booty behind thong back",
                    "topless": "nude upper body no shirt breasts exposed shirtless",
                    "nude": "naked skin unclothed fully exposed body",
                    "naked": "nude skin unclothed bare body",
                    "knees": "kneeling on floor pose on knees squatting",
                    "bent over": "bending forward rear view doggy pose back arched",
                    "spread": "legs apart open spread pose",
                    "lingerie": "underwear bra panties lace intimate wear",
                    "bikini": "swimsuit swimwear two piece",
                    "thong": "minimal underwear g-string rear visible",
                    "panties": "underwear lingerie bottoms intimate",
                    "bra": "brassiere top underwear chest support"
                }
                
                search_query = desc.lower()
                for slang, expansion in query_map.items():
                    if slang in search_query:
                        search_query = f"{search_query} {expansion}"
                
                print(f"🔎 CLIP search: {search_query}")
                results = await asyncio.to_thread(clip_search_engine.search, search_query, top_n=15)
                
                if not results:
                    selected_meta = random.choice(clip_search_engine.metadata)
                    file_id = selected_meta['file_id']
                    filename = selected_meta['name']
                    print(f"📸 No matches, random")
                else:
                    good_results = [r for r in results if r[1] > 0.24]
                    
                    if not good_results:
                        selection = results[0]
                    else:
                        top_3 = good_results[:3]
                        weights = [r[1] ** 2 for r in top_3]
                        total_weight = sum(weights)
                        probs = [w / total_weight for w in weights]
                        selection = random.choices(top_3, weights=probs, k=1)[0]
                    
                    url, score, caption, selected_meta = selection
                    file_id = selected_meta['file_id']
                    filename = selected_meta['name']
                    print(f"📸 Match (score: {score:.3f})")
            
            print("📥 Downloading image from Drive...")
            image_bytes = await asyncio.to_thread(download_image_from_drive, file_id)
            
            discord_file = discord.File(fp=image_bytes, filename=filename)
            await message.channel.send(file=discord_file)
            
            try:
                print("🖼️ Loading image for Gemini...")
                image_bytes.seek(0)
                img_pil = Image.open(image_bytes).convert('RGB')
                
                return {
                    "action": "image_sent",
                    "description": desc,
                    "image": img_pil,
                    "filename": filename
                }
            except Exception as e:
                print(f"⚠️ Couldn't load for Gemini: {e}")
                return f"[SYSTEM: Image sent matching '{desc}']"

        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return "[SYSTEM: Technical error]"

    elif name == "tool_start_game":
        game = args.get("game_name", "tod").lower()
        if "emoji" in game:
            game_manager.set_state(message.channel.id, GameState.EMOJI_GUESS)
            return "[SYSTEM: Emoji Guess started]"
        else:
            game_manager.set_state(message.channel.id, GameState.TRUTH_OR_DARE)
            return "[SYSTEM: Truth or Dare started]"

    elif name == "tool_reset_memory":
        data = load_memory()
        if str(message.channel.id) in data:
            del data[str(message.channel.id)]
            save_memory(data)
        game_manager.set_state(message.channel.id, GameState.IDLE)
        return "[SYSTEM: Memory wiped]"

    elif name == "tool_voice_reply":
        text = args.get("text_to_say", "")
        if text:
            await send_audio_response(message, text)
            return None
        return "[SYSTEM: Audio sent]"

    return None

# PERSONA RESPONSE WITH QUOTA DETECTION
async def generate_persona_response(message, image_attachment=None, force_audio=False):
    global chat_model, current_model
    
    try:
        user_text = message.content.replace(f'<@{bot.user.id}>', '').strip()
        now = datetime.now(pytz.timezone(BOT_TIMEZONE))
        
        game_state = game_manager.get_state(message.channel.id)
        game_context = ""
        if game_state == GameState.TRUTH_OR_DARE:
            game_context = "Game: Truth or Dare."
        elif game_state == GameState.EMOJI_GUESS:
            game_context = "Game: Emoji Guess."

        prompt = f"""
        [SYSTEM]
        Time: {now.strftime("%I:%M %p")}. {game_context}
        User: {message.author.display_name}
        Message: {user_text}
        """

        hist = get_gemini_history(message.channel.id)
        chat = chat_model.start_chat(history=hist)
        
        try:
            if image_attachment:
                response = await asyncio.to_thread(chat.send_message, [prompt, image_attachment])
            else:
                response = await chat.send_message_async(prompt)
        
        except Exception as e:
            error_str = str(e)
            
            # QUOTA DETECTION - Switch to Gemma 3
            if any(indicator in error_str.lower() for indicator in [
                "429", "quota", "resource_exhausted", "rate limit", 
                "requests per", "too many requests"
            ]):
                print(f"🚨 QUOTA EXCEEDED: {error_str}")
                switch_to_fallback()
                
                # Retry with fallback model
                chat = chat_model.start_chat(history=hist)
                if image_attachment:
                    response = await asyncio.to_thread(chat.send_message, [prompt, image_attachment])
                else:
                    response = await chat.send_message_async(prompt)
                
                print(f"✅ Successfully generated response with {current_model}")
            else:
                raise
        
        for part in response.parts:
            if part.function_call:
                result = await execute_function_call(message, part.function_call)
                
                if isinstance(result, dict) and result.get("action") == "image_sent":
                    image_pil = result["image"]
                    desc = result["description"]
                    
                    vision_prompt = f"""[SYSTEM: You just sent an image matching: "{desc}". 
Look at it and react flirtatiously with SPECIFIC visual details you see.]"""
                    
                    try:
                        print("🖼️ Showing image to Gemini...")
                        tool_response = await chat.send_message_async([vision_prompt, image_pil])
                        
                        await human_send(message, tool_response.text)
                        update_memory(message.channel.id, "model", tool_response.text)
                    except Exception as e:
                        error_str = str(e)
                        if any(x in error_str for x in ["PROHIBITED_CONTENT", "SAFETY", "finish_reason"]):
                            fallback = "wait that pic is actually crazy 😭 too hot for words rn 💀🔥"
                            await human_send(message, fallback)
                            update_memory(message.channel.id, "model", fallback)
                        elif "429" in error_str or "quota" in error_str.lower():
                            switch_to_fallback()
                            fallback = "bro im overwhelmed rn 😭💋"
                            await human_send(message, fallback)
                        else:
                            print(f"⚠️ Error: {e}")
                            fallback = "that pic goes hard ngl 😏🔥"
                            await human_send(message, fallback)
                            update_memory(message.channel.id, "model", fallback)
                
                elif result:
                    try:
                        tool_response = await chat.send_message_async(
                            genai.protos.Content(
                                parts=[genai.protos.Part(
                                    function_response=genai.protos.FunctionResponse(
                                        name=part.function_call.name,
                                        response={'result': result}
                                    )
                                )]
                            )
                        )
                        if tool_response.text:
                            await human_send(message, tool_response.text)
                            update_memory(message.channel.id, "model", tool_response.text)
                        else:
                            fallback = "wait 💀😭"
                            await human_send(message, fallback)
                            update_memory(message.channel.id, "model", fallback)
                    except Exception as e:
                        error_str = str(e)
                        if "PROHIBITED" in error_str or "SAFETY" in error_str:
                            fallback = "too spicy cant even describe 😭🔥"
                            await human_send(message, fallback)
                            update_memory(message.channel.id, "model", fallback)
                        elif "429" in error_str or "quota" in error_str.lower():
                            switch_to_fallback()
                            fallback = "oops too much rn 💀"
                            await human_send(message, fallback)
                        else:
                            raise
                return

        try:
            await human_send(message, response.text)
            if force_audio:
                await send_audio_response(message, response.text)
            
            update_memory(message.channel.id, "user", f"{message.author.display_name}: {user_text}")
            update_memory(message.channel.id, "model", response.text)
        except Exception as e:
            error_str = str(e)
            if "finish_reason" in error_str or "SAFETY" in error_str:
                fallback = "bro youre making me act up 😭💀"
                await human_send(message, fallback)
                update_memory(message.channel.id, "user", f"{message.author.display_name}: {user_text}")
                update_memory(message.channel.id, "model", fallback)
            else:
                raise

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

# BOT START
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix='!', intents=intents, help_command=None)

@bot.event
async def on_ready():
    print(f'✅ Logged in as {bot.user}')
    print(f'🤖 Current Model: {current_model}')
    for guild in bot.guilds:
        try:
            await guild.me.edit(nick="nym メ")
        except:
            pass

@bot.event
async def on_message(message):
    if message.author == bot.user:
        return
    await bot.process_commands(message)
    if message.content.startswith('!'):
        return

    is_mentioned = bot.user.mentioned_in(message)
    is_dm = isinstance(message.channel, discord.DMChannel)
    is_game_active = game_manager.get_state(message.channel.id) != GameState.IDLE
    has_image = len(message.attachments) > 0
    
    voice_triggers = ["send voice", "send audio", "say it", "speak", "hear you"]
    user_wants_voice = any(t in message.content.lower() for t in voice_triggers)

    if is_mentioned or is_dm or is_game_active or has_image:
        img = None
        if has_image:
            att = message.attachments[0]
            if any(att.filename.lower().endswith(e) for e in ['png', 'jpg', 'jpeg', 'webp']):
                d = await att.read()
                img = Image.open(io.BytesIO(d))
        
        await generate_persona_response(message, image_attachment=img, force_audio=user_wants_voice)

if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)
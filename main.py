import sys
import pickle
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import threading
import time
import os
import speech_recognition as sr
from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS
import pygame

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QTextEdit, 
                             QLineEdit, QStackedWidget, QFrame, QScrollArea, 
                             QSizePolicy, QGraphicsDropShadowEffect)
from PyQt6.QtCore import QTimer, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPainterPath, QColor, QFont

# --- INITIALIZATION ---
pygame.mixer.init()
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY") or "")
engine = pyttsx3.init()

SYSTEM_PROMPT = """
You are a Sign Language Teaching Assistant. Your goal is to help users learn sign language.
STRICT RULES:
1. ONLY answer questions related to sign language, deaf culture, or communication.
2. If a user asks anything outside this scope, politely decline.
3. Keep responses concise, encouraging, and professional.
"""

# --- ML SETUP ---
try:
    model_dict = pickle.load(open('./model.p', 'rb'))
    model = model_dict['model']
except FileNotFoundError:
    print("WARNING: model.p not found! Please ensure it is in the same directory.")
    model = None

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_hands_mesh = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.5, max_num_hands=1)

labels_dict = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J', 10: 'K', 11: 'L', 12: 'M',
    13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S', 19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y',
    25: 'Z', 26: '0', 27: '1', 28: '2', 29: '3', 30: '4', 31: '5', 32: '6', 33: '7', 34: '8', 35: '9',
    36: ' ', 37: '.'
}

shortcuts = {
    'A': 'Am', 'B': 'Bathroom', 'C': 'Call', 'D': 'Doctor', 'E': 'Excuse', 'F': 'Food', 
    'G': 'Good', 'H': 'Help', 'I': 'I', 'J': 'Just', 'K': 'Know', 'L': 'Lets go', 
    'M': 'Me', 'N': 'Need', 'O': 'Okay', 'P': 'Please', 'Q': 'Question', 'R': 'Repeat', 
    'S': 'Sorry', 'T': 'Thank you', 'U': 'Understand', 'V': 'Very', 'W': 'Water', 
    'X': 'Help', 'Y': 'You', 'Z': 'Love'
}

# --- CUSTOM WIDGET TO RENDER THE VIDEO ---
class VideoDisplay(QWidget):
    def __init__(self):
        super().__init__()
        self._pixmap = None
        self.is_paused = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_video_pixmap(self, pixmap, paused=False):
        self._pixmap = pixmap
        self.is_paused = paused
        self.update() 

    def paintEvent(self, event):
        if self._pixmap is not None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

            # Fit strictly to the container with no bleeding
            target_size = min(self.width(), self.height())
            scaled_pixmap = self._pixmap.scaled(
                target_size, target_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )

            x = (self.width() - target_size) // 2
            y = (self.height() - target_size) // 2

            # Use 16px radius to perfectly match the surrounding card's inner curves
            path = QPainterPath()
            path.addRoundedRect(x, y, target_size, target_size, 16, 16) 
            painter.setClipPath(path)

            painter.drawPixmap(x, y, scaled_pixmap)

            # Draw Paused Overlay if applicable
            if self.is_paused:
                painter.fillRect(x, y, target_size, target_size, QColor(15, 23, 42, 140)) # Dark transparent overlay
                
                painter.setPen(Qt.GlobalColor.white)
                painter.setFont(QFont("Segoe UI", 26, QFont.Weight.Bold))
                painter.drawText(x, y, target_size, target_size, Qt.AlignmentFlag.AlignCenter, "⏸️ PAUSED")
                
                painter.setFont(QFont("Segoe UI", 16, QFont.Weight.Medium))
                painter.drawText(x, y + 45, target_size, target_size, Qt.AlignmentFlag.AlignCenter, "Detection Disabled")


# --- THREADS FOR ASYNC TASKS ---
class GroqTaskThread(QThread):
    result_ready = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, messages, model_name="llama-3.3-70b-versatile"):
        super().__init__()
        self.messages = messages
        self.model_name = model_name

    def run(self):
        try:
            chat_completion = client.chat.completions.create(
                messages=self.messages,
                model=self.model_name,
            )
            result = chat_completion.choices[0].message.content.strip()
            if result.startswith('"') and result.endswith('"'):
                result = result[1:-1]
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))

class AudioListenThread(QThread):
    text_ready = pyqtSignal(str)
    failed = pyqtSignal()

    def run(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            r.adjust_for_ambient_noise(source)
            try:
                audio = r.listen(source, timeout=5, phrase_time_limit=10)
                text = r.recognize_google(audio)
                self.text_ready.emit(text)
            except Exception:
                self.failed.emit()

# --- MAIN APP UI ---
class SignSpeakApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SignSpeak Live")
        self.resize(1400, 900)
        
        self.setStyleSheet("""
            QMainWindow { background-color: #E2E8F0; font-family: 'Segoe UI', 'Inter', sans-serif; }
            QLabel { font-family: 'Segoe UI', 'Inter', sans-serif; }
        """)

        # State Variables
        self.active_mode = "spell"
        self.is_paused = False
        self.expected_features = 42
        self.stabilization_buffer = []
        self.last_registered_time = time.time()
        self.registration_delay = 1.5 
        self.word_buffer = ""
        self.sentence_parts = []

        # Central Widget & Stacked Layout
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(30, 30, 30, 30) 
        
        self.stacked_widget = QStackedWidget()
        self.main_layout.addWidget(self.stacked_widget)

        # Setup Views
        self.setup_landing_view()
        self.setup_home_view()
        self.setup_chatbot_view()
        self.setup_tutorial_view()

        # Added to Stack - Index Mapping
        self.stacked_widget.addWidget(self.landing_widget)   # Index 0
        self.stacked_widget.addWidget(self.home_widget)      # Index 1
        self.stacked_widget.addWidget(self.chatbot_widget)   # Index 2
        self.stacked_widget.addWidget(self.tutorial_widget)  # Index 3

        self.cap = cv2.VideoCapture(0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_video_feed)
        self.timer.start(30) 

        self.active_threads = []

    # --- UI LAYOUTS ---
    def setup_landing_view(self):
        """PAGE 1: The Landing/Intro Screen"""
        self.landing_widget = QWidget()
        layout = QVBoxLayout(self.landing_widget)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Title
        lbl_title = QLabel("SignSpeak")
        lbl_title.setStyleSheet("font-size: 80px; font-weight: 800; color: #0F172A; letter-spacing: -1px;")
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Subtitle
        lbl_sub = QLabel("Giving voice to every gesture.")
        lbl_sub.setStyleSheet("font-size: 26px; color: #64748B; font-weight: 500; margin-bottom: 50px;")
        lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Start Button
        btn_start = QPushButton("Start Detecting 🚀")
        btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_start.setStyleSheet("""
            QPushButton { 
                background-color: #3B82F6; color: #FFFFFF; font-weight: bold; font-size: 20px; 
                border-radius: 16px; padding: 20px 40px; border: none;
            }
            QPushButton:hover { background-color: #2563EB; }
            QPushButton:pressed { background-color: #1D4ED8; margin-top: 4px; }
        """)
        self.apply_shadow(btn_start, blur=20, alpha=30, offset_y=8)
        btn_start.clicked.connect(lambda: self.stacked_widget.setCurrentIndex(1))

        # Centering container for the button
        btn_container = QHBoxLayout()
        btn_container.addStretch()
        btn_container.addWidget(btn_start)
        btn_container.addStretch()

        layout.addStretch()
        layout.addWidget(lbl_title)
        layout.addWidget(lbl_sub)
        layout.addLayout(btn_container)
        layout.addStretch()

    def setup_home_view(self):
        """PAGE 2: The Main Dashboard"""
        self.home_widget = QWidget()
        layout = QHBoxLayout(self.home_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(30) 
        
        # --- LEFT PANEL (Video Card - 60%) ---
        self.camera_card = QFrame()
        self.camera_card.setStyleSheet("background-color: #FFFFFF; border-radius: 20px;")
        self.apply_shadow(self.camera_card)
        
        left_layout = QVBoxLayout(self.camera_card)
        # 10px margin perfectly frames the video matching the outer radius
        left_layout.setContentsMargins(10, 10, 10, 10) 
        left_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.video_display = VideoDisplay()
        left_layout.addWidget(self.video_display)
        
        layout.addWidget(self.camera_card, stretch=6)

        # --- RIGHT PANEL (Controls - 40%) ---
        self.right_container = QWidget()
        right_layout = QVBoxLayout(self.right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(20)

        # Card 1 - Modes
        self.modes_card = QFrame()
        self.modes_card.setStyleSheet("background-color: #FFFFFF; border-radius: 16px;")
        self.apply_shadow(self.modes_card)
        modes_layout = QVBoxLayout(self.modes_card)
        modes_layout.setContentsMargins(20, 20, 20, 20)
        modes_layout.setSpacing(15)

        lbl_modes = QLabel("MODES")
        lbl_modes.setStyleSheet("color: #64748B; font-weight: 600; font-size: 14px; text-transform: uppercase;")
        modes_layout.addWidget(lbl_modes)
        
        btn_modes_layout = QHBoxLayout()
        btn_modes_layout.setSpacing(10)
        self.btn_spell = self.create_button("🔤\nAlphabets", lambda: self.set_mode("spell"), active=True)
        self.btn_phrase = self.create_button("🧩\nWords", lambda: self.set_mode("phrase"))
        self.btn_tutorial = self.create_button("🎓\nTutorial", lambda: self.set_mode("tutorial"))
        self.btn_chatbot = self.create_button("🤖\nChatbot", lambda: self.set_mode("chatbot"))
        btn_modes_layout.addWidget(self.btn_spell)
        btn_modes_layout.addWidget(self.btn_phrase)
        btn_modes_layout.addWidget(self.btn_tutorial)
        btn_modes_layout.addWidget(self.btn_chatbot)
        modes_layout.addLayout(btn_modes_layout)
        right_layout.addWidget(self.modes_card)

        # Card 2 - Status
        self.status_card = QFrame()
        self.status_card.setStyleSheet("background-color: #FFFFFF; border-radius: 16px;")
        self.apply_shadow(self.status_card)
        status_layout = QVBoxLayout(self.status_card)
        status_layout.setContentsMargins(20, 20, 20, 20)
        status_layout.setSpacing(10)

        lbl_status = QLabel("ACTIVE GESTURE STATUS")
        lbl_status.setStyleSheet("color: #64748B; font-weight: 600; font-size: 14px; text-transform: uppercase;")
        status_layout.addWidget(lbl_status)
        
        # Initialize Rich Text for specific styling
        self.lbl_conf = QLabel('<span style="color: #0F172A; font-weight: bold;">Confidence:</span> <span style="color: #EF4444; font-weight: bold;">0%</span>')
        self.lbl_conf.setStyleSheet("font-size: 16px;") 
        
        self.lbl_alpha = QLabel("Detected: —")
        self.lbl_alpha.setStyleSheet("color: #0F172A; font-weight: bold; font-size: 32px;")
        
        self.lbl_word = QLabel("Word: —")
        self.lbl_word.setStyleSheet("color: #334155; font-weight: 600; font-size: 20px;")
        
        status_layout.addWidget(self.lbl_conf)
        status_layout.addWidget(self.lbl_alpha)
        status_layout.addWidget(self.lbl_word)
        right_layout.addWidget(self.status_card)

        # Card 3 - Log Output
        self.log_card = QFrame()
        self.log_card.setStyleSheet("background-color: #FFFFFF; border-radius: 16px;")
        self.apply_shadow(self.log_card)
        log_layout = QVBoxLayout(self.log_card)
        log_layout.setContentsMargins(20, 20, 20, 20)
        log_layout.setSpacing(10)

        lbl_log = QLabel("SIGN LOG OUTPUT")
        lbl_log.setStyleSheet("color: #64748B; font-weight: 600; font-size: 14px; text-transform: uppercase;")
        log_layout.addWidget(lbl_log)

        self.log_textbox = QTextEdit()
        self.log_textbox.setReadOnly(True)
        self.log_textbox.setStyleSheet("""
            QTextEdit { 
                background-color: #F8FAFC; color: #0F172A; font-weight: bold; font-size: 22px; 
                border-radius: 12px; border: 1px solid #E2E8F0; padding: 15px; 
            }
        """)
        log_layout.addWidget(self.log_textbox)
        right_layout.addWidget(self.log_card)

        # Controls Row
        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(10)
        self.btn_reset = self.create_button("♻️\nReset", self.action_reset)
        self.btn_pause = self.create_button("⏸️\nPause", self.action_toggle_pause)
        self.btn_back = self.create_button("↩️\nBack", self.action_backspace)
        self.btn_hindi = self.create_button("🇮🇳\nHindi", lambda: self.action_translate("Hindi"))
        self.btn_marathi = self.create_button("🗺️\nMarathi", lambda: self.action_translate("Marathi"))
        self.btn_enhance = self.create_button("⚡\nEnhance", self.action_enhance)
        self.btn_speak = self.create_button("🗣️\nSpeak", self.action_speak, highlight=True) 

        controls_layout.addWidget(self.btn_reset)
        controls_layout.addWidget(self.btn_pause)
        controls_layout.addWidget(self.btn_back)
        controls_layout.addWidget(self.btn_hindi)
        controls_layout.addWidget(self.btn_marathi)
        controls_layout.addWidget(self.btn_enhance)
        controls_layout.addWidget(self.btn_speak)
        right_layout.addLayout(controls_layout)

        layout.addWidget(self.right_container, stretch=4)

    def setup_chatbot_view(self):
        """PAGE 3: Chatbot View"""
        self.chatbot_widget = QWidget()
        layout = QVBoxLayout(self.chatbot_widget)
        
        cb_frame = QFrame()
        cb_frame.setStyleSheet("QFrame { background-color: #FFFFFF; border-radius: 20px; }")
        self.apply_shadow(cb_frame)
        cb_layout = QVBoxLayout(cb_frame)
        cb_layout.setContentsMargins(30, 30, 30, 30)

        header_layout = QHBoxLayout()
        btn_back = QPushButton("↩️ Back to Camera")
        btn_back.setStyleSheet("QPushButton { font-weight: 600; font-size: 16px; color: #64748B; border: none; background: transparent; } QPushButton:hover { color: #3B82F6; }")
        btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_back.clicked.connect(lambda: self.stacked_widget.setCurrentIndex(1)) # Back to index 1
        
        lbl_title = QLabel("🤖 Sign Language Chatbot")
        lbl_title.setStyleSheet("font-weight: bold; font-size: 24px; color: #0F172A; border: none;")
        
        header_layout.addWidget(btn_back, alignment=Qt.AlignmentFlag.AlignLeft)
        header_layout.addWidget(lbl_title, alignment=Qt.AlignmentFlag.AlignRight)
        cb_layout.addLayout(header_layout)

        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setStyleSheet("QTextEdit { background-color: #F8FAFC; color: #0F172A; font-size: 16px; border-radius: 12px; border: 1px solid #E2E8F0; padding: 15px; margin-top: 15px; }")
        self.chat_display.insertPlainText("🤖 Bot: Hello! Ask me anything regarding Sign Language.\n\n")
        cb_layout.addWidget(self.chat_display)

        input_layout = QHBoxLayout()
        input_layout.setContentsMargins(0, 15, 0, 0)
        self.chat_entry = QLineEdit()
        self.chat_entry.setPlaceholderText("Type a question or use voice...")
        self.chat_entry.setStyleSheet("QLineEdit { background-color: #F8FAFC; color: #0F172A; font-size: 16px; height: 50px; border-radius: 12px; border: 1px solid #CBD5E1; padding: 10px 15px; } QLineEdit:focus { border: 2px solid #3B82F6; }")
        self.chat_entry.returnPressed.connect(self.action_chatbot_send)
        
        self.btn_chat_mic = QPushButton("🗣️ Speak")
        self.btn_chat_mic.setStyleSheet("QPushButton { background-color: #F59E0B; color: white; font-weight: bold; font-size: 15px; border-radius: 12px; padding: 12px 20px; border: none; } QPushButton:hover { background-color: #D97706; } QPushButton:pressed { background-color: #B45309; margin-top: 2px; }")
        self.btn_chat_mic.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_chat_mic.clicked.connect(self.action_chatbot_audio)
        
        self.btn_chat_send = QPushButton("⚡ Send")
        self.btn_chat_send.setStyleSheet("QPushButton { background-color: #10B981; color: white; font-weight: bold; font-size: 15px; border-radius: 12px; padding: 12px 20px; border: none; } QPushButton:hover { background-color: #059669; } QPushButton:pressed { background-color: #047857; margin-top: 2px; }")
        self.btn_chat_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_chat_send.clicked.connect(self.action_chatbot_send)

        input_layout.addWidget(self.chat_entry)
        input_layout.addWidget(self.btn_chat_mic)
        input_layout.addWidget(self.btn_chat_send)
        cb_layout.addLayout(input_layout)

        layout.addWidget(cb_frame)

    def setup_tutorial_view(self):
        """PAGE 4: Tutorial View"""
        self.tutorial_widget = QWidget()
        layout = QVBoxLayout(self.tutorial_widget)
        
        tut_frame = QFrame()
        tut_frame.setStyleSheet("QFrame { background-color: #FFFFFF; border-radius: 20px; }")
        self.apply_shadow(tut_frame)
        tut_layout = QVBoxLayout(tut_frame)
        tut_layout.setContentsMargins(30, 30, 30, 30)

        header_layout = QHBoxLayout()
        btn_back = QPushButton("↩️ Back to Camera")
        btn_back.setStyleSheet("QPushButton { font-weight: 600; font-size: 16px; color: #64748B; border: none; background: transparent; } QPushButton:hover { color: #3B82F6; }")
        btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_back.clicked.connect(lambda: self.stacked_widget.setCurrentIndex(1)) # Back to index 1
        
        lbl_title = QLabel("🎓 Interactive Tutorial")
        lbl_title.setStyleSheet("font-weight: bold; font-size: 24px; color: #0F172A; border: none;")
        
        header_layout.addWidget(btn_back, alignment=Qt.AlignmentFlag.AlignLeft)
        header_layout.addWidget(lbl_title, alignment=Qt.AlignmentFlag.AlignRight)
        tut_layout.addLayout(header_layout)

        self.tut_scroll = QScrollArea()
        self.tut_scroll.setWidgetResizable(True)
        self.tut_scroll.setStyleSheet("QScrollArea { background-color: #F8FAFC; border-radius: 12px; border: 1px solid #E2E8F0; margin-top: 15px; } QWidget#TutContent { background-color: #F8FAFC; }")
        
        self.tut_content = QWidget()
        self.tut_content.setObjectName("TutContent")
        self.tut_content_layout = QVBoxLayout(self.tut_content)
        self.tut_content_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.tut_scroll.setWidget(self.tut_content)
        tut_layout.addWidget(self.tut_scroll)

        self._add_tutorial_bubble("🤖 Bot: Welcome to the Tutorial!\nAsk me 'sign A' or 'sign 1'.", False)

        input_layout = QHBoxLayout()
        input_layout.setContentsMargins(0, 15, 0, 0)
        self.tut_entry = QLineEdit()
        self.tut_entry.setPlaceholderText("Ask 'sign a'...")
        self.tut_entry.setStyleSheet("QLineEdit { background-color: #F8FAFC; color: #0F172A; font-size: 16px; height: 50px; border-radius: 12px; border: 1px solid #CBD5E1; padding: 10px 15px; } QLineEdit:focus { border: 2px solid #3B82F6; }")
        self.tut_entry.returnPressed.connect(self.action_tutorial_send)
        
        self.btn_tut_send = QPushButton("⚡ Send")
        self.btn_tut_send.setStyleSheet("QPushButton { background-color: #10B981; color: white; font-weight: bold; font-size: 15px; border-radius: 12px; padding: 12px 20px; border: none; } QPushButton:hover { background-color: #059669; } QPushButton:pressed { background-color: #047857; margin-top: 2px; }")
        self.btn_tut_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tut_send.clicked.connect(self.action_tutorial_send)

        input_layout.addWidget(self.tut_entry)
        input_layout.addWidget(self.btn_tut_send)
        tut_layout.addLayout(input_layout)

        layout.addWidget(tut_frame)

    # --- UI HELPERS ---
    def apply_shadow(self, widget, blur=20, alpha=25, offset_x=0, offset_y=6):
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(blur)
        shadow.setColor(QColor(15, 23, 42, alpha)) 
        shadow.setOffset(offset_x, offset_y)
        widget.setGraphicsEffect(shadow)

    def create_button(self, text, command, active=False, highlight=False):
        btn = QPushButton(text)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        btn.setMinimumHeight(75) 
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        
        if active or highlight:
            bg_color = "#3B82F6" if active else "#10B981"
            hover_color = "#2563EB" if active else "#059669"
            pressed_color = "#1D4ED8" if active else "#047857"
            style = f"""
                QPushButton {{ background-color: {bg_color}; color: #FFFFFF; font-weight: bold; font-size: 13px; border-radius: 12px; border: none; padding: 5px; }}
                QPushButton:hover {{ background-color: {hover_color}; }}
                QPushButton:pressed {{ background-color: {pressed_color}; margin-top: 3px; }}
            """
        else:
            style = """
                QPushButton { background-color: #FFFFFF; color: #475569; font-weight: 600; font-size: 13px; border-radius: 12px; border: 1px solid #E2E8F0; padding: 5px; }
                QPushButton:hover { background-color: #F8FAFC; color: #3B82F6; border: 1px solid #CBD5E1; }
                QPushButton:pressed { background-color: #F1F5F9; margin-top: 3px; }
            """
            
        btn.setStyleSheet(style)
        btn.clicked.connect(command)
        self.apply_shadow(btn, blur=8, alpha=15, offset_y=3)
        return btn

    def _update_mode_buttons(self):
        modes = [
            ("spell", self.btn_spell), ("phrase", self.btn_phrase), 
            ("tutorial", self.btn_tutorial), ("chatbot", self.btn_chatbot)
        ]
        for mode, btn in modes:
            if self.active_mode == mode:
                btn.setStyleSheet("QPushButton { background-color: #3B82F6; color: #FFFFFF; font-weight: bold; font-size: 13px; border-radius: 12px; border: none; padding: 5px; } QPushButton:hover { background-color: #2563EB; } QPushButton:pressed { background-color: #1D4ED8; margin-top: 3px; }")
            else:
                btn.setStyleSheet("QPushButton { background-color: #FFFFFF; color: #475569; font-weight: 600; font-size: 13px; border-radius: 12px; border: 1px solid #E2E8F0; padding: 5px; } QPushButton:hover { background-color: #F8FAFC; color: #3B82F6; border: 1px solid #CBD5E1; } QPushButton:pressed { background-color: #F1F5F9; margin-top: 3px; }")

    def _add_tutorial_bubble(self, text, is_user, image_path=None):
        bubble = QWidget()
        b_layout = QVBoxLayout(bubble)
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 16px; color: #0F172A; font-weight: 500;")
        lbl.setWordWrap(True)
        
        if is_user:
            b_layout.addWidget(lbl, alignment=Qt.AlignmentFlag.AlignRight)
        else:
            b_layout.addWidget(lbl, alignment=Qt.AlignmentFlag.AlignLeft)
            
        if image_path and os.path.exists(image_path):
            img_lbl = QLabel()
            pixmap = QPixmap(image_path).scaled(300, 300, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            
            rounded = QPixmap(pixmap.size())
            rounded.fill(QColor("transparent"))
            painter = QPainter(rounded)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            path = QPainterPath()
            path.addRoundedRect(0, 0, pixmap.width(), pixmap.height(), 12, 12)
            painter.setClipPath(path)
            painter.drawPixmap(0, 0, pixmap)
            painter.end()

            img_lbl.setPixmap(rounded)
            b_layout.addWidget(img_lbl, alignment=Qt.AlignmentFlag.AlignLeft)

        self.tut_content_layout.addWidget(bubble)
        QTimer.singleShot(100, lambda: self.tut_scroll.verticalScrollBar().setValue(self.tut_scroll.verticalScrollBar().maximum()))

    # --- ACTIONS ---
    def set_mode(self, mode):
        if self.active_mode == "spell" and mode != "spell":
            if self.word_buffer.strip():
                self.sentence_parts.append(self.word_buffer + " ")
                self.log_textbox.setText("".join(self.sentence_parts))
                self.word_buffer = ""
                self.lbl_word.setText("Word: —")
                
        if mode != "spell":
            self.lbl_alpha.setText("Detected: —")

        self.active_mode = mode
        self._update_mode_buttons()
        
        if mode == "chatbot":
            self.stacked_widget.setCurrentIndex(2) # Map updated index
        elif mode == "tutorial":
            self.stacked_widget.setCurrentIndex(3) # Map updated index
        else:
            self.stacked_widget.setCurrentIndex(1) # Map updated index

    def action_reset(self):
        self.word_buffer = ""
        self.sentence_parts = []
        self.log_textbox.setText("")
        self.lbl_word.setText("Word: —")
        self.lbl_alpha.setText("Detected: —")
        self.lbl_conf.setText('<span style="color: #0F172A; font-weight: bold;">Confidence:</span> <span style="color: #EF4444; font-weight: bold;">0%</span>')

    def action_toggle_pause(self):
        self.is_paused = not self.is_paused
        self.btn_pause.setText("▶️\nResume" if self.is_paused else "⏸️\nPause")

    def action_backspace(self):
        if len(self.word_buffer) > 0:
            self.word_buffer = self.word_buffer[:-1]
            self.lbl_word.setText(f"Word: {self.word_buffer}")
        elif len(self.sentence_parts) > 0:
            self.sentence_parts.pop()
            self.log_textbox.setText("".join(self.sentence_parts))

    def speak_text(self, text):
        if not text.strip(): return
        def tts_thread():
            engine.say(text)
            engine.runAndWait()
        threading.Thread(target=tts_thread, daemon=True).start()

    def action_speak(self):
        self.speak_text("".join(self.sentence_parts))

    def action_translate(self, language):
        current_text = "".join(self.sentence_parts).strip()
        if not current_text: return

        messages = [
            {"role": "system", "content": f"You are a strict translator. Translate the English text to {language}. Output ONLY the precise translated text."},
            {"role": "user", "content": f"Translate: {current_text}"}
        ]
        
        self.t_thread = GroqTaskThread(messages)
        self.t_thread.result_ready.connect(lambda res: self._apply_translated_text(res, language))
        self.t_thread.start()
        self.active_threads.append(self.t_thread)

    def _apply_translated_text(self, new_text, language):
        self.sentence_parts = [new_text + " "]
        self.log_textbox.setText("".join(self.sentence_parts))
        
        def regional_tts():
            try:
                lang_code = 'hi' if language == 'Hindi' else 'mr' if language == 'Marathi' else 'en'
                tts = gTTS(text=new_text, lang=lang_code)
                filename = f"temp_{int(time.time())}.mp3"
                tts.save(filename)
                pygame.mixer.music.load(filename)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(10)
                pygame.mixer.music.unload()
                os.remove(filename)
            except Exception as e:
                pass
        threading.Thread(target=regional_tts, daemon=True).start()

    def action_enhance(self):
        if self.word_buffer.strip():
            self.sentence_parts.append(self.word_buffer + " ")
            self.word_buffer = ""
            self.lbl_word.setText("Word: —")
            
        current_text = "".join(self.sentence_parts).strip()
        if not current_text: return

        self.btn_enhance.setText("⏳\nWait...")
        self.btn_enhance.setEnabled(False)

        messages = [
            {"role": "system", "content": "You are a strict grammar enhancer. DO NOT add extra details. Keep exact meaning. ONLY correct grammatical errors. Output NOTHING ELSE."},
            {"role": "user", "content": f"Fix grammar: {current_text}"}
        ]
        
        self.e_thread = GroqTaskThread(messages)
        self.e_thread.result_ready.connect(self._apply_enhanced_text)
        self.e_thread.error_occurred.connect(lambda err: self._reset_enhance_btn())
        self.e_thread.start()
        self.active_threads.append(self.e_thread)

    def _apply_enhanced_text(self, new_text):
        self.sentence_parts = [new_text + " "]
        self.log_textbox.setText("".join(self.sentence_parts))
        self._reset_enhance_btn()
        
    def _reset_enhance_btn(self):
        self.btn_enhance.setText("⚡\nEnhance")
        self.btn_enhance.setEnabled(True)

    # --- CHATBOT & TUTORIAL ---
    def action_tutorial_send(self):
        q = self.tut_entry.text().strip().lower()
        if not q: return
        self._add_tutorial_bubble(f"👤 You: {q}", is_user=True)
        self.tut_entry.clear()
        
        if q.startswith("sign "):
            char = q.replace("sign ", "").strip()
            image_path = f"Signs-photos/hand1_{char}_bot_seg_1_cropped.jpg"
            if os.path.exists(image_path):
                self._add_tutorial_bubble(f"🤖 Bot: Here is how you sign '{char.upper()}'!", False, image_path)
            else:
                self._add_tutorial_bubble(f"🤖 Bot: I don't have an image for '{char.upper()}'. Try letters A-Z or numbers 0-9.", False)
        else:
            self._add_tutorial_bubble("🤖 Bot: Please follow the format: 'sign A'", False)

    def action_chatbot_send(self):
        q = self.chat_entry.text().strip()
        if not q: return
        self.chat_display.insertPlainText(f"👤 You: {q}\n")
        self.chat_entry.clear()
        self.btn_chat_send.setEnabled(False)

        messages = [
            {"role": "system", "content": "You are a friendly Chatbot. STRICT RULES: 1. ONLY answer queries about sign language. 2. Use very simple terms and short responses."},
            {"role": "user", "content": q}
        ]
        
        self.c_thread = GroqTaskThread(messages)
        self.c_thread.result_ready.connect(self._cb_receive)
        self.c_thread.error_occurred.connect(lambda e: self._cb_receive(f"Error: {e}"))
        self.c_thread.start()
        self.active_threads.append(self.c_thread)

    def _cb_receive(self, text):
        self.chat_display.insertPlainText(f"\n🤖 Bot: {text}\n\n")
        self.chat_display.verticalScrollBar().setValue(self.chat_display.verticalScrollBar().maximum())
        self.btn_chat_send.setEnabled(True)
        self.speak_text(text)

    def action_chatbot_audio(self):
        self.btn_chat_mic.setText("🎙️ Listening...")
        self.btn_chat_mic.setStyleSheet("QPushButton { background-color: #EF4444; color: white; font-weight: bold; font-size: 15px; border-radius: 12px; padding: 12px 20px; border: none; } QPushButton:hover { background-color: #DC2626; }")
        
        self.listen_thread = AudioListenThread()
        self.listen_thread.text_ready.connect(self._cb_audio_success)
        self.listen_thread.failed.connect(self._cb_audio_fail)
        self.listen_thread.start()
        self.active_threads.append(self.listen_thread)

    def _cb_audio_success(self, text):
        self.chat_entry.setText(text)
        self._cb_audio_fail() 
        self.action_chatbot_send()

    def _cb_audio_fail(self):
        self.btn_chat_mic.setText("🗣️ Speak")
        self.btn_chat_mic.setStyleSheet("QPushButton { background-color: #F59E0B; color: white; font-weight: bold; font-size: 15px; border-radius: 12px; padding: 12px 20px; border: none; } QPushButton:hover { background-color: #D97706; } QPushButton:pressed { background-color: #B45309; margin-top: 2px; }")


    # --- VIDEO PROCESSING LOOP ---
    def process_video_feed(self):
        # Only process camera if we are on the Home screen (Index 1)
        if self.stacked_widget.currentIndex() != 1: 
            return

        ret, frame = self.cap.read()
        if not ret: return
        h, w, ch = frame.shape

        if self.is_paused:
            # Grayscale for paused state
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            if model is not None:
                frame_rgb_mp = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = mp_hands_mesh.process(frame_rgb_mp)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        data_aux, x_, y_ = [], [], []

                        for i in range(len(hand_landmarks.landmark)):
                            x_.append(hand_landmarks.landmark[i].x)
                            y_.append(hand_landmarks.landmark[i].y)

                        for i in range(len(hand_landmarks.landmark)):
                            data_aux.append(hand_landmarks.landmark[i].x - min(x_))
                            data_aux.append(hand_landmarks.landmark[i].y - min(y_))

                        if len(data_aux) < self.expected_features:
                            data_aux.extend([0] * (self.expected_features - len(data_aux)))
                        elif len(data_aux) > self.expected_features:
                            data_aux = data_aux[:self.expected_features]

                        features_array = np.asarray(data_aux)
                        prediction = model.predict([features_array])
                        predicted_character = labels_dict[int(prediction[0])]
                        
                        try:
                            probs = model.predict_proba([features_array])
                            conf = np.max(probs) * 100
                        except:
                            conf = 100.0

                        # Calculate hand bounding box to draw the letter near the hand
                        x_min = int(min(x_) * w)
                        y_min = int(min(y_) * h) - 20 # Offset slightly above the hand
                        
                        # Draw aesthetic text near the hand (RGB: #3B82F6 -> BGR: 246, 130, 59)
                        cv2.putText(frame, predicted_character, (max(0, x_min), max(0, y_min)), 
                                    cv2.FONT_HERSHEY_DUPLEX, 1.5, (246, 130, 59), 3, cv2.LINE_AA)

                        self.stabilization_buffer.append(predicted_character)
                        if len(self.stabilization_buffer) > 30:
                            self.stabilization_buffer.pop(0)

                        if self.stabilization_buffer.count(predicted_character) > 25:
                            current_time = time.time()
                            if current_time - self.last_registered_time > self.registration_delay:
                                self.last_registered_time = current_time 
                                
                                # Dynamic Confidence Colors inside Rich Text
                                if conf < 40:
                                    conf_color = "#EF4444" 
                                elif conf < 70:
                                    conf_color = "#F59E0B" 
                                else:
                                    conf_color = "#10B981" 
                                    
                                self.lbl_conf.setText(f'<span style="color: #0F172A; font-weight: bold;">Confidence:</span> <span style="color: {conf_color}; font-weight: bold;">{conf:.0f}%</span>')
                                
                                if self.active_mode == "phrase":
                                    if predicted_character in shortcuts:
                                        phrase = shortcuts[predicted_character]
                                        self.lbl_word.setText(f"Word: {phrase}") 
                                        self.sentence_parts.append(phrase + " ") 
                                        self.log_textbox.setText("".join(self.sentence_parts))
                                        self.speak_text(phrase)
                                
                                elif self.active_mode == "spell":
                                    if predicted_character not in [' ', '.']:
                                        self.lbl_alpha.setText(f"Detected: {predicted_character}")
                                        self.word_buffer += predicted_character
                                        self.lbl_word.setText(f"Word: {self.word_buffer}")
                                    else:
                                        self.lbl_alpha.setText(f"Detected: {'Space' if predicted_character == ' ' else 'Period'}")
                                        if self.word_buffer.strip():
                                            self.speak_text(self.word_buffer)
                                            self.sentence_parts.append(self.word_buffer + (predicted_character if predicted_character == '.' else " "))
                                            self.log_textbox.setText("".join(self.sentence_parts))
                                        self.word_buffer = ""
                                        self.lbl_word.setText("Word: —")

                        # Draw sleek, modern aesthetic landmarks (White dots, soft gray-blue connections)
                        mp_drawing.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=3), 
                            mp_drawing.DrawingSpec(color=(226, 214, 199), thickness=2, circle_radius=2)   
                        )

        # Center crop frame to absolute square
        min_dim = min(h, w)
        start_x = (w - min_dim) // 2
        start_y = (h - min_dim) // 2
        square_frame = frame[start_y:start_y+min_dim, start_x:start_x+min_dim]
        
        rgb_image = cv2.cvtColor(square_frame, cv2.COLOR_BGR2RGB)
        bytes_per_line = ch * min_dim
        qt_img = QImage(rgb_image.data, min_dim, min_dim, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)

        # Update the custom video display widget, passing the paused state for the overlay
        self.video_display.set_video_pixmap(pixmap, paused=self.is_paused)

    def closeEvent(self, event):
        self.cap.release()
        self.timer.stop()
        super().closeEvent(event)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SignSpeakApp()
    window.show()
    sys.exit(app.exec())
"""PySide6 Neo-Brutalist desktop dashboard for Gesture Vox."""

from __future__ import annotations

import csv
import contextlib
import io
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, QSize, QRect, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QFont, QFontDatabase, QIcon, QImage, QKeySequence, QPixmap, QRegion, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "asl_landmarks.csv"
REPORT_PATH = PROJECT_DIR / "evaluation_results.txt"
ADMIN_CONFIG_PATH = PROJECT_DIR / "admin_config.json"

INK = "#0F172A"
TITLE_INK = "#1E1B4B"
CREAM = "#F4F7FC"
WHITE = "#FFFFFF"
CORAL = "#EF4444"
PURPLE = "#4F46E5"
TEAL = "#0D9488"
YELLOW = "#F59E0B"
BLUE = "#2563EB"
ORANGE = "#F59E0B"
SUBTLE = "#475569"
SAND = "#EEF2FF"
GREEN = "#10B981"
CARD_BORDER = "#CBD5E1"
WELL_BORDER = "#C7D2FE"
HEADER_BORDER = "#6366F1"
LIP_BLUE = "#93C5FD"
LIP_GREEN = "#5EEAD4"
LIP_SKY = "#818CF8"
LIP_ORANGE = "#FDE68A"
LIP_RED = "#FCA5A5"


DEFAULT_FONT_FAMILIES = ["SF Pro Display", "SF Pro Text", "Segoe UI Variable Display", "Segoe UI", "sans-serif"]
FONT_FAMILIES = list(DEFAULT_FONT_FAMILIES)


def _font_family_css() -> str:
    return ", ".join(f'"{family}"' if family != "sans-serif" else family for family in FONT_FAMILIES)


def _build_global_style() -> str:
    return f"""
QWidget {{
    color: {INK};
    font-family: {_font_family_css()};
}}
QMainWindow, QWidget#BaseCanvas {{ background: {CREAM}; }}
QLabel {{ background: transparent; }}
QPushButton {{
    background: #E2E8F0; color: #1E293B; border: 1px solid {CARD_BORDER};
    border-radius: 8px; padding: 6px 12px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px;
}}
QPushButton:hover {{ background: #CBD5E1; border: 2px solid #94A3B8; }}
QPushButton:pressed {{ background: #94A3B8; border: 2px solid #94A3B8; }}
QPushButton:default {{ background: {PURPLE}; color: white; border: 2px solid {PURPLE}; }}
QPushButton:default:hover {{ background: #4338CA; border: 2px solid #818CF8; }}
QPushButton:default:pressed {{ background: #3730A3; }}
QPushButton:disabled {{ color: #94A3B8; background: #E2E8F0; border-color: #CBD5E1; }}
QTextBrowser {{
    background: {SAND}; color: {INK}; border: 1.5px solid {WELL_BORDER};
    border-radius: 16px; padding: 12px; font-weight: 700; selection-background-color: {PURPLE};
}}
QCheckBox {{ font-weight: 700; spacing: 8px; }}
QCheckBox::indicator {{
    width: 20px; height: 20px; background: {WHITE};
    border: 2px solid {CARD_BORDER}; border-radius: 5px;
}}
QCheckBox::indicator:checked {{ background: {TEAL}; border-color: {TEAL}; }}
QScrollBar:vertical {{ background: #E2E8F0; width: 12px; margin: 2px; border: none; border-radius: 6px; }}
QScrollBar::handle:vertical {{ background: #94A3B8; border: none; border-radius: 6px; min-height: 22px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
"""


GLOBAL_STYLE = _build_global_style()


def load_bundled_fonts() -> list[str]:
    """Register bundled fonts and put discovered SF Pro families first."""
    global FONT_FAMILIES, GLOBAL_STYLE
    fonts_dir = PROJECT_DIR / "fonts"
    if not fonts_dir.is_dir():
        return []

    loaded_families: list[str] = []
    font_files = sorted(
        (path for path in fonts_dir.rglob("*") if path.is_file() and path.suffix.casefold() in {".otf", ".ttf"}),
        key=lambda path: str(path).casefold(),
    )
    for font_path in font_files:
        try:
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            if font_id < 0:
                continue
            for family in QFontDatabase.applicationFontFamilies(font_id):
                if family not in loaded_families:
                    loaded_families.append(family)
        except (OSError, RuntimeError):
            continue

    sf_pro_families = [family for family in loaded_families if "sf pro" in family.casefold()]
    sf_pro_families.sort(
        key=lambda family: (0 if "display" in family.casefold() else 1 if "text" in family.casefold() else 2, family.casefold())
    )
    if sf_pro_families:
        sf_pro_keys = {family.casefold() for family in sf_pro_families}
        FONT_FAMILIES = sf_pro_families + [
            family for family in DEFAULT_FONT_FAMILIES if family.casefold() not in sf_pro_keys
        ]
        GLOBAL_STYLE = _build_global_style()
    return loaded_families


def _surface(
    *,
    background: str = WHITE,
    radius: int = 16,
    border_color: str = CARD_BORDER,
) -> QFrame:
    frame = QFrame()
    frame.setObjectName("SurfaceCard")
    frame.setStyleSheet(
        f"QFrame#SurfaceCard {{ background: {background}; border: 1.5px solid {border_color}; "
        f"border-radius: {radius}px; }}"
    )
    return frame


def _label(
    text: str,
    *,
    size: int = 13,
    weight: int = 700,
    color: str = INK,
    letter_spacing: float = 0.0,
) -> QLabel:
    label = QLabel(text)
    font = QFont(FONT_FAMILIES[0], size)
    font.setWeight(QFont.Weight(weight))
    if letter_spacing:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, letter_spacing)
    label.setFont(font)
    label.setStyleSheet(f"color: {color}; background: transparent;")
    return label


class NeoButton(QPushButton):
    """Rounded tactile action button with a color-matched lower lip."""

    def __init__(self, text: str, color: str = WHITE, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._lip_color = {
            PURPLE: LIP_SKY,
            BLUE: LIP_BLUE,
            TEAL: LIP_GREEN,
            ORANGE: LIP_ORANGE,
            CORAL: LIP_RED,
            GREEN: "#6EE7B7",
        }.get(color, CARD_BORDER)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(52)
        self.setStyleSheet(self._style(color, self._lip_color))

    @staticmethod
    def _style(color: str, lip_color: str) -> str:
        states = {
            PURPLE: ("#4338CA", "#3730A3", "#818CF8"),
            TEAL: ("#0F766E", "#115E59", "#5EEAD4"),
            BLUE: ("#1D4ED8", "#1E40AF", "#93C5FD"),
            ORANGE: ("#D97706", "#B45309", "#FDE68A"),
            CORAL: ("#DC2626", "#B91C1C", "#FCA5A5"),
            GREEN: ("#059669", "#047857", "#6EE7B7"),
            WHITE: ("#CBD5E1", "#94A3B8", "#94A3B8"),
        }
        hover, pressed, hover_border = states.get(color, ("#CBD5E1", "#94A3B8", "#94A3B8"))
        text_color = "#1E293B" if color == WHITE else "white"
        border_color = CARD_BORDER if color == WHITE else TITLE_INK
        return f"""
        QPushButton {{
            background: {color}; color: {text_color}; border: 2px solid {border_color};
            border-bottom: 4px solid {lip_color};
            border-radius: 16px; padding: 9px 14px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px;
        }}
        QPushButton:hover {{ background: {hover}; border: 2px solid {hover_border}; }}
        QPushButton:pressed {{ background: {pressed}; border: 2px solid {hover_border}; border-bottom-width: 2px; padding-top: 12px; }}
        QPushButton:disabled {{ color: #94A3B8; background: #E2E8F0; border-color: #CBD5E1; }}
        """


class SwitchPill(QToolButton):
    """Compact QSS toggle with a clear ON/OFF state."""

    def __init__(self, text: str, checked: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.caption = text
        self.setCheckable(True)
        self.setChecked(checked)
        self.setAccessibleName(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(0, 42)
        self.setFixedHeight(42)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            f"QToolButton {{ background: #E2E8F0; color: #1E293B; border: 2px solid #94A3B8; "
            f"border-radius: 21px; padding: 4px 8px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px; }}"
            f"QToolButton:checked {{ background: {TEAL}; color: white; border: 2px solid {TEAL}; }}"
            "QToolButton:hover { background: #CBD5E1; border: 2px solid #94A3B8; }"
            f"QToolButton:checked:hover {{ background: #0F766E; border: 2px solid #5EEAD4; }}"
            "QToolButton:pressed { background: #94A3B8; }"
            "QToolButton:checked:pressed { background: #115E59; }"
        )
        self.toggled.connect(self._refresh_text)
        self._refresh_text()

    def _refresh_text(self, _checked: bool = False) -> None:
        self.setText(f"{self.caption}    {'ON' if self.isChecked() else 'OFF'}")


class LockProgress(QProgressBar):
    """Indigo-to-cyan letter lock-in bar rendered with Qt stylesheets."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setRange(0, 100)
        self.setTextVisible(False)
        self.setMinimumHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QProgressBar { background: #E2E8F0; border: 1px solid #CBD5E1; border-radius: 12px; padding: 2px; }"
            "QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
            "stop:0 #4F46E5, stop:1 #06B6D4); border: none; border-radius: 8px; }"
        )

    def setValue(self, value: int) -> None:
        super().setValue(max(0, min(100, int(value))))


class _TrainingOutput(io.TextIOBase):
    def __init__(self, signal: Signal) -> None:
        super().__init__()
        self.signal = signal

    def write(self, text: str) -> int:
        if text:
            self.signal.emit(text)
        return len(text)

    def flush(self) -> None:
        return None


class TrainingWorker(QThread):
    """Run the standalone model trainer without blocking the Qt event loop."""

    output_ready = Signal(str)
    completed = Signal(int, str)

    def run(self) -> None:
        from train_model import main as train_main

        result = 1
        error_text = ""
        stream = _TrainingOutput(self.output_ready)
        try:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                result = int(train_main())
        except Exception as error:
            error_text = str(error)
            self.output_ready.emit(f"Training failed: {error}\n")
        self.completed.emit(result, error_text)


class GestureVoxWindow(QMainWindow):
    def __init__(self, worker_class: type, speech_worker_class: type, *, start_workers: bool, smoke_mode: str | None = None, logo_path: str | None = None) -> None:
        super().__init__()
        self.worker_class = worker_class
        self.speech_worker_class = speech_worker_class
        self.logo_path = logo_path
        self.logo_pixmap = QPixmap(logo_path) if logo_path else QPixmap()
        if self.logo_pixmap.isNull():
            self.logo_path = None
        else:
            self.setWindowIcon(QIcon(logo_path))
        self.workers_enabled = start_workers
        self.smoke_mode = smoke_mode
        self.role: str | None = None
        self.speaker = None
        self.worker = None
        self.latest_image: QPixmap | None = None
        self.latest_state: dict[str, Any] = {}
        self.trainer_worker: TrainingWorker | None = None
        self.close_after_training = False
        self.training_output = ""
        self.collector_letter: str | None = None
        self.dataset_revision = 0
        self.sample_count_labels: dict[str, QLabel] = {}
        self.letter_buttons: dict[str, NeoButton] = {}
        self.status_dots: dict[str, QLabel] = {}
        self._transient_status = ""
        self._transient_status_until = 0.0

        self.setObjectName("GestureVoxMainWindow")
        self.setWindowTitle("Gesture Vox - ASL Translator")
        self.setMinimumSize(QSize(1080, 700))
        self.resize(1320, 820)
        self.setStyleSheet(GLOBAL_STYLE)
        self._build_shell()
        self._build_live_page()
        self._build_collector_page()
        self._build_metrics_page()
        self._build_settings_page()
        self._connect_controls()
        self._install_shortcuts()
        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_metrics()
        self._load_admin_password()
        if smoke_mode in ("user", "admin"):
            self._activate_role(smoke_mode)
        elif not start_workers:
            self._set_startup_state()

    def _build_shell(self) -> None:
        canvas = QWidget()
        canvas.setObjectName("BaseCanvas")
        canvas_layout = QVBoxLayout(canvas)
        canvas_layout.setContentsMargins(16, 14, 16, 16)

        shell = QFrame()
        shell.setObjectName("OuterShell")
        shell.setStyleSheet(
            f"QFrame#OuterShell {{ background: {CREAM}; border: none; border-radius: 24px; }}"
        )
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(9, 8, 9, 10)

        inner = QFrame()
        inner.setObjectName("InnerCard")
        inner.setStyleSheet(f"QFrame#InnerCard {{ background: {CREAM}; border: none; border-radius: 20px; }}")
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(18, 12, 18, 18)
        inner_layout.setSpacing(10)
        inner_layout.addWidget(self._build_header())
        self.content_stack = QStackedWidget()
        self.role_page = self._build_role_selector()
        self.content_stack.addWidget(self.role_page)
        self.pages = QTabWidget()
        self.pages.setDocumentMode(True)
        self.pages.setTabBarAutoHide(False)
        self.pages.setStyleSheet(
            f"QTabWidget::pane {{ border: 1px solid {CARD_BORDER}; border-radius: 16px; background: {CREAM}; }}"
            "QTabBar::tab { background: #E2E8F0; color: #1E293B; border: 1px solid #CBD5E1; "
            "border-radius: 14px; padding: 9px 18px; margin: 3px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px; }"
            "QTabBar::tab:hover { background: #CBD5E1; border: 2px solid #94A3B8; }"
            f"QTabBar::tab:selected {{ background: {PURPLE}; color: white; border: 2px solid {PURPLE}; }}"
            "QTabBar::tab:selected:hover { background: #4338CA; border: 2px solid #818CF8; }"
            "QTabBar::tab:selected:pressed { background: #3730A3; }"
        )
        self.pages.tabBar().setCursor(Qt.CursorShape.PointingHandCursor)
        self.content_stack.addWidget(self.pages)
        inner_layout.addWidget(self.content_stack, 1)
        shell_layout.addWidget(inner)
        canvas_layout.addWidget(shell)
        self.setCentralWidget(canvas)

    def _build_role_selector(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(8, 18, 8, 18)
        root.addStretch(1)
        card = _surface(background=WHITE)
        card.setMaximumWidth(720)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(42, 36, 42, 38)
        card_layout.setSpacing(15)
        card_layout.addWidget(self._logo_label(84, "RoleSelectorLogo"), 0, Qt.AlignmentFlag.AlignHCenter)
        title = _label("WELCOME TO GESTURE VOX", size=25, weight=900)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(title)
        subtitle = _label("Choose a mode to get started", size=13, weight=600, color=SUBTLE)
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(subtitle)
        card_layout.addSpacing(10)
        self.user_mode_button = NeoButton("USER MODE  ·  START TRANSLATING", TEAL)
        self.user_mode_button.setFixedHeight(74)
        self.admin_mode_button = NeoButton("ADMIN MODE  ·  DASHBOARD", PURPLE)
        self.admin_mode_button.setFixedHeight(74)
        self.user_mode_button.clicked.connect(lambda: self._activate_role("user"))
        self.admin_mode_button.clicked.connect(self._request_admin_login)
        card_layout.addWidget(self.user_mode_button)
        card_layout.addWidget(self.admin_mode_button)
        root.addWidget(card, 0, Qt.AlignmentFlag.AlignHCenter)
        root.addStretch(1)
        return page

    def _logo_label(self, size: int, object_name: str) -> QLabel:
        label = QLabel()
        label.setObjectName(object_name)
        label.setFixedSize(size, size)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            f"QLabel#{object_name} {{ background: {WHITE}; color: {TITLE_INK}; border: 2px solid {HEADER_BORDER}; "
            f"border-radius: {size // 2}px; font-size: {max(12, size // 3)}px; font-weight: 900; }}"
        )
        label.setMask(QRegion(QRect(0, 0, size, size), QRegion.RegionType.Ellipse))
        if not self.logo_pixmap.isNull():
            pixmap = self.logo_pixmap.scaled(
                size,
                size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            label.setPixmap(pixmap)
        else:
            label.setText("GV")
        return label

    def _load_admin_password(self) -> str:
        default = "admin123"
        try:
            if ADMIN_CONFIG_PATH.is_file():
                value = json.loads(ADMIN_CONFIG_PATH.read_text(encoding="utf-8"))
                password = value.get("password") if isinstance(value, dict) else None
                return str(password) if isinstance(password, str) and password else default
            ADMIN_CONFIG_PATH.write_text(json.dumps({"password": default}, indent=2) + "\n", encoding="utf-8")
        except (OSError, json.JSONDecodeError) as error:
            self._show_message_box(QMessageBox.Icon.Warning, "Admin settings", f"Could not read admin_config.json: {error}")
        return default

    def _request_admin_login(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Admin sign in")
        dialog.setMinimumWidth(380)
        dialog.setStyleSheet(GLOBAL_STYLE)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        layout.addWidget(_label("ADMIN SIGN IN", size=18, weight=700, color=TITLE_INK, letter_spacing=0.3))
        layout.addWidget(_label("Enter the Admin PIN / Password:", size=12, weight=700, color=SUBTLE))
        password_input = QLineEdit(dialog)
        password_input.setEchoMode(QLineEdit.EchoMode.Password)
        password_input.setPlaceholderText("Admin PIN / Password")
        password_input.setMinimumHeight(44)
        password_input.setStyleSheet(
            f"QLineEdit {{ background: {SAND}; color: {INK}; border: 1.5px solid {WELL_BORDER}; "
            "border-radius: 10px; padding: 8px 12px; }"
        )
        layout.addWidget(password_input)
        actions = QHBoxLayout()
        cancel_button = NeoButton("CANCEL", WHITE, dialog)
        sign_in_button = NeoButton("SIGN IN", PURPLE, dialog)
        sign_in_button.setDefault(True)
        cancel_button.clicked.connect(dialog.reject)
        sign_in_button.clicked.connect(dialog.accept)
        actions.addWidget(cancel_button)
        actions.addWidget(sign_in_button)
        layout.addLayout(actions)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if password_input.text() == self._load_admin_password():
            self._activate_role("admin")
        else:
            self._show_message_box(QMessageBox.Icon.Warning, "Sign in failed", "That Admin PIN / Password is not correct.")

    def _ensure_workers_started(self) -> None:
        if self.worker is not None or not self.workers_enabled:
            return
        self.speaker = self.speech_worker_class()
        self.worker = self.worker_class(self.speaker)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.state_updated.connect(self._on_state)
        self.worker.start()
        self.worker.send("speech_rate", 175)

    def _activate_role(self, role: str) -> None:
        if role not in ("user", "admin"):
            return
        self.role = role
        self.content_stack.setCurrentWidget(self.pages)
        self.pages.tabBar().setVisible(role == "admin")
        self.pages.setCurrentIndex(0)
        self.role_badge.setText("USER MODE" if role == "user" else "ADMIN MODE")
        self.role_badge.setStyleSheet(
            f"background: {TEAL if role == 'user' else PURPLE}; color: white; "
            f"border: 2px solid {TITLE_INK}; "
            "border-radius: 18px; padding: 10px 16px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px;"
        )
        self.role_switch_button.setText("LOCK ADMIN" if role == "admin" else "SWITCH ROLE")
        self.admin_controls_panel.setVisible(role == "admin")
        if role == "user":
            self.collector_letter = None
        self._ensure_workers_started()
        self._send("mode", "live")

    def _switch_role(self) -> None:
        if self.role == "admin":
            self._activate_role("user")
        else:
            self.content_stack.setCurrentWidget(self.role_page)

    def _save_admin_password(self) -> None:
        password = self.admin_password_input.text()
        if not password:
            self._show_message_box(QMessageBox.Icon.Warning, "Admin settings", "Enter a non-empty password.")
            return
        try:
            ADMIN_CONFIG_PATH.write_text(json.dumps({"password": password}, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            self._show_message_box(QMessageBox.Icon.Warning, "Admin settings", f"Could not save admin_config.json: {error}")
            return
        self.admin_password_input.clear()
        self.settings_status.setText("Admin password saved to admin_config.json.")

    def _build_header(self) -> QWidget:
        header = QWidget()
        header.setFixedHeight(68)
        row = QGridLayout(header)
        row.setContentsMargins(8, 0, 8, 0)
        row.setColumnStretch(0, 1)
        row.setColumnStretch(2, 1)
        self.role_badge = _label("CHOOSE MODE", size=13, weight=700, letter_spacing=0.3)
        self.role_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.role_badge.setStyleSheet(
            f"background: {WHITE}; color: {TITLE_INK}; border: 2px solid {CARD_BORDER}; "
            "border-radius: 18px; padding: 10px 16px;"
        )
        row.addWidget(self.role_badge, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        title_tab = QFrame()
        title_tab.setObjectName("HeaderTitleTab")
        title_tab.setFixedSize(350, 56)
        title_tab.setStyleSheet(
            f"QFrame#HeaderTitleTab {{ background: {WHITE}; color: {TITLE_INK}; border: 2px solid {HEADER_BORDER}; "
            "border-radius: 28px; }"
        )
        title_layout = QHBoxLayout(title_tab)
        title_layout.setContentsMargins(7, 3, 12, 5)
        title_layout.setSpacing(8)
        title_layout.addWidget(self._logo_label(40, "HeaderLogo"))
        title = QLabel("GESTURE VOX")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"color: {TITLE_INK}; font-size: 22px; font-weight: 800; letter-spacing: -0.5px; background: transparent;"
        )
        title_layout.addWidget(title, 1)
        row.addWidget(title_tab, 0, 1, Qt.AlignmentFlag.AlignCenter)

        right_controls = QWidget()
        right_row = QHBoxLayout(right_controls)
        right_row.setContentsMargins(0, 0, 0, 0)
        right_row.setSpacing(8)
        self.role_switch_button = NeoButton("SWITCH ROLE", BLUE)
        self.role_switch_button.setMinimumHeight(44)
        self.role_switch_button.clicked.connect(self._switch_role)
        right_row.addWidget(self.role_switch_button)

        self.exit_button = QPushButton("X")
        self.exit_button.setFixedSize(48, 48)
        self.exit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.exit_button.setToolTip("Exit Gesture Vox")
        self.exit_button.setStyleSheet(
            f"QPushButton {{ background: {CORAL}; color: white; border: 2px solid {TITLE_INK}; "
            "border-radius: 24px; "
            "font-size: 13px; font-weight: 700; letter-spacing: 0.3px; }"
            "QPushButton:hover { background: #DC2626; border: 2px solid #FCA5A5; }"
            "QPushButton:pressed { background: #B91C1C; border: 2px solid #FCA5A5; padding-top: 3px; }"
        )
        self.exit_button.clicked.connect(self.close)
        right_row.addWidget(self.exit_button)
        row.addWidget(right_controls, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return header

    def _build_live_page(self) -> None:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(18)

        # Left zone: one live camera, detected sign, and the lock-in meter.
        camera_zone = _surface(background=WHITE)
        camera_layout = QVBoxLayout(camera_zone)
        camera_layout.setContentsMargins(20, 18, 20, 20)
        camera_layout.setSpacing(14)
        camera_heading = QHBoxLayout()
        camera_heading.addWidget(_label("LIVE CAMERA", size=13, weight=700, letter_spacing=0.3))
        camera_heading.addStretch(1)
        self.camera_status = _label("CONNECTING", size=10, weight=900, color=SUBTLE)
        camera_heading.addWidget(self.camera_status)
        camera_layout.addLayout(camera_heading)

        video_frame = _surface(background="#EEF2FF")
        video_layout = QVBoxLayout(video_frame)
        video_layout.setContentsMargins(5, 5, 5, 5)
        self.live_video = self._make_video_label("Connecting to webcam...")
        self.live_video.setMinimumSize(460, 300)
        video_layout.addWidget(self.live_video, 1)
        camera_layout.addWidget(video_frame, 1)

        detection = QHBoxLayout()
        detection.setSpacing(16)
        self.detected_letter = _label("?", size=32, weight=800)
        self.detected_letter.setFixedSize(92, 92)
        self.detected_letter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detected_letter.setStyleSheet(
            f"background: {SAND}; color: {INK}; border: 2px solid {WELL_BORDER}; border-radius: 46px;"
        )
        self.detected_letter_normal_style = self.detected_letter.styleSheet()
        detection.addWidget(self.detected_letter)
        meter_column = QVBoxLayout()
        meter_column.setSpacing(4)
        meter_column.addWidget(_label("DETECTED SIGN", size=13, weight=700, color=SUBTLE, letter_spacing=0.3))
        self.hold_caption = _label("LETTER LOCK-IN  |  1.0s", size=13, weight=700, letter_spacing=0.3)
        meter_column.addWidget(self.hold_caption)
        self.hold_bar = LockProgress()
        meter_column.addWidget(self.hold_bar)
        detection.addLayout(meter_column, 1)
        camera_layout.addLayout(detection)
        layout.addWidget(camera_zone, 6)

        # Right zone: the two translation boxes, two simple switches, and three actions.
        translation_zone = _surface(background=WHITE)
        zone_layout = QVBoxLayout(translation_zone)
        zone_layout.setContentsMargins(8, 8, 8, 8)
        zone_layout.setSpacing(0)
        self.translation_scroll = QScrollArea()
        self.translation_scroll.setWidgetResizable(True)
        self.translation_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.translation_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.translation_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.translation_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            f"QScrollBar:vertical {{ background: transparent; width: 8px; margin: 3px; }}"
            f"QScrollBar::handle:vertical {{ background: {BLUE}; border: none; border-radius: 4px; min-height: 24px; }}"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
        )
        translation_content = QWidget()
        translation_content.setStyleSheet("background: transparent;")
        right_layout = QVBoxLayout(translation_content)
        right_layout.setContentsMargins(14, 12, 14, 14)
        right_layout.setSpacing(12)
        right_layout.addWidget(_label("YOUR TRANSLATION", size=13, weight=700, letter_spacing=0.3))

        word_card = _surface(background=SAND, border_color=WELL_BORDER)
        self.current_word_card = word_card
        word_layout = QVBoxLayout(word_card)
        word_card.setMinimumHeight(68)
        word_layout.setContentsMargins(14, 10, 14, 10)
        word_layout.setSpacing(4)
        self.current_word_heading = _label("CURRENT WORD", size=13, weight=700, color=SUBTLE, letter_spacing=0.3)
        self.current_word_heading.setWordWrap(True)
        self.current_word_heading.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        word_layout.addWidget(self.current_word_heading)
        self.current_word_value = _label("Show a sign to begin", size=18, weight=700, letter_spacing=0.2)
        self.current_word_value.setWordWrap(True)
        self.current_word_value.setMinimumHeight(32)
        self.current_word_value.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        word_layout.addWidget(self.current_word_value)
        right_layout.addWidget(word_card)

        sentence_card = _surface(background=SAND, border_color=WELL_BORDER)
        self.sentence_card = sentence_card
        sentence_card.setMinimumHeight(92)
        sentence_card.setMaximumHeight(132)
        sentence_layout = QVBoxLayout(sentence_card)
        sentence_layout.setContentsMargins(14, 10, 14, 10)
        sentence_layout.setSpacing(4)
        self.sentence_heading = _label("CONSTRUCTED SENTENCE", size=13, weight=700, color=SUBTLE, letter_spacing=0.3)
        self.sentence_heading.setWordWrap(True)
        self.sentence_heading.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        sentence_layout.addWidget(self.sentence_heading)
        self.sentence_view = QTextBrowser()
        self.sentence_view.setFrameShape(QFrame.Shape.NoFrame)
        self.sentence_view.setPlaceholderText("Completed words appear here")
        self.sentence_view.setMinimumHeight(58)
        self.sentence_view.setMaximumHeight(74)
        self.sentence_view.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.sentence_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        self.sentence_view.setStyleSheet(
            f"QTextBrowser {{ background: {SAND}; color: {INK}; border: 1.5px solid {WELL_BORDER}; "
            "border-radius: 12px; padding: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }"
        )
        sentence_layout.addWidget(self.sentence_view)
        right_layout.addWidget(sentence_card, 1)

        toggles = QGridLayout()
        toggles.setHorizontalSpacing(10)
        toggles.setVerticalSpacing(10)
        self.auto_speak_toggle = SwitchPill("AUTO-SPEAK", True)
        self.spell_toggle = SwitchPill("SPELLCHECK", True)
        self.skeleton_toggle = SwitchPill("HAND SKELETON", True)
        toggles.addWidget(self.auto_speak_toggle, 0, 0)
        toggles.addWidget(self.spell_toggle, 0, 1)
        toggles.addWidget(self.skeleton_toggle, 1, 0, 1, 2)
        toggles.setColumnStretch(0, 1)
        toggles.setColumnStretch(1, 1)
        right_layout.addLayout(toggles)

        self.speak_sentence_button = NeoButton("SPEAK SENTENCE", PURPLE)
        self.speak_sentence_button.setFixedHeight(48)
        self.undo_button = NeoButton("↺  UNDO", ORANGE)
        self.undo_button.setFixedSize(104, 48)
        self.undo_button.setToolTip("Undo last letter")
        self.clear_button = NeoButton("CLEAR", GREEN)
        self.clear_button.setFixedHeight(48)
        actions_row = QHBoxLayout()
        actions_row.setSpacing(10)
        actions_row.addWidget(self.undo_button, 0)
        actions_row.addWidget(self.clear_button, 1)
        right_layout.addWidget(self.speak_sentence_button)
        right_layout.addLayout(actions_row)
        self.admin_controls_panel = self._build_admin_controls()
        self.admin_controls_panel.hide()
        right_layout.addWidget(self.admin_controls_panel)
        self.status_line = _label("Show one hand to spell a letter", size=10, weight=700, color=SUBTLE)
        self.status_line.setWordWrap(True)
        right_layout.addWidget(self.status_line)
        self.translation_scroll.setWidget(translation_content)
        zone_layout.addWidget(self.translation_scroll, 1)
        layout.addWidget(translation_zone, 5)
        self.pages.addTab(page, "Live Translator")

    def _build_admin_controls(self) -> QFrame:
        panel = _surface(background=WHITE)
        panel.setMinimumHeight(125)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        self.telemetry_label = _label("CONFIDENCE  —   |   FPS  —", size=10, weight=900, color=BLUE)
        self.telemetry_label.setWordWrap(True)
        self.telemetry_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        layout.addWidget(self.telemetry_label)

        hold_row, self.hold_slider, self.hold_value = self._slider_row("Letter hold", 50, 200, 100, "s", 100)
        pause_row, self.pause_slider, self.pause_value = self._slider_row("Word pause", 100, 300, 180, "s", 100)
        speech_row, self.speech_slider, self.speech_value = self._slider_row("Speech rate", 80, 220, 175, " WPM", 1)
        for row, slider, value_label, factor, suffix, command in (
            (hold_row, self.hold_slider, self.hold_value, 100, "s", "letter_hold"),
            (pause_row, self.pause_slider, self.pause_value, 100, "s", "word_pause"),
            (speech_row, self.speech_slider, self.speech_value, 1, " WPM", "speech_rate"),
        ):
            slider.valueChanged.connect(
                lambda value, label=value_label, scale=factor, unit=suffix, cmd=command:
                self._on_admin_slider(cmd, value, label, scale, unit)
            )
            layout.addWidget(row)
        return panel

    def _slider_row(self, title: str, minimum: int, maximum: int, value: int, suffix: str, scale: int) -> tuple[QWidget, QSlider, QLabel]:
        row = QWidget()
        row.setMinimumHeight(28)
        row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)
        title_label = _label(title, size=9, weight=800)
        title_label.setMinimumWidth(85)
        title_label.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.MinimumExpanding)
        row_layout.addWidget(title_label)
        slider = QSlider(Qt.Orientation.Horizontal, row)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.setMinimumHeight(24)
        slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        slider.setStyleSheet(
            f"QSlider::groove:horizontal {{ height: 5px; background: {SAND}; border-radius: 2px; }}"
            f"QSlider::sub-page:horizontal {{ background: {BLUE}; border-radius: 2px; }}"
            f"QSlider::handle:horizontal {{ background: {TEAL}; border: 2px solid {INK}; width: 13px; "
            "margin: -6px 0; border-radius: 7px; }}"
        )
        row_layout.addWidget(slider, 1)
        shown = f"{value / scale:.1f}{suffix}" if scale == 100 else f"{value}{suffix}"
        label = _label(shown, size=9, weight=900, color=BLUE)
        label.setMinimumWidth(54)
        label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        label.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.MinimumExpanding)
        row_layout.addWidget(label)
        return row, slider, label

    def _on_admin_slider(self, command: str, value: int, label: QLabel, scale: int, suffix: str) -> None:
        label.setText(f"{value / scale:.1f}{suffix}" if scale == 100 else f"{value}{suffix}")
        if self.role == "admin":
            self._send(command, value / scale if scale == 100 else value)

    def _build_collector_page(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(8, 10, 8, 8)
        root.setSpacing(10)
        heading = QHBoxLayout()
        heading.addWidget(_label("DATA COLLECTOR", size=13, weight=700, letter_spacing=0.3))
        heading.addWidget(_label("Record normalized 21-point samples for letters A–Z", size=12, weight=600, color=SUBTLE))
        heading.addStretch(1)
        self.collector_status = _label("Select a letter to begin", size=13, weight=700, letter_spacing=0.3)
        self.collector_status.setStyleSheet(
            f"background: {TEAL}; color: white; border: 2px solid #5EEAD4; border-radius: 10px; padding: 7px 10px;"
        )
        heading.addWidget(self.collector_status)
        root.addLayout(heading)

        columns = QHBoxLayout()
        columns.setSpacing(15)
        preview_card = _surface(background=WHITE)
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(11, 11, 11, 11)
        preview_layout.addWidget(_label("CAMERA PREVIEW", size=13, weight=700, letter_spacing=0.3))
        self.collector_video = self._make_video_label("Choose a letter, then show your hand")
        preview_layout.addWidget(self.collector_video, 1)
        self.collector_instruction = _label("One sample is recorded about every 0.12 seconds while a letter is selected.", size=11, weight=700, color=SUBTLE)
        self.collector_instruction.setWordWrap(True)
        preview_layout.addWidget(self.collector_instruction)
        columns.addWidget(preview_card, 5)

        grid_card = _surface(background=WHITE)
        grid_layout = QVBoxLayout(grid_card)
        grid_layout.setContentsMargins(12, 11, 12, 12)
        grid_layout.setSpacing(7)
        grid_layout.addWidget(_label("CHOOSE A SIGN", size=13, weight=700, letter_spacing=0.3))
        grid_layout.addWidget(_label("Tap the same letter again to pause recording.", size=10, weight=600, color=SUBTLE))
        letter_grid = QGridLayout()
        letter_grid.setHorizontalSpacing(9)
        letter_grid.setVerticalSpacing(7)
        for index, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            tile = QWidget()
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(2, 2, 4, 4)
            tile_layout.setSpacing(1)
            button = NeoButton(letter, WHITE)
            button.setFixedSize(62, 40)
            button.setCheckable(True)
            count = _label("0", size=9, weight=800, color=SUBTLE)
            count.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tile_layout.addWidget(button, 0, Qt.AlignmentFlag.AlignCenter)
            tile_layout.addWidget(count)
            row, col = divmod(index, 7)
            letter_grid.addWidget(tile, row, col)
            self.letter_buttons[letter] = button
            self.sample_count_labels[letter] = count
            button.clicked.connect(lambda checked=False, value=letter: self._toggle_collector_letter(value))
        grid_layout.addLayout(letter_grid)
        self.collector_total = _label("Dataset: 0 total  •  Session: 0", size=11, weight=700)
        grid_layout.addWidget(self.collector_total)
        self.dataset_warning = _label("", size=10, weight=700, color=CORAL)
        self.dataset_warning.setWordWrap(True)
        grid_layout.addWidget(self.dataset_warning)
        self.reset_dataset_button = NeoButton("RESET DATASET", ORANGE)
        self.reset_dataset_button.setFixedHeight(42)
        self.reset_dataset_button.clicked.connect(self._confirm_reset_dataset)
        self.delete_letter_button = NeoButton("DELETE LETTER DATA", CORAL)
        self.delete_letter_button.setFixedHeight(42)
        self.delete_letter_button.clicked.connect(self._confirm_delete_letter_data)
        collector_controls = QHBoxLayout()
        collector_controls.setSpacing(8)
        collector_controls.addWidget(self.reset_dataset_button, 1)
        collector_controls.addWidget(self.delete_letter_button, 1)
        grid_layout.addLayout(collector_controls)
        columns.addWidget(grid_card, 6)
        root.addLayout(columns, 1)
        self.pages.addTab(page, "Dataset Collector")

    def _build_metrics_page(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(8, 10, 8, 8)
        root.setSpacing(12)
        title_row = QHBoxLayout()
        title_row.addWidget(_label("MODEL METRICS", size=13, weight=700, letter_spacing=0.3))
        title_row.addWidget(_label("Evaluation from the most recent 80/20 training split", size=11, weight=600, color=SUBTLE))
        title_row.addStretch(1)
        self.retrain_button = NeoButton("TRAIN / RETRAIN MODEL", TEAL)
        title_row.addWidget(self.retrain_button)
        root.addLayout(title_row)

        summary = QHBoxLayout()
        summary.setSpacing(12)
        self.accuracy_card, self.accuracy_value = self._metric_card("TEST ACCURACY", "—", PURPLE)
        self.samples_card, self.samples_value = self._metric_card("DATASET SAMPLES", "0", TEAL)
        self.classes_card, self.classes_value = self._metric_card("LETTERS COLLECTED", "0 / 26", YELLOW)
        summary.addWidget(self.accuracy_card, 1)
        summary.addWidget(self.samples_card, 1)
        summary.addWidget(self.classes_card, 1)
        root.addLayout(summary)

        panels = QHBoxLayout()
        panels.setSpacing(14)
        counts_card = _surface(background=WHITE)
        counts_layout = QVBoxLayout(counts_card)
        counts_layout.setContentsMargins(12, 11, 12, 12)
        counts_layout.addWidget(_label("CLASS COUNTS", size=13, weight=700, letter_spacing=0.3))
        self.metrics_counts = QTextBrowser()
        self.metrics_counts.setMinimumWidth(240)
        self.metrics_counts.setPlaceholderText("Collect samples to see class counts.")
        counts_layout.addWidget(self.metrics_counts, 1)
        panels.addWidget(counts_card, 1)

        report_card = _surface(background=WHITE)
        report_layout = QVBoxLayout(report_card)
        report_layout.setContentsMargins(12, 11, 12, 12)
        header = _label("EVALUATION REPORT", size=13, weight=700, letter_spacing=0.3)
        header.setStyleSheet(
            f"background: {SAND}; color: {INK}; border: 1.5px solid {WELL_BORDER}; border-radius: 7px; padding: 7px;"
        )
        report_layout.addWidget(header)
        self.metrics_report = QTextBrowser()
        self.metrics_report.setStyleSheet(
            f"QTextBrowser {{ background: {SAND}; color: {INK}; border: 1.5px solid {WELL_BORDER}; "
            'border-radius: 16px; padding: 12px; font-family: "SF Mono", "Cascadia Code", "Consolas", monospace; '
            "font-size: 13px; font-weight: 600; }"
        )
        self.metrics_report.setPlaceholderText("Train a model to generate evaluation_results.txt.")
        report_layout.addWidget(self.metrics_report, 1)
        panels.addWidget(report_card, 3)
        root.addLayout(panels, 1)
        self.training_status = _label("Collect data for at least two letters, then retrain.", size=11, weight=700, color=SUBTLE)
        root.addWidget(self.training_status)
        self.pages.addTab(page, "Model Trainer")

    def _build_settings_page(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(12, 16, 12, 12)
        root.setSpacing(12)
        root.addWidget(_label("ADMIN SETTINGS", size=13, weight=700, letter_spacing=0.3))
        card = _surface(background=WHITE)
        card.setMaximumWidth(650)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(22, 20, 22, 22)
        layout.setSpacing(10)
        layout.addWidget(_label("Change Admin PIN / Password", size=13, weight=700, letter_spacing=0.3))
        self.admin_password_input = QLineEdit()
        self.admin_password_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.admin_password_input.setPlaceholderText("New password")
        self.admin_password_input.setMinimumHeight(46)
        self.admin_password_input.setStyleSheet(
            f"QLineEdit {{ background: {SAND}; color: {INK}; border: 1.5px solid {WELL_BORDER}; border-radius: 12px; padding: 8px 12px; }}"
        )
        layout.addWidget(self.admin_password_input)
        self.save_password_button = NeoButton("SAVE ADMIN PASSWORD", BLUE)
        self.save_password_button.clicked.connect(self._save_admin_password)
        layout.addWidget(self.save_password_button)
        self.settings_status = _label("", size=11, weight=700, color=SUBTLE)
        layout.addWidget(self.settings_status)
        root.addWidget(card, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        root.addStretch(1)
        self.pages.addTab(page, "Admin Settings")

    def _metric_card(self, title: str, value: str, color: str) -> tuple[QFrame, QLabel]:
        card = _surface(background=WHITE)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(13, 10, 13, 10)
        layout.addWidget(_label(title, size=10, weight=900, color=SUBTLE))
        value_color = {PURPLE: "#4338CA", TEAL: "#0F766E", YELLOW: "#B45309"}.get(color, TITLE_INK)
        value_label = _label(value, size=27, weight=700, color=value_color)
        layout.addWidget(value_label)
        return card, value_label

    def _make_video_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(350, 240)
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        label.setStyleSheet(
            f"background: {SAND}; border: 1.5px solid {WELL_BORDER}; border-radius: 16px; "
            f"color: {SUBTLE}; font-size: 16px; font-weight: 800;"
        )
        return label

    def _connect_controls(self) -> None:
        self.speak_sentence_button.clicked.connect(self._on_speak_sentence_clicked)
        self.undo_button.clicked.connect(lambda: self._send("undo"))
        self.clear_button.clicked.connect(lambda: self._send("clear"))
        self.auto_speak_toggle.toggled.connect(lambda checked: self._send("auto_speak", checked))
        self.spell_toggle.toggled.connect(lambda checked: self._send("auto_spellcheck", checked))
        self.skeleton_toggle.toggled.connect(lambda checked: self._send("show_skeleton", checked))
        self.retrain_button.clicked.connect(self._start_training)
        self.pages.currentChanged.connect(self._on_tab_changed)

    def _install_shortcuts(self) -> None:
        shortcuts = (
            ("Backspace", "undo"),
            ("Space", "finish_word"),
            ("Return", "speak_sentence"),
            ("Enter", "speak_sentence"),
            ("Escape", "close"),
        )
        for key, command in shortcuts:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
            if command == "close":
                shortcut.activated.connect(self.close)
            else:
                shortcut.activated.connect(lambda value=command: self._send(value))
        clear_shortcut = QShortcut(QKeySequence("C"), self)
        clear_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        clear_shortcut.activated.connect(lambda: self._send("clear"))

    def _show_message_box(
        self,
        icon: QMessageBox.Icon,
        title: str,
        text: str,
        buttons: QMessageBox.StandardButton = QMessageBox.StandardButton.Ok,
        default_button: QMessageBox.StandardButton | None = None,
    ) -> QMessageBox.StandardButton:
        dialog = QMessageBox(icon, title, text, buttons, self)
        for button in dialog.buttons():
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        if default_button is not None:
            dialog.setDefaultButton(default_button)
        return QMessageBox.StandardButton(dialog.exec())

    def _send(self, command: str, value: object | None = None) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.send(command, value)

    @staticmethod
    def _speech_component(text: str) -> str:
        cleaned = " ".join(str(text or "").split())
        placeholders = {
            "your spelled text will appear here...",
            "your spelled text will appear here…",
            "completed words appear here",
            "completed words will appear here...",
            "completed words will appear here…",
            "show a sign to begin",
            "nothing to speak yet",
            "—",
            "...",
            "…",
        }
        return "" if cleaned.casefold() in placeholders else cleaned

    def _on_speak_sentence_clicked(self) -> None:
        # Read the same visible buffers the user sees. Include an in-progress word
        # so the button still speaks before the 1.8 second word-finalization pause.
        sentence = self._speech_component(self.sentence_view.toPlainText())
        current_word = self._speech_component(self.current_word_value.text())
        phrase = " ".join(part for part in (sentence, current_word) if part)
        if not phrase:
            hint = "Nothing to speak yet. Spell a word or sentence first."
            self._transient_status = hint
            self._transient_status_until = time.monotonic() + 2.4
            self.status_line.setText(hint)
            QTimer.singleShot(2400, lambda: self._clear_speech_hint(hint))
            return
        self._send("speak_sentence", phrase)

    def _clear_speech_hint(self, hint: str) -> None:
        if self.status_line.text() == hint:
            self._transient_status = ""
            self._transient_status_until = 0.0
            self.status_line.setText(str(self.latest_state.get("message", "Show one hand to spell a letter")))

    def _on_tab_changed(self, index: int) -> None:
        if self.role != "admin" and index != 0:
            self.pages.setCurrentIndex(0)
            return
        self._send("mode", "collector" if index == 1 else "live")
        if index == 2:
            self.refresh_metrics()

    def _confirm_reset_dataset(self) -> None:
        if self.trainer_worker is not None and self.trainer_worker.isRunning():
            self._show_message_box(QMessageBox.Icon.Information, "Training in progress", "Wait for model training to finish before resetting the dataset.")
            return
        answer = self._show_message_box(
            QMessageBox.Icon.Question,
            "Reset dataset?",
            "Delete all collected landmark samples from asl_landmarks.csv? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.collector_letter = None
            self._style_collector_buttons()
            self._send("reset_dataset")

    def _confirm_delete_letter_data(self) -> None:
        if self.role != "admin":
            return
        selected_letter = (self.collector_letter or "").strip().upper()
        if not selected_letter:
            self._show_message_box(QMessageBox.Icon.Information, "Select a letter", "Choose a letter before deleting its samples.")
            return
        if self.trainer_worker is not None and self.trainer_worker.isRunning():
            self._show_message_box(QMessageBox.Icon.Information, "Training in progress", "Wait for model training to finish before deleting letter data.")
            return
        answer = self._show_message_box(
            QMessageBox.Icon.Question,
            "Delete letter data?",
            f"Delete all recorded samples for letter '{selected_letter}'? Other letters will not be affected.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.collector_letter = None
            self._style_collector_buttons()
            self._send("select_letter", None)
            self._send("delete_letter_data", selected_letter)

    def _style_collector_buttons(self) -> None:
        for value, button in self.letter_buttons.items():
            active = value == self.collector_letter
            button.setChecked(active)
            if active:
                button.setStyleSheet(
                    f"QPushButton {{ background: {TEAL}; color: white; border: 2px solid {TITLE_INK}; "
            "border-radius: 9px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px; }"
                    "QPushButton:hover { background: #0F766E; border: 2px solid #5EEAD4; }"
                    "QPushButton:pressed { background: #115E59; border: 2px solid #5EEAD4; }"
                )
            else:
                button.setStyleSheet(
                    "QPushButton { background: #E2E8F0; color: #1E293B; border: 1px solid #CBD5E1; "
            "border-radius: 9px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px; }"
                    "QPushButton:hover { background: #CBD5E1; border: 2px solid #94A3B8; }"
                    "QPushButton:pressed { background: #94A3B8; border: 2px solid #94A3B8; }"
                )

    def _toggle_collector_letter(self, letter: str) -> None:
        next_letter = None if self.collector_letter == letter else letter
        self.collector_letter = next_letter
        self._style_collector_buttons()
        self._send("select_letter", next_letter)
        self.collector_status.setText(f"Recording sign {next_letter}" if next_letter else "Collection paused")

    def _set_startup_state(self) -> None:
        self._update_dot("Camera", False)
        self._update_dot("MediaPipe", False)
        self._update_dot("Model", False)
        self._update_dot("Voice", False)
        self._update_dot("Hand", False)
        self._update_dot("Collector", False)
        self.training_status.setText("UI smoke mode — camera workers are intentionally disabled.")

    def _update_dot(self, name: str, active: bool | None) -> None:
        dot = self.status_dots.get(name)
        if dot is None:
            return
        base = {"Camera": CORAL, "MediaPipe": PURPLE, "Model": TEAL, "Voice": YELLOW, "Hand": BLUE, "Collector": ORANGE}[name]
        color = base if active else (WHITE if active is False else CREAM)
        dot.setStyleSheet(f"background: {color}; border: 2px solid {INK}; border-radius: 9px;")

    @Slot(QImage)
    def _on_frame(self, image: QImage) -> None:
        self.latest_image = QPixmap.fromImage(image)
        self._fit_image(self.live_video)
        self._fit_image(self.collector_video)

    def _fit_image(self, label: QLabel) -> None:
        if self.latest_image is not None and label.isVisible():
            label.setPixmap(self.latest_image.scaled(
                label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self.latest_image is not None:
            self._fit_image(self.live_video)
            self._fit_image(self.collector_video)

    def _on_state(self, state: dict[str, Any]) -> None:
        self.latest_state = state
        dataset_revision = int(state.get("dataset_revision", self.dataset_revision))
        if dataset_revision != self.dataset_revision:
            self.dataset_revision = dataset_revision
            self.refresh_metrics()
        self._update_dot("Camera", state.get("camera_ok", False))
        self._update_dot("MediaPipe", state.get("landmarker_loaded", False))
        self._update_dot("Model", state.get("model_loaded", False))
        self._update_dot("Voice", state.get("tts_ready", False))
        self._update_dot("Hand", state.get("tracking", False))
        self._update_dot("Collector", state.get("mode") == "collector")

        letter = state.get("letter")
        if state.get("hold_state"):
            self.detected_letter.setText("HOLD")
            self.detected_letter.setStyleSheet(
                f"background: {YELLOW}; color: {INK}; border: 2px solid #FDE68A; "
                "border-radius: 46px; font-size: 32px; font-weight: 800;"
            )
            self.hold_bar.setValue(0)
            self.hold_caption.setText("HOLD / PAUSE SIGNING")
        else:
            self.detected_letter.setText(letter or "?")
            self.detected_letter.setStyleSheet(self.detected_letter_normal_style)
            self.hold_bar.setValue(int(float(state.get("hold_progress", 0.0)) * 100))
            self.hold_caption.setText(f"LETTER LOCK-IN  |  {self.hold_slider.value() / 100:.1f}s")
        if self.role == "admin":
            self.telemetry_label.setText(
                f"CONFIDENCE  {float(state.get('confidence', 0.0)) * 100:.1f}%   |   FPS  {float(state.get('fps', 0.0)):.1f}"
            )
        self.camera_status.setText(
            "HAND FOUND" if state.get("tracking") else
            "CAMERA READY" if state.get("camera_ok") else "CAMERA OFFLINE"
        )
        word = str(state.get("current_word", ""))
        self.current_word_value.setText(word or "Show a sign to begin")
        sentence_text = str(state.get("sentence", ""))
        if self.sentence_view.toPlainText() != sentence_text:
            self.sentence_view.setPlainText(sentence_text)
            self.sentence_view.moveCursor(QTextCursor.MoveOperation.End)

        self.collector_status.setText(
            f"Recording sign {state.get('selected_letter')}" if state.get("selected_letter") else "Select a letter to begin"
        )
        selected = state.get("selected_letter")
        if selected != self.collector_letter:
            self.collector_letter = selected
            self._style_collector_buttons()
        self.collector_total.setText(
            f"Dataset: {state.get('total_samples', 0)} total  |  Session: {state.get('session_samples', 0)}"
        )
        counts = state.get("sample_counts", {})
        for letter, label in self.sample_count_labels.items():
            label.setText(str(counts.get(letter, 0)))
        warning = state.get("dataset_error", "")
        self.dataset_warning.setText(f"Dataset issue: {warning}" if warning else "")
        message = state.get("message", "")
        if state.get("tts_error"):
            detail = " ".join(str(state["tts_error"]).split())
            message = "Voice unavailable: " + detail[:150]
        if not state.get("model_loaded") and self.pages.currentIndex() == 0:
            message = "Translator model is not ready. An Admin can collect data and train it."
        if state.get("hold_state"):
            self._transient_status = ""
            self._transient_status_until = 0.0
            self.status_line.setText(message or "Open palm detected — signing paused.")
        elif self._transient_status and time.monotonic() < self._transient_status_until:
            self.status_line.setText(self._transient_status)
        else:
            self._transient_status = ""
            self._transient_status_until = 0.0
            self.status_line.setText(message or "Show one hand to spell a letter")

    def _start_training(self) -> None:
        if self.role != "admin" or (self.trainer_worker is not None and self.trainer_worker.isRunning()):
            return
        self.training_output = ""
        self.training_status.setText("Training model in the background…")
        self.retrain_button.setEnabled(False)
        self.reset_dataset_button.setEnabled(False)
        self.delete_letter_button.setEnabled(False)
        self.trainer_worker = TrainingWorker()
        self.trainer_worker.output_ready.connect(self._training_output_received)
        self.trainer_worker.completed.connect(self._training_finished)
        self.trainer_worker.start()

    @Slot(str)
    def _training_output_received(self, text: str) -> None:
        self.training_output += text
        latest = self.training_output.strip().splitlines()
        if latest:
            self.training_status.setText(latest[-1][-180:])

    @Slot(int, str)
    def _training_finished(self, exit_code: int, error_text: str) -> None:
        self.retrain_button.setEnabled(True)
        self.reset_dataset_button.setEnabled(True)
        self.delete_letter_button.setEnabled(True)
        if exit_code == 0:
            self.training_status.setText("Training complete. Model and evaluation report are saved.")
            self._send("reload_model")
        else:
            message = self.training_output.strip().splitlines()
            self.training_status.setText(message[-1] if message else error_text or "Training failed. Collect more samples and retry.")
        self.refresh_metrics()

    def refresh_metrics(self) -> None:
        counts: Counter[str] = Counter()
        try:
            if DATA_PATH.is_file():
                with DATA_PATH.open("r", newline="", encoding="utf-8-sig") as stream:
                    reader = csv.DictReader(stream)
                    for row in reader:
                        label = (row.get("label") or "").strip().upper()
                        if len(label) == 1 and label.isalpha():
                            counts[label] += 1
        except OSError as error:
            self.training_status.setText(f"Could not read dataset counts: {error}")
        total = sum(counts.values())
        self.samples_value.setText(f"{total:,}")
        self.classes_value.setText(f"{len(counts)} / 26")
        classes_text = "\n".join(f"{letter}    {count} samples" for letter, count in sorted(counts.items()))
        self.metrics_counts.setPlainText(classes_text or "No collected samples yet.")

        report_text = ""
        if REPORT_PATH.is_file():
            try:
                report_text = REPORT_PATH.read_text(encoding="utf-8")
            except OSError as error:
                report_text = f"Could not read evaluation report: {error}"
        self.metrics_report.setPlainText(report_text or "Train a model to create the per-letter evaluation report.")
        accuracy_match = re.search(r"Test accuracy:\s*([0-9.]+)", report_text)
        self.accuracy_value.setText(f"{float(accuracy_match.group(1)) * 100:.1f}%" if accuracy_match else "—")

    def closeEvent(self, event: Any) -> None:
        if self.trainer_worker is not None and self.trainer_worker.isRunning():
            event.ignore()
            if not self.close_after_training:
                self.close_after_training = True
                self.training_status.setText("Finishing model training before closing…")
                self.trainer_worker.finished.connect(self.close)
            return
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3500)
        if self.speaker is not None:
            self.speaker.close(timeout=1.0)
        event.accept()


def run_gui(
    worker_class: type,
    speech_worker_class: type,
    *,
    smoke: bool = False,
    smoke_mode: str | None = None,
    logo_path: str | None = None,
) -> int:
    application = QApplication.instance() or QApplication([sys.argv[0]])
    load_bundled_fonts()
    application.setApplicationName("Gesture Vox")
    application.setStyle("Fusion")
    application.setFont(QFont(FONT_FAMILIES[0], 14, QFont.Weight.DemiBold))
    application.setStyleSheet(GLOBAL_STYLE)
    window = GestureVoxWindow(
        worker_class,
        speech_worker_class,
        start_workers=not smoke,
        smoke_mode=smoke_mode,
        logo_path=logo_path,
    )
    window.show()
    if smoke:
        QTimer.singleShot(350, window.close)
    return application.exec()

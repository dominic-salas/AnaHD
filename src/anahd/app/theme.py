"""The app's look, after dvsalas.com: near-black (or warm off-white) surfaces, 1px borders,
small corners, Sofia Sans text with Sofia Sans Condensed headings, and Martian Mono for
figures only.

Colours are tokens in a palette per theme, named as on the site; `stylesheet` turns a
palette into Qt style sheet rules. Red (``accent``) marks only what is live or what AnaHD
made; ``warning``, ``error`` and ``cut`` have jobs of their own and never serve as
decoration. Fonts: the files in ``fonts/`` (SIL Open Font License; single weights cut from
the variable fonts on Google Fonts), otherwise Windows' own Segoe UI and Consolas.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from anahd.app import focusring, titlebar

FONTS = Path(__file__).parent / "fonts"

# Corner radii in pixels: pictures, then controls, then panels and cards.
MEDIA, CONTROL, PANEL = 2, 3, 4


@dataclass(frozen=True)
class Palette:
    name: str
    bg: str
    surface: str  # the site's panel
    surface_2: str  # raised
    border: str  # line
    border_strong: str  # strong line
    field: str  # the border of text fields; also disabled text
    heading: str
    text: str  # body
    muted: str
    accent: str  # live, or made by AnaHD
    on_accent: str
    warning: str
    error: str
    cut: str  # stretches cut out on the timeline


DARK = Palette(
    name="dark",
    bg="#121212",
    surface="#1b1b1b",
    surface_2="#242424",
    border="#2e2e2e",
    border_strong="#454545",
    field="#777777",
    heading="#f2f2f0",
    text="#d0d0cd",
    muted="#a3a3a0",
    accent="#ff4d38",
    on_accent="#121212",
    warning="#f2a93b",
    error="#ef8773",
    cut="#f2a93b",
)
LIGHT = Palette(
    name="light",
    bg="#f4f4f2",
    surface="#eaeae8",
    surface_2="#dfdfdc",
    border="#d6d6d3",
    border_strong="#b5b5b1",
    field="#80807c",
    heading="#161616",
    text="#303030",
    muted="#575755",
    accent="#c4230f",
    on_accent="#ffffff",
    warning="#9a4607",
    error="#a93226",
    cut="#b45309",
)
THEMES = {DARK.name: DARK, LIGHT.name: LIGHT}


@dataclass(frozen=True)
class Fonts:
    sans: str = "Segoe UI"
    display: str = "Segoe UI"  # headings
    mono: str = "Consolas"  # figures


def load_fonts() -> Fonts:
    """Register the bundled font files (if any) and pick the families to use."""
    if FONTS.is_dir():
        for path in sorted(FONTS.glob("*.[ot]tf")):
            QFontDatabase.addApplicationFont(str(path))
    families = set(QFontDatabase.families())

    def first(*names: str) -> str:
        return next((name for name in names if name in families), names[-1])

    return Fonts(
        sans=first("Sofia Sans", "Segoe UI", "Arial"),
        display=first("Sofia Sans Condensed", "Segoe UI", "Arial"),
        mono=first("Martian Mono", "Cascadia Mono", "Consolas", "Courier New"),
    )


def text_font(family: str, size: float, weight: int = 400) -> QFont:
    """A font for widgets that paint their own text."""
    font = QFont(family)
    font.setPointSizeF(size)
    font.setWeight(QFont.Weight(weight))
    return font


def restyle(widget: QWidget, name: str, value: object) -> None:
    """Change a style-sheet property and repaint the widget with it."""
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def apply(app: QApplication, palette: Palette, fonts: Fonts) -> None:
    """Restyle the whole application in ``palette``."""
    app.setStyle("Fusion")  # draws every widget from the palette and style sheet
    qt = QPalette()
    for role, colour in (
        (QPalette.ColorRole.Window, palette.bg),
        (QPalette.ColorRole.WindowText, palette.text),
        (QPalette.ColorRole.Base, palette.surface),
        (QPalette.ColorRole.AlternateBase, palette.surface_2),
        (QPalette.ColorRole.Text, palette.text),
        (QPalette.ColorRole.Button, palette.surface),
        (QPalette.ColorRole.ButtonText, palette.heading),
        (QPalette.ColorRole.Highlight, palette.heading),  # check marks, selected text
        (QPalette.ColorRole.HighlightedText, palette.bg),
        (QPalette.ColorRole.ToolTipBase, palette.surface_2),
        (QPalette.ColorRole.ToolTipText, palette.text),
        (QPalette.ColorRole.PlaceholderText, palette.muted),
        (QPalette.ColorRole.Mid, palette.field),  # the outline of checkboxes
        (QPalette.ColorRole.Link, palette.heading),
    ):
        qt.setColor(role, QColor(colour))
    qt.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(palette.field))
    qt.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(palette.field))
    qt.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(palette.field))
    app.setPalette(qt)
    sans = QFont(fonts.sans)
    sans.setPointSizeF(11)
    app.setFont(sans)
    app.setStyleSheet(stylesheet(palette, fonts))
    focusring.install(app, palette.heading)
    titlebar.install(app, titlebar.TitleColours(palette.bg, palette.heading, palette.border))


def stylesheet(p: Palette, fonts: Fonts) -> str:
    mono = f'"{fonts.mono}"'
    sans = f'"{fonts.sans}"'
    display = f'"{fonts.display}"'
    return f"""
    QMainWindow, QDialog {{ background: {p.bg}; }}
    /* The font is named here too: Windows gives some widgets its own font otherwise. */
    QWidget {{ color: {p.text}; font-family: {sans}; font-size: 11pt; }}
    QToolTip {{ background: {p.surface_2}; color: {p.text}; border: 1px solid {p.border_strong};
        border-radius: {CONTROL}px; padding: 4px 8px; }}

    /* labels: words in the sans, figures in the mono */
    QLabel[role="eyebrow"] {{ color: {p.muted}; font-size: 10pt; font-weight: 600; }}
    QLabel[role="caption"] {{ color: {p.muted}; font-size: 10pt; }}
    QLabel[role="data"] {{ color: {p.muted}; font-family: {mono}; font-size: 8.5pt; }}
    QLabel[role="warning"] {{ color: {p.warning}; font-size: 10pt; }}
    QLabel[role="error"] {{ color: {p.error}; font-size: 10pt; font-weight: 600; }}
    QLabel[role="problem"] {{ color: {p.error}; font-size: 10pt; }}
    QLabel[role="hero"] {{ font-size: 13pt; }}
    QLabel[role="heading"] {{ color: {p.heading}; font-family: {display}; font-size: 24pt;
        font-weight: 800; }}
    QPushButton[role="step"] {{ border: none; background: transparent; padding: 8px 12px;
        color: {p.field}; font-weight: 400; }}
    QPushButton[role="step"]:enabled {{ color: {p.muted}; }}
    QPushButton[role="step"]:enabled:hover {{ color: {p.heading}; background: transparent; }}
    QPushButton[role="step"][state="on"] {{ color: {p.heading}; font-weight: 600; }}

    QFrame[role="header"] {{ background: {p.bg}; border: none;
        border-bottom: 1px solid {p.border}; }}
    QFrame[role="footer"] {{ background: {p.bg}; border: none;
        border-top: 1px solid {p.border}; }}

    /* the site's .btn: panel fill, strong line, the line turns to heading colour on hover */
    QPushButton {{ background: {p.surface}; color: {p.heading};
        border: 1px solid {p.border_strong}; border-radius: {CONTROL}px; padding: 7px 12px;
        font-weight: 600; }}
    QPushButton:hover {{ border-color: {p.heading}; }}
    QPushButton:pressed {{ background: {p.surface_2}; }}
    QPushButton:disabled {{ color: {p.field}; border-color: {p.border}; background: {p.bg}; }}
    QPushButton[primary="true"] {{ background: {p.heading}; color: {p.bg};
        border-color: {p.heading}; }}
    QPushButton[primary="true"]:hover {{ background: {"#ffffff" if p.name == "dark" else "#000000"};
        border-color: {"#ffffff" if p.name == "dark" else "#000000"}; }}
    QPushButton[primary="true"]:disabled {{ background: {p.surface_2}; color: {p.field};
        border-color: {p.border}; }}
    QPushButton[flat="true"] {{ background: transparent; border-color: transparent;
        color: {p.muted}; padding: 7px 12px; }}
    QPushButton[flat="true"]:disabled {{ color: {p.field}; }}
    QPushButton[link="true"] {{ color: {p.heading}; text-decoration: underline; }}
    QPushButton[compact="true"] {{ padding: 7px 8px; }}
    QPushButton[tight="true"] {{ padding: 0; font-size: 10pt; }}
    QPushButton[role="choice"]:hover {{ background: {p.surface}; border-color: {p.border}; }}
    QLabel[role="value"] {{ color: {p.heading}; font-weight: 600; }}
    QLabel[role="value"]:disabled {{ color: {p.field}; }}
    QPushButton::menu-indicator {{ image: none; width: 0; }}
    QPushButton[flat="true"]:hover {{ color: {p.heading}; }}

    QListWidget {{ background: transparent; border: none; outline: none; }}
    QListWidget::item {{ color: {p.text}; border: 1px solid transparent; border-radius: {PANEL}px;
        padding: 4px; margin: 2px 0; }}
    QListWidget::item:hover {{ background: {p.surface}; border-color: {p.border}; }}
    QListWidget::item:selected {{ background: {p.surface_2}; border-color: {p.border_strong};
        color: {p.text}; }}

    QComboBox, QLineEdit {{ background: {p.bg}; color: {p.heading};
        border: 1px solid {p.field}; border-radius: {CONTROL}px; padding: 4px 8px;
        selection-background-color: {p.heading}; selection-color: {p.bg}; }}
    QLineEdit {{ font-family: {mono}; font-size: 8.5pt; }}
    QComboBox:hover, QLineEdit:focus {{ border-color: {p.heading}; }}
    QComboBox:disabled, QLineEdit:disabled {{ color: {p.field}; border-color: {p.border}; }}
    QLineEdit[invalid="true"] {{ border-color: {p.error}; }}
    QComboBox QAbstractItemView {{ background: {p.surface}; border: 1px solid {p.border_strong};
        selection-background-color: {p.surface_2}; color: {p.text}; }}
    QComboBox::drop-down {{ border: none; width: 18px; }}

    QSlider {{ min-height: 20px; }}
    QSlider::groove:horizontal {{ background: {p.border_strong}; height: 2px; }}
    QSlider::sub-page:horizontal {{ background: {p.heading}; }}
    QSlider::handle:horizontal {{ background: {p.heading}; width: 10px; margin: -6px 0;
        border-radius: {CONTROL}px; }}
    QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{
        background: {p.field}; }}

    QProgressBar {{ background: {p.border}; border: none; border-radius: 1px;
        max-height: 2px; min-height: 2px; }}
    QProgressBar::chunk {{ background: {p.accent}; border-radius: 1px; }}

    QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
    QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
    QScrollBar::handle {{ background: {p.border_strong}; border-radius: 3px; min-height: 24px;
        min-width: 24px; }}
    QScrollBar::handle:hover {{ background: {p.field}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

    QSplitter::handle {{ background: {p.bg}; }}
    QSplitter::handle:horizontal {{ width: 12px; }}
    QSplitter::handle:vertical {{ height: 12px; }}

    QMenuBar {{ background: {p.bg}; color: {p.muted}; }}
    QMenuBar::item {{ padding: 4px 12px; border-radius: {CONTROL}px; }}
    QMenuBar::item:selected {{ background: {p.surface_2}; color: {p.text}; }}
    QMenu {{ background: {p.surface}; border: 1px solid {p.border_strong}; padding: 4px;
        border-radius: {PANEL}px; }}
    QMenu::item {{ padding: 8px 24px 8px 12px; border-radius: {CONTROL}px; color: {p.text}; }}
    QMenu::item:disabled {{ color: {p.field}; }}
    QMenu::item:selected {{ background: {p.surface_2}; }}
    QMenu::separator {{ height: 1px; background: {p.border}; margin: 4px 8px; }}

    QMessageBox {{ background: {p.bg}; }}
    """

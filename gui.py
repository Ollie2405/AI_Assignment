#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hinger desktop GUI — CMP-7058A, Group D07.

A premium light-theme Tkinter front end for the existing Hinger engine and Task 8 ASL
recogniser. The rules and AI remain in a1_state.py, a2_agent.py, a3_game.py,
and a3_advGame.py; this file provides the event-driven desktop interface.

Run from the project root with the project's virtual environment active:
    python gui.py

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   06/12/2026
"""

from __future__ import annotations

import queue
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import a1_state
import a2_agent
import a3_game
import a3_advGame


BASE = Path(__file__).resolve().parent

# A warm porcelain / evergreen / brass palette. Theme values are centralised
# so the interface remains visually consistent.
C = {
    # "NOCTURNE" product palette: ink, slate, electric jade and warm brass.
    "bg": "#0B1020",
    "surface": "#131B2D",
    "surface_2": "#19243A",
    "surface_3": "#202D46",
    "line": "#2B3A56",
    "text": "#F2F5FC",
    "muted": "#A3B0C8",
    "subtle": "#71809D",
    "teal": "#39D6B4",
    "teal_dark": "#173D3B",
    "teal_glow": "#65E5C8",
    "gold": "#F2BC68",
    "gold_dark": "#493820",
    "gold_glow": "#FFD58F",
    "red": "#FF777F",
    "green": "#54C79A",
    "blue": "#7EA9FF",
    "purple": "#A99BFF",
    "empty": "#202B40",
    "white": "#FFFFFF",
    "forest": "#10182A",
    "forest_2": "#1B2B43",
    "sage": "#203B43",
    "sage_dark": "#2A4C53",
    "brass_pale": "#FFE1AD",
    "camera_bg": "#080E19",
    "camera_line": "#34445F",
    "shadow": "#080D18",
}


FONT = "Segoe UI"


class HingerGUI:
    """Desktop interface that orchestrates the existing game and ASL modules."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("HINGER  |  Strategy Board")
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = min(1580, max(1100, screen_w - 64))
        win_h = min(980, max(690, screen_h - 32))
        self.compact = screen_h < 900
        self.header_height = 66 if self.compact else 82
        self.root.geometry(f"{win_w}x{win_h}+{max(0, (screen_w-win_w)//2)}+{max(0, (screen_h-win_h)//2)}")
        self.root.minsize(min(1120, win_w), min(700, win_h))
        self.root.configure(bg=C["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.state = None
        self.scores = [100, 100]
        self.current_turn = 0  # 0 = human, 1 = D07
        self.move_count = 0
        self.time_used = [0.0, 0.0]
        self.game_over = False
        self.ai_thinking = False
        self.pending_letter = None
        self.pending_confidence = None
        self.pending_source = ""
        self.pending_elapsed = 0.0
        self.pending_is_legal = False
        self.pending_description = "Capture a sign to preview your move."
        self.last_move_letter = None
        self.last_move_result = ""
        self.hinger_cells = set()
        self.history = None
        self.history_path = None
        self.hover_letter = None
        self._pulse_on = False

        self.camera = None
        self.camera_frame = None
        self.camera_running = False
        self.camera_job = None
        self.camera_photo = None
        self.recogniser = None
        self.recognition_busy = False
        self.worker_queue: queue.Queue = queue.Queue()

        self.input_mode = tk.StringVar(value="ASL camera / image")
        self.strategy_var = tk.StringVar(value="Alpha-Beta")
        self.board_var = tk.StringVar(value="Coursework board")
        self.mirror_input_var = tk.BooleanVar(value=False)
        self.confidence_var = tk.StringVar(value="No prediction yet")
        self.prediction_detail_var = tk.StringVar(value="Your recognised move will appear here.")
        self.predicted_var = tk.StringVar(value="—")
        self.preview_hint_var = tk.StringVar(value="Camera is off")
        self.status_var = tk.StringVar(value="Welcome. Start a new match when ready.")
        self.turn_var = tk.StringVar(value="YOUR TURN")
        self.move_var = tk.StringVar(value="00")
        self.active_var = tk.StringVar(value="11")
        self.region_var = tk.StringVar(value="02")
        self.hinger_var = tk.StringVar(value="02")
        self.you_score_var = tk.StringVar(value="100")
        self.ai_score_var = tk.StringVar(value="100")
        self.result_var = tk.StringVar(value="READY TO PLAY")

        self._configure_styles()
        self._build_layout()
        self.start_new_game(initial=True)
        self.root.bind("<Control-n>", lambda _event: self.start_new_game())
        self.root.bind("<Control-s>", lambda _event: self.save_history_now())
        self.root.bind("<Escape>", lambda _event: self.stop_camera())
        self.root.bind("<Control-Return>", lambda _event: self.confirm_recognition())
        self.root.after(100, self._poll_worker_queue)
        self.root.after(650, self._pulse_hinger_tiles)

    # ------------------------------------------------------------------ UI

    def _configure_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Hinger.TCombobox",
            fieldbackground=C["surface_2"],
            background=C["surface_2"],
            foreground=C["text"],
            arrowcolor=C["teal"],
            bordercolor=C["line"],
            lightcolor=C["line"],
            darkcolor=C["line"],
            padding=8,
        )
        style.map(
            "Hinger.TCombobox",
            fieldbackground=[("readonly", C["surface_2"])],
            foreground=[("readonly", C["text"])],
            selectbackground=[("readonly", C["surface_2"])],
            selectforeground=[("readonly", C["text"])],
        )
        style.configure(
            "Hinger.Horizontal.TProgressbar",
            troughcolor=C["surface_3"],
            background=C["teal"],
            bordercolor=C["surface_3"],
            lightcolor=C["teal"],
            darkcolor=C["teal"],
        )

    def _build_layout(self):
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        self._build_header()

        body = tk.Frame(self.root, bg=C["bg"])
        body.grid(row=1, column=0, sticky="nsew",
                  padx=16 if self.compact else 22,
                  pady=(6, 8) if self.compact else (8, 12))
        body.grid_columnconfigure(0, weight=0, minsize=236 if self.compact else 250)
        body.grid_columnconfigure(1, weight=1, minsize=470 if self.compact else 510)
        body.grid_columnconfigure(2, weight=0, minsize=300 if self.compact else 320)
        body.grid_rowconfigure(0, weight=1)

        self._build_left_panel(body)
        self._build_board_panel(body)
        self._build_asl_panel(body)
        self._build_footer()

    def _build_header(self):
        """A calm, premium evergreen masthead with a clear product identity."""
        h = self.header_height
        header = tk.Canvas(self.root, height=h, bg=C["forest"],
                           highlightthickness=0, bd=0)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.update_idletasks()
        width = max(1180, min(1580, self.root.winfo_screenwidth() - 64))

        # Deep forest band with a restrained brass baseline and fine topographic arcs.
        header.create_rectangle(0, 0, width, h, fill=C["forest"], outline=C["forest"])
        for radius in (60, 96, 132):
            header.create_oval(width - 330 - radius, h / 2 - radius,
                               width - 330 + radius, h / 2 + radius,
                               outline="#34445F", width=1)
        header.create_rectangle(0, h - 3, width, h, fill=C["gold"], outline=C["gold"])

        # Compact mark: a brass compass tile with the H monogram.
        logo = tk.Canvas(header, width=54, height=54, bg=C["forest"],
                         highlightthickness=0, bd=0)
        logo.create_rectangle(4, 4, 50, 50, fill="#1A2942", outline="#39D6B4", width=1)
        logo.create_polygon(27, 8, 43, 27, 27, 46, 11, 27,
                            fill=C["brass_pale"], outline=C["gold"], width=1.5)
        logo.create_text(27, 27, text="H", fill=C["forest"], font=(FONT, 17, "bold"))
        header.create_window(26, (h - 54) // 2, anchor="nw", window=logo)

        brand = tk.Frame(header, bg=C["forest"])
        self._label(brand, "HINGER", 22, C["white"], bold=True).pack(anchor="w")
        self._label(brand, "STRATEGY GAME  /  D07 EDITION", 8, "#B7C5DD", bold=True).pack(anchor="w", pady=(1, 0))
        header.create_window(94, (h - 52) // 2, anchor="nw", window=brand)

        descriptor = tk.Frame(header, bg=C["forest"])
        self._label(descriptor, "THINK AHEAD. BREAK THE PATTERN.", 9,
                    C["brass_pale"], bold=True).pack(anchor="w")
        self._label(descriptor, "Human strategy  ·  Adaptive AI  ·  Hand-sign play",
                    9, "#B7C5DD").pack(anchor="w", pady=(5, 0))
        header.create_window(390, (h - 42) // 2, anchor="nw", window=descriptor)

        right = tk.Frame(header, bg=C["forest"])
        self._pill(right, "●  READY TO PLAY", "#1A3D3A", C["teal"]).pack(side="left", padx=(0, 9))
        self._pill(right, "D07  /  CMP-7058A", "#25334C", C["brass_pale"]).pack(side="left")
        header.create_window(width - 28, (h - 34) // 2, anchor="ne", window=right)

    def _build_left_panel(self, parent):
        panel = self._card(parent)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        panel.grid_columnconfigure(0, weight=1)

        self._section_title(panel, "NEW MATCH", "Set the table before play")
        self._label(panel, "INPUT METHOD", 8, C["muted"], bold=True).pack(anchor="w", padx=18, pady=((8, 3) if self.compact else (12, 4)))
        input_combo = ttk.Combobox(panel, textvariable=self.input_mode,
                                   values=["ASL camera / image", "Click board manually"],
                                   state="readonly", style="Hinger.TCombobox")
        input_combo.pack(fill="x", padx=17)

        self._label(panel, "D07 PLAY STYLE", 8, C["muted"], bold=True).pack(anchor="w", padx=18, pady=((7, 3) if self.compact else (11, 4)))
        strategy_combo = ttk.Combobox(panel, textvariable=self.strategy_var,
                                      values=["Alpha-Beta", "Minimax", "Monte Carlo Tree Search"],
                                      state="readonly", style="Hinger.TCombobox")
        strategy_combo.pack(fill="x", padx=17)

        self._label(panel, "BOARD PRESET", 8, C["muted"], bold=True).pack(anchor="w", padx=18, pady=((7, 3) if self.compact else (11, 4)))
        board_combo = ttk.Combobox(panel, textvariable=self.board_var,
                                   values=["Coursework board", "Full 5 × 5 board"],
                                   state="readonly", style="Hinger.TCombobox")
        board_combo.pack(fill="x", padx=17)

        self._button(panel, "＋   START NEW MATCH", self.start_new_game,
                     primary=True).pack(fill="x", padx=17, pady=(11, 5))
        if not self.compact:
            self._button(panel, "Save match history", self.save_history_now,
                         secondary=True).pack(fill="x", padx=17)

        self._divider(panel)
        self._section_title(panel, "SCOREBOARD", "Live match standings")
        score_row = tk.Frame(panel, bg=C["surface"])
        score_row.pack(fill="x", padx=15, pady=(10, 6))
        self._compact_score_card(score_row, "YOU", self.you_score_var, C["teal"]).pack(
            side="left", fill="both", expand=True, padx=(0, 4))
        self._compact_score_card(score_row, "D07  ·  AI", self.ai_score_var, C["gold"]).pack(
            side="left", fill="both", expand=True, padx=(4, 0))

        self._divider(panel)
        self._section_title(panel, "MATCH TIMELINE", "Recent moves and outcomes")
        history_shell = tk.Frame(panel, bg=C["surface_2"], highlightthickness=1,
                                 highlightbackground=C["line"])
        history_shell.pack(fill="x", padx=15, pady=(9, 0))
        self.move_list = tk.Listbox(history_shell, height=3 if self.compact else 4, bg=C["surface_2"], fg=C["muted"],
                                    selectbackground=C["teal_dark"], selectforeground=C["text"],
                                    highlightthickness=0, bd=0, relief="flat",
                                    font=(FONT, 8), activestyle="none")
        self.move_list.pack(fill="x", padx=7, pady=6)

        # The Hinger bonus is already called out in the board legend; keep this
        # sidebar uncluttered so every control remains visible on laptop screens.

    def _build_board_panel(self, parent):
        panel = self._card(parent)
        panel.grid(row=0, column=1, sticky="nsew", padx=(0, 14))
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(2, weight=1)

        top = tk.Frame(panel, bg=C["surface"])
        top.grid(row=0, column=0, sticky="ew", padx=22, pady=((12, 3) if self.compact else (20, 5)))
        top.grid_columnconfigure(0, weight=1)
        title_stack = tk.Frame(top, bg=C["surface"])
        title_stack.grid(row=0, column=0, sticky="w")
        self._label(title_stack, "THE HINGER BOARD", 15, C["text"], bold=True).pack(anchor="w")
        self._label(title_stack, "A connected board. One decisive move at a time.", 8, C["muted"]).pack(anchor="w", pady=(3, 0))
        self.turn_badge = self._pill(top, "YOUR TURN", C["teal_dark"], C["teal"])
        self.turn_badge.grid(row=0, column=1, sticky="e")

        metrics = tk.Frame(panel, bg=C["surface"])
        metrics.grid(row=1, column=0, sticky="ew", padx=20, pady=((8, 3) if self.compact else (13, 5)))
        self._metric(metrics, "MOVE", self.move_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._metric(metrics, "ACTIVE CELLS", self.active_var).pack(side="left", fill="x", expand=True, padx=3)
        self._metric(metrics, "REGIONS", self.region_var).pack(side="left", fill="x", expand=True, padx=3)
        self._metric(metrics, "HINGERS", self.hinger_var).pack(side="left", fill="x", expand=True, padx=(3, 0))

        board_wrap = tk.Frame(panel, bg=C["surface_2"], padx=12, pady=12,
                              highlightthickness=1, highlightbackground=C["line"])
        board_wrap.grid(row=2, column=0, sticky="nsew", padx=20, pady=(9, 12))
        board_wrap.grid_rowconfigure(0, weight=1)
        board_wrap.grid_columnconfigure(0, weight=1)
        self.board_canvas = tk.Canvas(board_wrap, width=560, height=560,
                                      bg=C["surface_2"], highlightthickness=0,
                                      cursor="hand2")
        self.board_canvas.grid(row=0, column=0, sticky="nsew")
        self.board_canvas.bind("<Button-1>", self.on_board_click)
        self.board_canvas.bind("<Motion>", self.on_board_motion)
        self.board_canvas.bind("<Configure>", lambda _event: self._draw_board())
        self.board_canvas.bind("<Leave>", lambda _event: self._draw_board())

        legend = tk.Frame(panel, bg=C["surface"])
        legend.grid(row=3, column=0, sticky="ew", padx=22, pady=(0, 10))
        self._legend_dot(legend, C["teal"], "ACTIVE CELL").pack(side="left", padx=(0, 17))
        self._legend_dot(legend, C["gold"], "HINGER  +100").pack(side="left", padx=(0, 17))
        self._legend_dot(legend, C["empty"], "CLEARED").pack(side="left")

        actions = tk.Frame(panel, bg=C["surface"])
        actions.grid(row=4, column=0, sticky="ew", padx=20, pady=(3, 19))
        actions.grid_columnconfigure(0, weight=1)
        self._button(actions, "FORFEIT MATCH  ·  Z", self.forfeit_human,
                     danger=True).grid(row=0, column=0, sticky="ew")

    def _build_asl_panel(self, parent):
        """Compact, action-first ASL panel; the confirmation action stays visible."""
        panel = self._card(parent)
        panel.grid(row=0, column=2, sticky="nsew")
        panel.grid_columnconfigure(0, weight=1)

        self._section_title(panel, "HAND-SIGN CONTROL", "Recognise · review · confirm")
        self._label(panel, "The PLAY button activates after a valid sign is recognised.",
                    7, C["subtle"], wrap=270).pack(anchor="w", padx=14, pady=(5, 0))

        camera_topline = tk.Frame(panel, bg=C["surface"])
        camera_topline.pack(fill="x", padx=14, pady=(10, 0))
        self.camera_status_pill = self._pill(
            camera_topline, "●  CAMERA OFF", C["surface_3"], C["muted"])
        self.camera_status_pill.pack(side="left")
        self._label(camera_topline, "LIVE INPUT", 7, C["subtle"], bold=True).pack(side="right")

        camera_shell = tk.Frame(panel, bg=C["camera_bg"], highlightthickness=1,
                                highlightbackground=C["camera_line"],
                                height=118 if self.compact else 166)
        camera_shell.pack(fill="x", expand=False, padx=14, pady=(7, 8))
        camera_shell.pack_propagate(False)
        self.camera_view = tk.Label(
            camera_shell,
            text="CAMERA STANDBY\n\nStart camera, show one clear sign,\nthen capture to recognise.",
            bg=C["camera_bg"], fg="#AAB8D0", font=(FONT, 9),
            justify="center", compound="center")
        self.camera_view.pack(fill="both", expand=True, padx=5, pady=5)

        camera_actions = tk.Frame(panel, bg=C["surface"])
        camera_actions.pack(fill="x", padx=14)
        camera_actions.grid_columnconfigure(0, weight=3)
        camera_actions.grid_columnconfigure(1, weight=2)
        self._button(camera_actions, "START CAMERA", self.start_camera,
                     primary=True).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self._button(camera_actions, "STOP", self.stop_camera,
                     secondary=True).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        capture_row = tk.Frame(panel, bg=C["surface"])
        capture_row.pack(fill="x", padx=14, pady=(7, 0))
        capture_row.grid_columnconfigure(0, weight=3)
        capture_row.grid_columnconfigure(1, weight=2)
        self._button(capture_row, "CAPTURE SIGN", self.recognise_camera,
                     secondary=True).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self._button(capture_row, "OPEN IMAGE", self.recognise_image,
                     secondary=True).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        mirror = tk.Checkbutton(
            panel, text="Mirror camera image for recognition",
            variable=self.mirror_input_var, command=self._mirror_changed,
            bg=C["surface"], fg=C["muted"], activebackground=C["surface"],
            activeforeground=C["text"], selectcolor=C["surface_2"],
            font=(FONT, 8), bd=0, highlightthickness=0)
        mirror.pack(anchor="w", padx=14, pady=(6, 2))

        self._divider(panel)
        review_header = tk.Frame(panel, bg=C["surface"])
        review_header.pack(fill="x", padx=14, pady=(9, 5))
        self._label(review_header, "MOVE PREVIEW", 8, C["muted"], bold=True).pack(side="left")
        self._label(review_header, "STEP 2 OF 2", 7, C["subtle"], bold=True).pack(side="right")

        prediction = tk.Frame(panel, bg=C["surface_2"], highlightthickness=1,
                              highlightbackground=C["line"])
        prediction.pack(fill="x", padx=14, pady=(0, 6))
        prediction.grid_columnconfigure(1, weight=1)
        self.prediction_letter = tk.Label(
            prediction, textvariable=self.predicted_var, bg=C["surface_2"],
            fg=C["teal"], font=(FONT, 34, "bold"), width=2)
        self.prediction_letter.grid(row=0, column=0, rowspan=2, padx=(10, 6), pady=8)
        details = tk.Frame(prediction, bg=C["surface_2"])
        details.grid(row=0, column=1, sticky="ew", padx=(0, 5), pady=(8, 2))
        self._label(details, "RECOGNISED LETTER", 7, C["muted"], bold=True).pack(anchor="w")
        self.confidence_label = self._label(
            details, self.confidence_var.get(), 9, C["text"], bold=True)
        self.confidence_label.pack(anchor="w", pady=(2, 0))
        self.prediction_detail_label = self._label(
            prediction, self.prediction_detail_var.get(), 7, C["muted"],
            wrap=112, justify="left")
        self.prediction_detail_label.grid(row=1, column=1, sticky="ew",
                                          padx=(0, 5), pady=(0, 8))

        # The confirmation action sits immediately beside the recognised letter,
        # so the user can see exactly where to approve the detected move.
        self.confirm_button = self._button(
            prediction, "CONFIRM\nMOVE", self.confirm_recognition,
            primary=True)
        self.confirm_button.configure(width=9, height=3, wraplength=76,
                                      justify="center", padx=5, pady=5)
        self.confirm_button.grid(row=0, column=2, rowspan=2, sticky="ns",
                                 padx=(2, 9), pady=8)

        self.confidence_bar = ttk.Progressbar(
            panel, style="Hinger.Horizontal.TProgressbar", maximum=100, value=0)
        self.confidence_bar.pack(fill="x", padx=14, pady=(0, 7))
        self.retry_button = self._button(
            panel, "↻   RECOGNISE AGAIN", self.retry_recognition,
            secondary=True)
        self.retry_button.pack(fill="x", padx=14, pady=(0, 12))
        self._set_prediction_controls(False)

    def _build_footer(self):
        footer_h = 38 if self.compact else 48
        footer = tk.Frame(self.root, bg=C["forest"], height=footer_h,
                          highlightthickness=0)
        footer.grid(row=2, column=0, sticky="ew")
        footer.grid_propagate(False)
        footer.grid_columnconfigure(2, weight=1)
        led = tk.Canvas(footer, width=14, height=14, bg=C["forest"], highlightthickness=0)
        led.grid(row=0, column=0, padx=(22, 8), pady=(footer_h - 14) // 2)
        led.create_oval(2, 2, 12, 12, fill=C["teal"], outline=C["teal"])
        self._label(footer, "MATCH STATUS", 8, "#B7C5DD", bold=True).grid(row=0, column=1, sticky="w")
        self.status_label = self._label(footer, self.status_var.get(), 9, C["white"])
        self.status_label.configure(textvariable=self.status_var)
        self.status_label.grid(row=0, column=2, sticky="w", padx=(15, 12))
        self._label(footer, "CTRL + N  NEW MATCH     CTRL + S  SAVE     ESC  STOP CAMERA",
                    7, "#9AAAC6", bold=True).grid(row=0, column=3, sticky="e", padx=22)

    def _label(self, parent, text, size=10, colour=None, bold=False,
               wrap=None, justify="left", width=None):
        label = tk.Label(parent, text=text, bg=parent.cget("bg"),
                         fg=colour or C["text"],
                         font=(FONT, size, "bold" if bold else "normal"),
                         justify=justify, anchor="w", wraplength=wrap or 0,
                         width=width)
        return label

    def _card(self, parent):
        return tk.Frame(parent, bg=C["surface"], highlightthickness=1,
                        highlightbackground=C["line"])

    def _section_title(self, parent, title, subtitle):
        frame = tk.Frame(parent, bg=C["surface"])
        frame.pack(fill="x", padx=18, pady=((12, 0) if self.compact else (18, 0)))
        heading = tk.Frame(frame, bg=C["surface"])
        heading.pack(fill="x", anchor="w")
        tk.Frame(heading, bg=C["gold"], width=3, height=18).pack(side="left", padx=(0, 9))
        self._label(heading, title, 10, C["text"], bold=True).pack(side="left")
        self._label(frame, subtitle, 8, C["muted"]).pack(anchor="w", padx=(12, 0), pady=(4, 0))

    def _button(self, parent, text, command, primary=False, secondary=False, danger=False):
        if primary:
            bg, hover, fg = C["teal"], C["forest_2"], C["white"]
            border = C["teal"]
        elif danger:
            bg, hover, fg = "#40252F", "#59303A", C["red"]
            border = "#70404A"
        elif secondary:
            bg, hover, fg = C["surface_2"], C["sage"], C["text"]
            border = C["line"]
        else:
            bg, hover, fg = C["surface_3"], C["sage"], C["text"]
            border = C["line"]
        button = tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                           activebackground=hover, activeforeground=fg,
                           disabledforeground=C["subtle"], relief="flat", bd=0,
                           font=(FONT, 9, "bold"), padx=14, pady=8 if self.compact else 11,
                           cursor="hand2", highlightthickness=1,
                           highlightbackground=border, highlightcolor=C["gold"])
        button.bind("<Enter>", lambda _e: button.configure(bg=hover) if str(button["state"]) != "disabled" else None)
        button.bind("<Leave>", lambda _e: button.configure(bg=bg) if str(button["state"]) != "disabled" else None)
        button.bind("<ButtonPress-1>", lambda _e: button.configure(relief="sunken") if str(button["state"]) != "disabled" else None)
        button.bind("<ButtonRelease-1>", lambda _e: button.configure(relief="flat") if str(button["state"]) != "disabled" else None)
        return button

    def _pill(self, parent, text, background, foreground):
        return tk.Label(parent, text=text, bg=background, fg=foreground,
                        font=(FONT, 8, "bold"), padx=10, pady=6)

    def _divider(self, parent):
        tk.Frame(parent, bg=C["line"], height=1).pack(
            fill="x", padx=16, pady=((11, 0) if self.compact else (16, 0)))

    def _metric(self, parent, title, variable):
        box = tk.Frame(parent, bg=C["surface_2"], padx=11, pady=9,
                       highlightthickness=1, highlightbackground=C["line"])
        self._label(box, title, 7, C["muted"], bold=True).pack(anchor="w")
        value_label = self._label(box, variable.get(), 16, C["text"], bold=True)
        value_label.pack(anchor="w", pady=(2, 0))
        value_label.configure(textvariable=variable)
        return box

    def _compact_score_card(self, parent, title, variable, accent):
        """Compact two-up score tile, sized for laptop-height windows."""
        tint = C["gold_dark"] if accent == C["gold"] else C["teal_dark"]
        box = tk.Frame(parent, bg=tint, padx=9, pady=8,
                       highlightthickness=1, highlightbackground=C["line"])
        row = tk.Frame(box, bg=tint)
        row.pack(fill="x")
        tk.Frame(row, bg=accent, width=3, height=12).pack(side="left", padx=(0, 6))
        self._label(row, title, 8, accent, bold=True).pack(side="left")
        score = self._label(box, variable.get(), 22, C["text"], bold=True)
        score.pack(anchor="w", pady=(3, 0))
        score.configure(textvariable=variable)
        return box

    def _score_card(self, parent, title, subtitle, variable, accent):
        warm = C["gold_dark"] if accent == C["gold"] else C["teal_dark"]
        box = tk.Frame(parent, bg=warm, padx=12, pady=10,
                       highlightthickness=1, highlightbackground=C["line"])
        accent_bar = tk.Frame(box, bg=accent, width=4)
        accent_bar.pack(side="left", fill="y", padx=(0, 11))
        content = tk.Frame(box, bg=warm)
        content.pack(side="left", fill="x", expand=True)
        row = tk.Frame(content, bg=warm)
        row.pack(fill="x")
        self._label(row, title, 9, accent, bold=True).pack(side="left")
        self._label(row, subtitle, 8, C["muted"]).pack(side="left", padx=(8, 0))
        score = self._label(content, variable.get(), 25, C["text"], bold=True)
        score.pack(anchor="w", pady=(2, 0))
        score.configure(textvariable=variable)
        return box

    def _legend_dot(self, parent, colour, text):
        frame = tk.Frame(parent, bg=C["surface"])
        dot = tk.Canvas(frame, width=12, height=12, bg=C["surface"], highlightthickness=0)
        dot.pack(side="left", padx=(0, 6))
        dot.create_oval(1, 1, 11, 11, fill=colour, outline=colour)
        self._label(frame, text, 8, C["muted"]).pack(side="left")
        return frame

    def start_new_game(self, initial=False):
        if self.ai_thinking:
            return
        if self.board_var.get() == "Full 5 × 5 board":
            self.state = a1_state.State([[1] * 5 for _ in range(5)])
        else:
            self.state = a3_game.s1_board()
        self.scores = [100, 100]
        self.current_turn = 0
        self.move_count = 0
        self.time_used = [0.0, 0.0]
        self.game_over = False
        self.ai_thinking = False
        self.pending_letter = None
        self.pending_confidence = None
        self.pending_source = ""
        self.pending_elapsed = 0.0
        self.pending_is_legal = False
        self.pending_description = "Capture a sign to preview your move."
        self.last_move_letter = None
        self.last_move_result = ""
        self.result_var.set("READY TO PLAY")
        self.history_path = None
        self.history = {
            "players": ["You", "D07"],
            "start_board": [row.copy() for row in self.state.grid],
            "time_limit": None,
            "turns": [],
        }
        self.move_list.delete(0, tk.END) if hasattr(self, "move_list") else None
        self._clear_prediction()
        self._refresh_all()
        self.status_var.set("Your move. Select an active cell or recognise an ASL sign.")
        if not initial:
            self._append_log("New match started", C["teal"])

    def _refresh_all(self):
        self.you_score_var.set(str(self.scores[0]))
        self.ai_score_var.set(str(self.scores[1]))
        self.move_var.set(f"{self.move_count:02d}")
        active = sum(1 for row in self.state.grid for value in row if value > 0)
        self.active_var.set(f"{active:02d}")
        self.region_var.set(f"{self.state.numRegions():02d}")
        self.hinger_cells = {
            (row, col) for row in range(5) for col in range(5)
            if self.state.grid[row][col] > 0 and self.state.is_hinger(row, col)
        }
        self.hinger_var.set(f"{len(self.hinger_cells):02d}")
        if self.current_turn == 0:
            self.turn_var.set("YOUR TURN")
            self.turn_badge.configure(text="YOUR TURN", bg=C["teal_dark"], fg=C["teal"])
        else:
            self.turn_var.set("D07 THINKING")
            self.turn_badge.configure(text="D07 THINKING", bg=C["gold_dark"], fg=C["gold"])
        self._draw_board()

    @staticmethod
    def _rounded_rect(canvas, x1, y1, x2, y2, radius, *, fill, outline, width=1, tags=None):
        """Canvas rounded rectangle drawn as a smoothed polygon."""
        r = max(3, min(radius, (x2-x1)/2, (y2-y1)/2))
        points = [
            x1+r, y1, x2-r, y1, x2, y1, x2, y1+r,
            x2, y2-r, x2, y2, x2-r, y2, x1+r, y2,
            x1, y2, x1, y2-r, x1, y1+r, x1, y1,
        ]
        return canvas.create_polygon(points, smooth=True, splinesteps=18,
                                     fill=fill, outline=outline, width=width, tags=tags)

    def _draw_board(self, hover=None):
        if not hasattr(self, "board_canvas") or self.state is None:
            return
        canvas = self.board_canvas
        canvas.delete("all")
        self.cell_boxes = []
        width = max(canvas.winfo_width(), 320)
        height = max(canvas.winfo_height(), 320)
        gap = max(6, min(9, width * 0.015))
        cell = min((width - 60 - gap * 4) / 5,
                   (height - 60 - gap * 4) / 5)
        total = cell * 5 + gap * 4
        left = (width - total) / 2
        top = (height - total) / 2

        # Soft sage board mat; tiles have a paper-like lift and clean spacing.
        self._rounded_rect(canvas, left - 15, top - 15,
                           left + total + 15, top + total + 15,
                           20, fill="#151F33", outline="#2B3A56", width=1)
        canvas.create_text(left + 2, top - 10, text="PLAYING FIELD  /  5 × 5",
                           anchor="w", fill=C["muted"], font=(FONT, 7, "bold"))

        for row in range(5):
            for col in range(5):
                letter = self.state.ref[row][col]
                value = self.state.grid[row][col]
                x1 = left + col * (cell + gap)
                y1 = top + row * (cell + gap)
                x2, y2 = x1 + cell, y1 + cell
                active = value > 0
                is_hinger = active and (row, col) in self.hinger_cells
                is_last = letter == self.last_move_letter
                is_hover = (hover == letter and active and self.current_turn == 0
                            and not self.game_over and not self.ai_thinking)

                # A subtle shadow makes the board feel tactile without heavy effects.
                self._rounded_rect(canvas, x1 + 1, y1 + 4, x2 + 1, y2 + 4, 13,
                                   fill=C["shadow"], outline=C["shadow"], width=1)
                if not active:
                    fill, outline, fg, sub = "#202B40", "#34415A", "#8B9AB4", "CLEARED"
                elif is_hinger:
                    fill, outline, fg, sub = "#493820", C["gold"], "#FFE1AD", "+100 HINGER"
                else:
                    fill, outline, fg, sub = "#1B3C3D", "#34796F", "#D9FFF5", "ACTIVE"
                if is_hover:
                    fill = "#24544F" if not is_hinger else "#604A2B"
                    outline = C["teal"]
                if is_last:
                    outline = C["forest"]
                if is_hinger and self._pulse_on:
                    outline = "#E3B95F"
                border_width = 2 if is_hover or is_last or is_hinger else 1
                self._rounded_rect(canvas, x1, y1, x2, y2, 13,
                                   fill=fill, outline=outline, width=border_width)

                # Upper corner indicator and last-move marker.
                if active:
                    dot_colour = C["gold"] if is_hinger else C["teal"]
                    canvas.create_oval(x1 + 11, y1 + 11, x1 + 18, y1 + 18,
                                       fill=dot_colour, outline=dot_colour)
                if is_last:
                    canvas.create_text(x2 - 13, y1 + 14, text="✓", fill=C["forest"],
                                       font=(FONT, 11, "bold"))
                canvas.create_text((x1 + x2) / 2, y1 + cell * 0.42,
                                   text=letter, fill=fg,
                                   font=(FONT, max(12, min(25, int(cell * 0.245))), "bold"))
                canvas.create_text((x1 + x2) / 2, y1 + cell * 0.76,
                                   text=sub, fill=fg if active else "#9AA69F",
                                   font=(FONT, max(7, int(cell * 0.075)), "bold"))
                if value > 1:
                    canvas.create_oval(x2 - 29, y1 + 8, x2 - 8, y1 + 29,
                                       fill=C["forest"], outline=C["forest"])
                    canvas.create_text(x2 - 18.5, y1 + 18.5, text=str(value),
                                       fill=C["white"], font=(FONT, 8, "bold"))
                self.cell_boxes.append((x1, y1, x2, y2, letter))

    def _pulse_hinger_tiles(self):
        """Subtle alternating Hinger outline makes bonus cells easier to spot."""
        if not self.root.winfo_exists():
            return
        self._pulse_on = not self._pulse_on
        # The board redraw is deliberately slow and low-cost; it only alternates
        # the outline emphasis, not any game state or camera processing.
        if self.hinger_cells and not self.game_over:
            self._draw_board(hover=self.hover_letter)
        self.root.after(850, self._pulse_hinger_tiles)

    def on_board_motion(self, event):
        letter = None
        for x1, y1, x2, y2, name in getattr(self, "cell_boxes", []):
            if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                letter = name
                break
        if letter != getattr(self, "hover_letter", None):
            self.hover_letter = letter
            self._draw_board(hover=letter)

    def on_board_click(self, event):
        if self.game_over or self.current_turn != 0 or self.ai_thinking:
            return
        for x1, y1, x2, y2, letter in getattr(self, "cell_boxes", []):
            if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                if self.state.grid[self._row(letter)][self._col(letter)] > 0:
                    self._play_move(0, letter, source="board click")
                else:
                    self.status_var.set(f"{letter} has already been removed. Select an active cell.")
                return

    @staticmethod
    def _row(letter):
        index = ord(letter) - ord("A")
        return index // 5

    @staticmethod
    def _col(letter):
        index = ord(letter) - ord("A")
        return index % 5

    def _play_move(self, player_index, letter, source="manual", elapsed=0.0):
        if self.game_over:
            return
        letter = str(letter).strip().upper()
        other = 1 - player_index
        player_name = "You" if player_index == 0 else "D07"
        self.move_count += 1
        self.time_used[player_index] += max(0.0, elapsed)
        record = {"number": self.move_count, "player": player_name,
                  "move": letter, "seconds": round(elapsed, 3), "legal": False}
        self.history["turns"].append(record)

        if letter == "Z":
            record["legal"] = True
            self._append_log(f"{player_name} played Z  ·  forfeit", C["red"])
            self._finish(winner=other, reason="Z forfeit")
            return

        cell = a3_game.find_cell(self.state, letter) if letter in "ABCDEFGHIJKLMNOPQRSTUVWXY" else None
        if cell is None or self.state.grid[cell[0]][cell[1]] <= 0:
            self._append_log(f"{player_name} played {letter}  ·  illegal move", C["red"])
            self._finish(winner=other, reason=f"Illegal move: {letter}")
            return

        row, col = cell
        cost = self.state.move_cost(row, col)
        bonus = self.state.move_bonus(row, col)
        self.state.move(letter)
        self.scores[player_index] = self.scores[player_index] - cost + bonus
        record.update({"legal": True, "cost": cost, "bonus": bonus,
                       "scores": self.scores.copy(), "source": source})
        self.last_move_letter = letter
        self.last_move_result = f"{letter}  ·  cost {cost}  ·  bonus {bonus}"
        detail = f"{player_name} played {letter}  ·  −{cost}"
        detail += f"  ·  +{bonus} Hinger" if bonus else ""
        self._append_log(detail, C["gold"] if bonus else C["muted"])
        self._clear_prediction()
        self._refresh_all()

        if not any(value > 0 for row_values in self.state.grid for value in row_values):
            if self.scores[0] == self.scores[1]:
                self._finish(winner=None, reason="Board cleared — draw")
            else:
                self._finish(winner=0 if self.scores[0] > self.scores[1] else 1,
                             reason="Board cleared")
            return

        self.current_turn = other
        self._refresh_all()
        if self.current_turn == 1:
            self.status_var.set("D07 is evaluating the board and selecting its move…")
            self.root.after(220, self._start_ai_turn)
        else:
            self.status_var.set("Your turn. Select a highlighted cell or recognise an ASL sign.")

    def _start_ai_turn(self):
        if self.game_over or self.current_turn != 1 or self.ai_thinking:
            return
        self.ai_thinking = True
        self._refresh_all()
        self.status_var.set("D07 is thinking. The board is locked until its move is ready.")
        snapshot = a1_state.State([row.copy() for row in self.state.grid])
        strategy_name = self.strategy_var.get()
        strategy = {
            "Alpha-Beta": a2_agent.Mode.ALPHABETA,
            "Minimax": a2_agent.Mode.MINIMAX,
            "Monte Carlo Tree Search": a2_agent.Mode.MCTS,
        }.get(strategy_name, a2_agent.Mode.ALPHABETA)
        start_time = time.perf_counter()

        def worker():
            try:
                agent = a2_agent.Agent("D07", strategy)
                move = agent.next_move(snapshot, strategy)
                self.worker_queue.put(("ai", move, time.perf_counter() - start_time, None))
            except Exception as exc:  # surface background errors in the GUI
                self.worker_queue.put(("ai", None, time.perf_counter() - start_time, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_result(self, move, elapsed, error):
        self.ai_thinking = False
        if error is not None:
            self.current_turn = 1
            self._refresh_all()
            self.status_var.set(f"AI error: {error}")
            messagebox.showerror("AI move failed", str(error), parent=self.root)
            return
        if move is None:
            self._finish(winner=0 if self.scores[0] >= self.scores[1] else 1,
                         reason="D07 has no legal moves")
            return
        self._play_move(1, move, source="AI", elapsed=elapsed)

    # -------------------------------------------------------------- ASL

    def _get_recogniser(self):
        if self.recogniser is None:
            self.recogniser = a3_advGame.ASLRecogniser(preview=False)
        return self.recogniser

    def start_camera(self):
        if self.camera_running:
            return
        try:
            # DirectShow is often the most reliable backend for built-in webcams
            # on Windows; fall back to OpenCV auto-detection if it is unavailable.
            self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.camera.isOpened():
                self.camera.release()
                self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                self.camera.release()
                self.camera = None
                raise RuntimeError("Could not open webcam 0. Check Windows camera permissions or try another camera index.")
            self.camera_running = True
            self.preview_hint_var.set("Camera connected")
            if hasattr(self, "camera_status_pill"):
                self.camera_status_pill.configure(text="●  CAMERA LIVE", bg=C["teal_dark"], fg=C["teal"])
            self.camera_view.configure(text="", image="")
            self.status_var.set("Camera ready. Hold one ASL sign clearly in view, then capture it.")
            self._update_camera_frame()
        except Exception as exc:
            messagebox.showerror("Camera unavailable", str(exc), parent=self.root)
            self.status_var.set("Camera unavailable. You can import a hand-sign image instead.")

    def _update_camera_frame(self):
        if not self.camera_running or self.camera is None:
            return
        ok, frame = self.camera.read()
        if ok and frame is not None:
            self.camera_frame = frame.copy()
            preview = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            width = max(self.camera_view.winfo_width(), 260)
            height = max(self.camera_view.winfo_height(), 180)
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            self.camera_photo = ImageTk.PhotoImage(image)
            self.camera_view.configure(image=self.camera_photo, text="")
        else:
            self.preview_hint_var.set("Waiting for camera frame…")
        self.camera_job = self.root.after(33, self._update_camera_frame)

    def stop_camera(self):
        self.camera_running = False
        if self.camera_job is not None:
            try:
                self.root.after_cancel(self.camera_job)
            except tk.TclError:
                pass
            self.camera_job = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.camera_frame = None
        self.camera_photo = None
        if hasattr(self, "camera_view"):
            self.camera_view.configure(image="", text="CAMERA OFF\n\nStart the camera to preview\nyour hand sign here.")
        self.preview_hint_var.set("Camera is off")
        if hasattr(self, "camera_status_pill"):
            self.camera_status_pill.configure(text="●  CAMERA OFF", bg=C["surface_3"], fg=C["muted"])

    def recognise_camera(self):
        if self.game_over or self.current_turn != 0:
            self.status_var.set("ASL input is available during your turn.")
            return
        if self.camera_frame is None:
            messagebox.showinfo("Start the camera", "Start the camera and position your hand before capturing a sign.", parent=self.root)
            return
        frame = self.camera_frame.copy()
        if self.mirror_input_var.get():
            frame = cv2.flip(frame, 1)
        self._recognise_in_background(frame=frame)

    def recognise_image(self):
        if self.game_over or self.current_turn != 0:
            self.status_var.set("ASL input is available during your turn.")
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Choose an ASL hand-sign image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if path:
            self._recognise_in_background(path=path)

    def _recognise_in_background(self, frame=None, path=None):
        if self.recognition_busy:
            return
        self.recognition_busy = True
        self._clear_prediction()
        self._set_prediction_controls(False)
        self.status_var.set("Loading the ASL recogniser and analysing the hand sign…")
        started = time.perf_counter()

        def worker():
            try:
                recogniser = self._get_recogniser()
                if path:
                    result = recogniser.recognise_file(path)
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = recogniser.recognise_rgb(rgb, source="camera")
                self.worker_queue.put(("recognition", result,
                                       time.perf_counter() - started, None))
            except Exception as exc:
                self.worker_queue.put(("recognition", None,
                                       time.perf_counter() - started, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_recognition_result(self, result, elapsed, error):
        self.recognition_busy = False
        if error is not None:
            self._clear_prediction()
            self.status_var.set(f"Recognition failed: {error}")
            messagebox.showwarning("ASL recognition", str(error), parent=self.root)
            return

        self.pending_letter = result.letter
        self.pending_confidence = result.confidence
        self.pending_source = result.source
        self.pending_elapsed = elapsed
        self.predicted_var.set(result.letter)

        if result.confidence is None:
            percent = 0
            confidence_text = "Confidence unavailable"
        else:
            percent = max(0, min(100, int(result.confidence * 100)))
            confidence_text = f"{percent}% confidence"
        self.confidence_var.set(confidence_text)
        self.confidence_label.configure(text=confidence_text)
        self.confidence_bar.configure(value=percent)

        # Validate before allowing the player to commit a recognised move.
        # This prevents a stale/cleared cell from accidentally ending the match.
        letter = result.letter.upper()
        if letter == "Z":
            self.pending_is_legal = True
            self.pending_description = "Z ends the match and makes the player who plays it lose."
            self.confirm_button.configure(text="CONFIRM\nFORFEIT")
            self.prediction_detail_var.set(self.pending_description)
            self.prediction_letter.configure(fg=C["red"])
            self.status_var.set("Z recognised. Confirm only if you intend to forfeit the match.")
        else:
            cell = a3_game.find_cell(self.state, letter) if letter in "ABCDEFGHIJKLMNOPQRSTUVWXY" else None
            if cell is None:
                self.pending_is_legal = False
                self.pending_description = f"{letter} is not a playable board cell. Please recognise another sign."
            elif self.state.grid[cell[0]][cell[1]] <= 0:
                self.pending_is_legal = False
                self.pending_description = f"{letter} has already been cleared. This move cannot be played."
            else:
                row, col = cell
                cost = self.state.move_cost(row, col)
                bonus = self.state.move_bonus(row, col)
                self.pending_is_legal = True
                self.pending_description = (
                    f"Cell {letter}  ·  cost {cost}" + ("  ·  +100 Hinger bonus" if bonus else "  ·  no bonus"))
            self.prediction_detail_var.set(self.pending_description)
            self.confirm_button.configure(text=f"CONFIRM\nMOVE {letter}")
            if self.pending_is_legal:
                self.prediction_letter.configure(fg=C["teal"])
                if result.confidence is not None and result.confidence < 0.5:
                    self.status_var.set(f"Low confidence ({percent}%). Check the sign, then confirm or retry.")
                else:
                    self.status_var.set(f"{letter} recognised. Review the move details, then confirm to play.")
            else:
                self.prediction_letter.configure(fg=C["red"])
                self.status_var.set(self.pending_description)

        self._set_prediction_controls(self.pending_is_legal)

    def confirm_recognition(self):
        if self.pending_letter is None or self.current_turn != 0 or self.game_over:
            self.status_var.set("Wait for a recognised sign before confirming a move.")
            return
        if not self.pending_is_legal:
            messagebox.showwarning("Move unavailable", self.pending_description, parent=self.root)
            return
        letter = self.pending_letter.upper()
        if letter == "Z":
            if not messagebox.askyesno(
                "Confirm forfeit",
                "You recognised Z. Playing Z ends the game and you lose.\n\nDo you want to forfeit?",
                parent=self.root):
                return
        elif self.pending_confidence is not None and self.pending_confidence < 0.5:
            if not messagebox.askyesno(
                "Low-confidence recognition",
                f"The model is only {self.pending_confidence:.0%} confident that the sign is {letter}.\n\nPlay {letter} anyway?",
                parent=self.root):
                return
        source = "ASL camera" if self.pending_source == "camera" else "ASL image"
        self._play_move(0, letter, source=source, elapsed=self.pending_elapsed)

    def retry_recognition(self):
        self._clear_prediction()
        self.status_var.set("Prediction cleared. Capture another sign or choose a cell on the board.")

    def _set_prediction_controls(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        if hasattr(self, "confirm_button"):
            if enabled:
                self.confirm_button.configure(
                    state=tk.NORMAL, bg=C["teal"], fg=C["forest"],
                    activebackground=C["teal_glow"], activeforeground=C["forest"])
            else:
                self.confirm_button.configure(
                    state=tk.DISABLED, bg=C["surface_3"], fg=C["subtle"],
                    disabledforeground=C["subtle"], activebackground=C["surface_3"])
            self.retry_button.configure(state=tk.NORMAL if self.pending_letter else tk.DISABLED)

    def _clear_prediction(self):
        self.pending_letter = None
        self.pending_confidence = None
        self.pending_source = ""
        self.pending_elapsed = 0.0
        self.pending_is_legal = False
        self.pending_description = "Capture a sign to preview your move."
        if hasattr(self, "predicted_var"):
            self.predicted_var.set("—")
            self.confidence_var.set("No prediction yet")
            self.prediction_detail_var.set(self.pending_description)
            if hasattr(self, "confidence_label"):
                self.confidence_label.configure(text="No prediction yet")
            if hasattr(self, "confidence_bar"):
                self.confidence_bar.configure(value=0)
            if hasattr(self, "prediction_letter"):
                self.prediction_letter.configure(fg=C["teal"])
            if hasattr(self, "confirm_button"):
                self.confirm_button.configure(text="CONFIRM\nMOVE")
        self._set_prediction_controls(False)

    def _mirror_changed(self):
        self.status_var.set("Mirror correction applies to the next captured frame.")

    # ----------------------------------------------------------- Match data

    def _append_log(self, text, colour=None):
        if not hasattr(self, "move_list"):
            return
        self.move_list.insert(tk.END, f"{len(self.history['turns']):02d}   {text}")
        self.move_list.itemconfig(tk.END, fg=colour or C["text"])
        self.move_list.see(tk.END)

    def _finish(self, winner, reason):
        self.game_over = True
        self.ai_thinking = False
        self.pending_letter = None
        if winner is None:
            self.result_var.set("MATCH DRAWN")
            status = f"Draw — both players finished on {self.scores[0]} points."
            result = None
            accent = C["blue"]
        else:
            name = "You" if winner == 0 else "D07"
            self.result_var.set(f"{name.upper()} WINS")
            status = f"{name} wins with {self.scores[winner]} points.  {reason}."
            result = (name, self.scores[winner])
            accent = C["teal"] if winner == 0 else C["gold"]
        self._append_log(self.result_var.get(), accent)
        self.history.update({
            "moves": "".join(t["move"] for t in self.history["turns"] if t["legal"]),
            "total_moves": self.move_count,
            "time_used": {"You": round(self.time_used[0], 3), "D07": round(self.time_used[1], 3)},
            "final_scores": {"You": self.scores[0], "D07": self.scores[1]},
            "result": {"winner": result[0] if result else None,
                       "score": result[1] if result else None, "reason": reason},
        })
        self._auto_save_history()
        self._refresh_all()
        self.status_var.set(status)
        messagebox.showinfo("Match complete", f"{self.result_var.get()}\n\nYou: {self.scores[0]}     D07: {self.scores[1]}\n\n{reason}", parent=self.root)

    def _auto_save_history(self):
        try:
            folder = BASE / "game_history"
            folder.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = folder / f"hinger_{stamp}.json"
            a3_game.save_history(self.history, path)
            self.history_path = path
            self.status_var.set(f"Match history saved: {path.name}")
        except Exception as exc:
            self.status_var.set(f"Match ended, but history could not be saved: {exc}")

    def save_history_now(self):
        if not self.history or not self.history["turns"]:
            messagebox.showinfo("No moves yet", "Play at least one move before saving a match history.", parent=self.root)
            return
        if not self.game_over:
            # Save a snapshot of the moves made so far without changing the
            # live match. Replay files represent completed games, so save only
            # when the match finishes; live save is a diagnostic JSON snapshot.
            data = dict(self.history)
            data["moves"] = "".join(t["move"] for t in self.history["turns"] if t["legal"])
            data["total_moves"] = self.move_count
            data["time_used"] = {"You": round(self.time_used[0], 3), "D07": round(self.time_used[1], 3)}
            data["final_scores"] = {"You": self.scores[0], "D07": self.scores[1]}
            data["result"] = {"winner": None, "score": None, "reason": "snapshot — match in progress"}
            path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                                initialfile="hinger_history.json",
                                                filetypes=[("JSON history", "*.json")])
            if path:
                a3_game.save_history(data, path)
                self.status_var.set(f"Saved match snapshot: {Path(path).name}")
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                            initialfile="hinger_history.json",
                                            filetypes=[("JSON history", "*.json")])
        if path:
            a3_game.save_history(self.history, path)
            self.history_path = Path(path)
            self.status_var.set(f"Saved match history: {Path(path).name}")

    # -------------------------------------------------------- Worker events

    def _poll_worker_queue(self):
        try:
            while True:
                event = self.worker_queue.get_nowait()
                if event[0] == "ai":
                    self._on_ai_result(event[1], event[2], event[3])
                elif event[0] == "recognition":
                    self._on_recognition_result(event[1], event[2], event[3])
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(100, self._poll_worker_queue)

    # --------------------------------------------------------------- Close

    def forfeit_human(self):
        if self.game_over or self.current_turn != 0 or self.ai_thinking:
            return
        if messagebox.askyesno("Forfeit match", "Playing Z ends the game and makes you lose. Continue?", parent=self.root):
            self._play_move(0, "Z", source="forfeit")

    def on_close(self):
        self.stop_camera()
        if self.recogniser is not None:
            try:
                self.recogniser.close()
            except Exception:
                pass
            self.recogniser = None
        self.root.destroy()


def main():
    root = tk.Tk()
    HingerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

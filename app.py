import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
import webbrowser
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import random
import os
import ctypes
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import NearestNeighbors 

MAX_LIKES = 500

def enable_windows_dpi_awareness():
    if os.name != "nt":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass

def load_custom_font(font_path):
    if not os.path.exists(font_path):
        return "Segoe UI"
    try:
        ctypes.windll.gdi32.AddFontResourceExW(font_path, 0x10, 0)
        return "Mulish"
    except Exception:
        return "Segoe UI"

FONT_FILENAME = "Mulish-VariableFont_wght.ttf"
FONT_NAME = load_custom_font(FONT_FILENAME)

BG_COLOR = "#F3F6FA"
PANEL_COLOR = "#FFFFFF"
ACCENT_COLOR = "#2563EB"
TEXT_COLOR = "#172033"
TEXT_SEC_COLOR = "#617086"
SUCCESS_COLOR = "#0F9D8A"
WARNING_COLOR = "#2F80ED"
DANGER_COLOR = "#D95D55"
LINK_COLOR = "#0F9D8A"
ENTRY_BG = "#EAF0F7"

FONT_MAIN = (FONT_NAME, 11)
FONT_BOLD = (FONT_NAME, 11, "bold")
FONT_HEADER = (FONT_NAME, 24, "bold")
FONT_SUB = (FONT_NAME, 13)

class ModernCheckbutton(tk.Canvas):
    def __init__(self, parent, variable, command=None, bg=PANEL_COLOR, active_color=ACCENT_COLOR):
        super().__init__(parent, width=24, height=24, bg=bg, highlightthickness=0, cursor="hand2")
        self.var = variable
        self.command = command
        self.bg = bg
        self.active_color = active_color
        self.draw()
        self.bind("<Button-1>", self.toggle)
        self._trace_cb_name = self.var.trace_add("write", lambda *args: self.update_state())
        self.bind("<Destroy>", self.on_destroy)

    def on_destroy(self, event):
        try:
            self.var.trace_remove("write", self._trace_cb_name)
        except Exception:
            pass

    def draw(self):
        try:
            self.delete("all")
            if self.var.get():
                self.create_rectangle(2, 2, 22, 22, fill=self.active_color, outline=self.active_color, width=0)
                self.create_line(6, 12, 10, 16, 18, 8, fill="white", width=2, capstyle="round", joinstyle="round")
            else:
                self.create_rectangle(2, 2, 22, 22, fill=self.bg, outline="#9AA8B8", width=2)
        except tk.TclError:
            pass

    def toggle(self, event=None):
        new_state = not self.var.get()
        self.var.set(new_state)
        if self.command:
            self.command()

    def update_state(self):
        self.draw()

def load_data(filename='Spotify-2000.csv'):
    try:
        if not os.path.exists(filename):
            messagebox.showerror("Помилка", f"Файл {filename} не знайдено!")
            return []
            
        df = pd.read_csv(filename)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        data = []
        for i, r in df.iterrows():
            q = f"{r['Artist']} {r['Title']}".replace(" ", "+")
            
            try:
                energy_val = float(r['Energy']) / 100.0
                dance_val = float(r['Danceability']) / 100.0
                if 'Beats Per Minute (BPM)' in r:
                    bpm_val = float(r['Beats Per Minute (BPM)']) / 200.0
                else:
                    bpm_val = 0.5
                val_val = float(r['Valence']) / 100.0
            except ValueError:
                continue 

            data.append({
                "id": i,
                "artist": str(r['Artist']),
                "title": str(r['Title']),
                "genre": str(r['Top Genre']),
                "energy": energy_val,
                "danceability": dance_val,
                "bpm": bpm_val,
                "valence": val_val,
                "url": f"https://www.youtube.com/results?search_query={q}"
            })
        return data
    except Exception as e:
        messagebox.showerror("Помилка", f"Критична помилка при читанні: {e}")
        return []

raw_data = load_data()

if raw_data:
    genres = [[s['genre']] for s in raw_data]
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_genre = enc.fit_transform(genres)

    num = np.array([[s['energy'], s['danceability'], s['bpm'], s['valence']] for s in raw_data])
    scaler = StandardScaler()
    X_num = scaler.fit_transform(num)

    X = np.hstack((X_genre * 0.75, X_num))
else:
    X = []

class MusicRecommenderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Music Recommender")
        self.root.geometry("1400x800")
        self.root.configure(bg=BG_COLOR)

        self.check_vars = {}
        if raw_data:
            for s in raw_data:
                self.check_vars[s['id']] = tk.BooleanVar()

        self.count = tk.IntVar(value=0)
        self.search_var = tk.StringVar()
        self.library_page = raw_data[:100]

        self.setup_style()
        if raw_data:
            self.build_ui()
        else:
            tk.Label(root, text="Дані не завантажено. Перевірте CSV файл.", fg=TEXT_COLOR, bg=BG_COLOR).pack()

    def setup_style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure(".", background=BG_COLOR, foreground=TEXT_COLOR, font=FONT_MAIN)
        s.configure("Panel.TFrame", background=PANEL_COLOR, borderwidth=0)
        s.configure("Header.TLabel", font=FONT_HEADER, background=BG_COLOR, foreground=ACCENT_COLOR)
        s.configure("Sub.TLabel", font=FONT_SUB, background=PANEL_COLOR, foreground=TEXT_SEC_COLOR)
        s.configure("Big.TButton", font=(FONT_NAME, 13, "bold"), background=ACCENT_COLOR, foreground="white", borderwidth=0, padding=(16, 9), focuscolor=BG_COLOR)
        s.map("Big.TButton", background=[("active", "#3B82F6"), ("pressed", "#1D4ED8")])
        s.configure("Small.TButton", font=(FONT_NAME, 10, "bold"), background="#DCE7F5", foreground="#24405F", borderwidth=0, padding=(10, 6), focuscolor=PANEL_COLOR)
        s.map("Small.TButton", background=[("active", "#C7D9EF"), ("pressed", "#B4CBE6")])
        s.configure("Treeview", background=PANEL_COLOR, fieldbackground=PANEL_COLOR, foreground=TEXT_COLOR, rowheight=42, borderwidth=0, font=(FONT_NAME, 11))
        s.configure("Treeview.Heading", background="#E5EDF6", foreground="#405570", font=(FONT_NAME, 11, "bold"), borderwidth=0, padding=(8, 9))
        s.map("Treeview", background=[("selected", "#D9E7FA")], foreground=[("selected", TEXT_COLOR)])

    def build_ui(self):
        header_frame = tk.Frame(self.root, bg=BG_COLOR)
        header_frame.pack(fill="x", padx=20, pady=(20, 10))
        ttk.Label(header_frame, text="🎵 AI Music Recommender", style="Header.TLabel").pack(side="left")
        self.count_lbl = tk.Label(header_frame, text="Обрано: 0", bg=BG_COLOR, fg=TEXT_SEC_COLOR, font=FONT_SUB)
        self.count_lbl.pack(side="right", anchor="s")

        main = tk.Frame(self.root, bg=BG_COLOR)
        main.pack(fill="both", expand=True, padx=20, pady=10)

        # Left Panel
        left = ttk.Frame(main, style="Panel.TFrame")
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # 1. Tools
        l_tools = tk.Frame(left, bg=PANEL_COLOR, pady=10, padx=15)
        l_tools.pack(fill="x")
        library_title = tk.Frame(l_tools, bg=PANEL_COLOR)
        library_title.pack(side="left")
        ttk.Label(library_title, text="Бібліотека пісень", style="Sub.TLabel").pack(anchor="w")
        self.library_status_lbl = tk.Label(
            library_title,
            text=f"Показано {len(self.library_page)} із {len(raw_data)} треків",
            bg=PANEL_COLOR,
            fg=TEXT_SEC_COLOR,
            font=(FONT_NAME, 9)
        )
        self.library_status_lbl.pack(anchor="w", pady=(2, 0))
        ttk.Button(l_tools, text="↻ Оновити", style="Small.TButton", command=self.refresh_music_list).pack(side="right", padx=5)
        ttk.Button(l_tools, text="🎲 Випадково", style="Small.TButton", command=self.select_random).pack(side="right", padx=5)
        ttk.Button(l_tools, text="✖ Очистити", style="Small.TButton", command=self.clear_selection).pack(side="right")

        # 2. Search
        search_frame = tk.Frame(left, bg=PANEL_COLOR, pady=5, padx=15)
        search_frame.pack(fill="x")
        tk.Label(search_frame, text="Пошук по всій бібліотеці", bg=PANEL_COLOR, fg=TEXT_SEC_COLOR,
             font=(FONT_NAME, 9)).pack(anchor="w", pady=(0, 3))
        search_entry = tk.Entry(search_frame, textvariable=self.search_var, bg=ENTRY_BG, fg=TEXT_COLOR,
                    insertbackground=ACCENT_COLOR, font=(FONT_NAME, 11), relief="flat", bd=7)
        search_entry.pack(fill="x", ipady=3)
        search_entry.bind("<KeyRelease>", self.filter_list)
        
        self.search_placeholder = "🔍 Пошук..."
        search_entry.insert(0, self.search_placeholder)
        search_entry.configure(fg=TEXT_SEC_COLOR)
        search_entry.bind("<FocusIn>", lambda e: search_entry.delete(0, "end") if search_entry.get() == self.search_placeholder else None)
        search_entry.bind("<FocusIn>", lambda e: search_entry.configure(fg=TEXT_COLOR), add="+")

        # 3. Selected List
        sel_frame = tk.Frame(left, bg=PANEL_COLOR, pady=10, padx=15)
        sel_frame.pack(side="bottom", fill="x")
        ttk.Label(sel_frame, text="📋 Обрані треки:", style="Sub.TLabel").pack(anchor="w")
        self.sel_listbox = tk.Listbox(sel_frame, height=5, bg=ENTRY_BG, fg=TEXT_COLOR, bd=0, highlightthickness=0, font=(FONT_NAME, 10), selectbackground="#BFD5F0", selectforeground=TEXT_COLOR)
        self.sel_listbox.pack(fill="x", pady=5)

        # 4. Main List
        canvas_frame = tk.Frame(left, bg=PANEL_COLOR)
        canvas_frame.pack(fill="both", expand=True, pady=(5,0))
        canvas = tk.Canvas(canvas_frame, bg=PANEL_COLOR, highlightthickness=0)
        sc = ttk.Scrollbar(canvas_frame, command=canvas.yview, orient="vertical")
        self.scroll_frame = ttk.Frame(canvas, style="Panel.TFrame")
        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        self.list_window = canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(self.list_window, width=event.width))
        canvas.configure(yscrollcommand=sc.set)
        canvas.pack(side="left", fill="both", expand=True, padx=5)
        sc.pack(side="right", fill="y")
        canvas.bind_all("<MouseWheel>", lambda event: canvas.yview_scroll(int(-1*(event.delta/120)), "units"))
        self.populate_music_list(self.library_page)

        right = ttk.Frame(main, style="Panel.TFrame")
        right.pack(side="right", fill="both", expand=True, padx=(10, 0))
        r_ctrl_frame = tk.Frame(right, bg=PANEL_COLOR, pady=15, padx=15)
        r_ctrl_frame.pack(fill="x")

        tk.Label(r_ctrl_frame, text="Епохи:", bg=PANEL_COLOR, fg=TEXT_SEC_COLOR, font=(FONT_NAME, 10)).pack(side="left", padx=(0, 5))
        self.epochs_var = tk.StringVar(value="300")
        entry_epochs = tk.Entry(r_ctrl_frame, textvariable=self.epochs_var, width=5, bg=ENTRY_BG, fg=TEXT_COLOR, insertbackground=ACCENT_COLOR, relief="flat", font=(FONT_NAME, 10))
        entry_epochs.pack(side="left", padx=(0, 15))

        ttk.Button(r_ctrl_frame, text="⚡ РЕКОМЕНДУВАТИ", style="Big.TButton", command=self.run).pack(side="left", fill="x", expand=True, ipady=5)

        tree_frame = tk.Frame(right, bg=BG_COLOR)
        tree_frame.pack(fill="both", expand=True, padx=15, pady=15)
        
        columns = ("track", "match", "progress", "info", "reason_detail")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=20)
        
        self.tree.heading("track", text="Трек", anchor="w")
        self.tree.heading("match", text="Схожість", anchor="center")
        self.tree.heading("progress", text="", anchor="w")
        self.tree.heading("info", text="Інфо", anchor="w")
        self.tree.heading("reason_detail", text="Причина", anchor="w")
        
        self.tree.column("track", width=250, anchor="w")
        self.tree.column("match", width=70, anchor="center")
        self.tree.column("progress", width=100, anchor="w")
        self.tree.column("info", width=150, anchor="w")
        self.tree.column("reason_detail", width=150, anchor="w")
        self.tree.tag_configure("high", foreground=SUCCESS_COLOR)
        self.tree.tag_configure("medium", foreground=WARNING_COLOR)
        self.tree.tag_configure("low", foreground=TEXT_SEC_COLOR)
        
        tree_sc = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_sc.set)
        self.tree.pack(side="left", fill="both", expand=True)
        tree_sc.pack(side="right", fill="y")

    def populate_music_list(self, data):
        for widget in self.scroll_frame.winfo_children(): widget.destroy()
        self.library_status_lbl.config(text=f"Показано {len(data)} із {len(raw_data)} треків")
        sorted_data = sorted(data, key=lambda song: (
            song['genre'].lower(), song['artist'].lower(), song['title'].lower()
        ))
        current_genre = None
        for song in sorted_data:
            if song['genre'] != current_genre:
                current_genre = song['genre']
                tk.Label(
                    self.scroll_frame,
                    text=current_genre.upper(),
                    font=(FONT_NAME, 9, "bold"),
                    bg=PANEL_COLOR,
                    fg=ACCENT_COLOR,
                    anchor="w"
                ).pack(fill="x", padx=10, pady=(12, 4))
            self.create_track_row(self.scroll_frame, song)

    def filter_list(self, event=None):
        query = self.search_var.get().lower()
        if query == self.search_placeholder.lower() or not query:
            self.populate_music_list(self.library_page)
            return
        filtered = [s for s in raw_data if query in s['title'].lower() or query in s['artist'].lower()]
        self.populate_music_list(filtered[:50])

    def create_track_row(self, parent, song_data):
        row = tk.Frame(parent, bg=PANEL_COLOR, pady=8)
        row.pack(fill="x", padx=10)
        row.bind("<Enter>", lambda event: self.set_track_row_color(row, "#F0F5FB"))
        row.bind("<Leave>", lambda event: self.set_track_row_color(row, PANEL_COLOR))
        var = self.check_vars[song_data['id']]
        if len(var.trace_info()) == 0: var.trace_add("write", self.update_count)
        ModernCheckbutton(row, variable=var, bg=PANEL_COLOR, active_color=ACCENT_COLOR).pack(side="left", padx=(0, 10))
        tk.Button(row, text="▶", font=("Arial", 10), bg=PANEL_COLOR, fg=LINK_COLOR, activebackground="#DDF4EF", activeforeground=LINK_COLOR, bd=0, cursor="hand2",
                  command=lambda u=song_data['url']: webbrowser.open(u)).pack(side="left", padx=5)
        info = tk.Frame(row, bg=PANEL_COLOR)
        info.pack(side="left", fill="x", expand=True, padx=5)
        tk.Label(info, text=song_data['title'], font=(FONT_NAME, 11, "bold"), bg=PANEL_COLOR, fg=TEXT_COLOR, anchor="w").pack(fill="x")
        tk.Label(info, text=song_data['artist'], font=(FONT_NAME, 10), bg=PANEL_COLOR, fg=TEXT_SEC_COLOR, anchor="w").pack(fill="x")
        tk.Frame(parent, bg="#E1E9F2", height=1).pack(fill="x", padx=10)

    def set_track_row_color(self, row, color):
        row.configure(bg=color)
        for child in row.winfo_children():
            child.configure(bg=color)
            if isinstance(child, tk.Frame):
                for nested_child in child.winfo_children():
                    nested_child.configure(bg=color)

    def clear_selection(self):
        for var in self.check_vars.values(): var.set(False)

    def refresh_music_list(self):
        self.library_page = random.sample(raw_data, min(100, len(raw_data)))
        self.search_var.set("")
        self.populate_music_list(self.library_page)

    def select_random(self):
        try:
            target_count = int(self.count.get())
        except Exception:
            target_count = 0

        if target_count <= 0:
            target_count = min(30, len(self.check_vars))

        self.clear_selection()
        ids = list(self.check_vars.keys())
        target_count = min(target_count, len(ids))
        for i in random.sample(ids, target_count):
            self.check_vars[i].set(True)

        self.count_lbl.config(text=f"Обрано: {target_count}")

    def update_count(self, *a):
        c = sum(v.get() for v in self.check_vars.values())
        self.count_lbl.config(text=f"Обрано: {c}")
        self.sel_listbox.delete(0, "end")
        selected_ids = [i for i, var in self.check_vars.items() if var.get()]
        for i in selected_ids:
            if i < len(raw_data):
                song = raw_data[i]
                self.sel_listbox.insert("end", f" • {song['artist']} - {song['title']}")
        if c > MAX_LIKES:
            for v in self.check_vars.values():
                if v.get(): v.set(False); break
            messagebox.showwarning("Ліміт", f"Максимум {MAX_LIKES} пісень")
        self.count.set(c)

    def make_progress_bar(self, percent, length=15):
        filled = int(length * percent / 100)
        return '▓' * filled + '░' * (length - filled)

    def show_brain_map(self, liked_indices, user_vector):
        win = tk.Toplevel(self.root)
        win.title("Мапа музичного простору (PCA)")
        win.geometry("700x600")
        win.configure(bg=BG_COLOR)

        fig = plt.Figure(figsize=(6, 5), dpi=100, facecolor=BG_COLOR)
        ax = fig.add_subplot(111)
        ax.set_facecolor(BG_COLOR)

        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        user_2d = pca.transform(user_vector)

        ax.scatter(X_2d[::5, 0], X_2d[::5, 1], c="#AAB7C4", s=10, alpha=0.7, label="Пісні")
        if liked_indices:
            liked_indices_list = list(liked_indices)
            ax.scatter(X_2d[liked_indices_list, 0], X_2d[liked_indices_list, 1], c=ACCENT_COLOR, s=50, marker="*", label="Твої лайки")
        ax.scatter(user_2d[0, 0], user_2d[0, 1], c=SUCCESS_COLOR, s=150, marker="X", label="Центр смаку")

        ax.legend(facecolor=PANEL_COLOR, labelcolor=TEXT_COLOR)
        ax.set_title("Як ШІ бачить твій смак", color=TEXT_COLOR, fontsize=14)
        ax.tick_params(colors=TEXT_SEC_COLOR)
        
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def run(self):
        user_selected_indices = [i for i, s in enumerate(raw_data) if self.check_vars[s['id']].get()]
        print(f"Обрано {len(user_selected_indices)} пісень для рекомендації")

        if len(user_selected_indices) < 1:
            messagebox.showinfo("Недостатньо даних", "Оберіть хоча б 1 пісню")
            return

        liked_set = set(user_selected_indices)
        if len(liked_set) < 3:
            nbrs = NearestNeighbors(n_neighbors=min(3, len(X) - 1), algorithm='auto').fit(X)
            for idx in user_selected_indices:
                distances, indices = nbrs.kneighbors([X[idx]])
                for neighbor_idx in indices[0][1:]:
                    liked_set.add(int(neighbor_idx))

        liked_indices = sorted(liked_set)
        y = np.zeros(len(X), dtype=int)
        y[liked_indices] = 1

        rng = np.random.RandomState(42)
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]

        if len(pos_idx) == 0:
            messagebox.showinfo("Недостатньо даних", "Для рекомендації потрібні хоча б позитивні треки")
            return

        max_neg_count = max(len(pos_idx) * 4, 200)
        neg_sample_size = min(len(neg_idx), max_neg_count)
        neg_sample = rng.choice(neg_idx, size=neg_sample_size, replace=False)
        balanced_idx = np.concatenate([pos_idx, neg_sample])
        rng.shuffle(balanced_idx)

        X_balanced = X[balanced_idx]
        y_balanced = y[balanced_idx]

        if len(np.unique(y_balanced)) > 1:
            X_train, X_val, y_train, y_val = train_test_split(
                X_balanced,
                y_balanced,
                test_size=0.2,
                random_state=42,
                stratify=y_balanced,
            )
        else:
            X_train, X_val, y_train, y_val = X_balanced, X_balanced[:1], y_balanced, y_balanced[:1]

        print(f"Навчаю модель на {len(X_train)} прикладах, позитивних: {np.sum(y_train)}")

        try:
            epochs = int(self.epochs_var.get())
        except ValueError:
            epochs = 300
        epochs = max(20, min(epochs, 2000))
        print(f"Використовую max_iter={epochs} для MLPClassifier")

        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.05,
            max_iter=epochs,
            random_state=42,
            early_stopping=False,
            n_iter_no_change=20,
            tol=1e-4,
            verbose=False
        )
        model.fit(X_train, y_train)

        real_liked_data = [raw_data[i] for i in user_selected_indices]
        if real_liked_data:
            avg_energy = np.mean([s['energy'] for s in real_liked_data])
            avg_dance = np.mean([s['danceability'] for s in real_liked_data])
            avg_valence = np.mean([s['valence'] for s in real_liked_data])
            avg_bpm = np.mean([s['bpm'] for s in real_liked_data])
            all_genres = [s['genre'] for s in real_liked_data]
            top_genre = max(set(all_genres), key=all_genres.count)
        else:
            avg_energy, avg_dance, avg_valence, avg_bpm = 0.5, 0.5, 0.5, 0.5
            top_genre = ""

        user_profile = np.mean(X[liked_indices], axis=0)
        user_vector = user_profile.reshape(1, -1)

        genre_counts = {}
        for idx in liked_indices:
            genre = raw_data[idx]['genre']
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
        total_liked = max(1, sum(genre_counts.values()))

        recs = []
        for i in range(len(X)):
            if i in liked_set:
                continue

            candidate_vector = X[i]
            candidate_norm = np.linalg.norm(candidate_vector)
            user_norm = np.linalg.norm(user_profile)
            cosine = 0.0 if candidate_norm < 1e-12 or user_norm < 1e-12 else float(np.dot(candidate_vector, user_profile) / (candidate_norm * user_norm))

            liked_similarities = []
            for liked_idx in liked_indices:
                liked_vec = X[liked_idx]
                liked_norm = np.linalg.norm(liked_vec)
                if liked_norm < 1e-12:
                    continue
                liked_similarities.append(float(np.dot(candidate_vector, liked_vec) / (candidate_norm * liked_norm)))
            liked_similarity = float(np.mean(liked_similarities)) if liked_similarities else 0.0

            feature_distance = float(np.linalg.norm(candidate_vector - user_profile))
            feature_similarity = 1.0 / (1.0 + feature_distance)
            genre_affinity = genre_counts.get(raw_data[i]['genre'], 0) / total_liked
            genre_bonus = 1.0 if raw_data[i]['genre'] == top_genre else 0.0

            try:
                mlp_score = float(model.predict_proba(np.atleast_2d(X[i]))[0, 1])
            except Exception:
                mlp_score = 0.5

            energy_pref = 1.0 - abs(raw_data[i]['energy'] - avg_energy)
            dance_pref = 1.0 - abs(raw_data[i]['danceability'] - avg_dance)
            valence_pref = 1.0 - abs(raw_data[i]['valence'] - avg_valence)
            bpm_pref = 1.0 - abs(raw_data[i]['bpm'] - avg_bpm)
            style_signal = 0.35 * energy_pref + 0.25 * dance_pref + 0.20 * valence_pref + 0.20 * bpm_pref

            combined_score = (
                0.34 * cosine +
                0.20 * liked_similarity +
                0.16 * feature_similarity +
                0.12 * mlp_score +
                0.04 * genre_affinity +
                0.02 * genre_bonus +
                0.04 * style_signal
            )

            recs.append((i, combined_score))

        recs.sort(key=lambda item: item[1], reverse=True)

        display_recs = []
        displayed_genres = {}
        for item in recs:
            genre = raw_data[item[0]]['genre']
            if displayed_genres.get(genre, 0) >= 4:
                continue
            display_recs.append(item)
            displayed_genres[genre] = displayed_genres.get(genre, 0) + 1
            if len(display_recs) == 20:
                break

        if len(display_recs) < min(20, len(recs)):
            displayed_ids = {item[0] for item in display_recs}
            for item in recs:
                if item[0] in displayed_ids:
                    continue
                display_recs.append(item)
                if len(display_recs) == 20:
                    break

        raw_scores = np.array([item[1] for item in recs], dtype=float)
        score_min = raw_scores.min() if len(raw_scores) else 0.0
        score_max = raw_scores.max() if len(raw_scores) else 0.0
        score_span = max(score_max - score_min, 1e-9)

        if recs:
            top_score = recs[0][1]
            top_10_avg = float(np.mean([item[1] for item in recs[:10]])) if len(recs) >= 10 else float(np.mean([item[1] for item in recs]))
            print(f"RECOMMENDATION: top1_match={top_score * 100.0:.1f}%, top10_avg={top_10_avg * 100.0:.1f}%, candidates={len(recs)}")

        for item in self.tree.get_children():
            self.tree.delete(item)

        top_summary_lines = []
        for rank, (idx, score) in enumerate(display_recs[:5], start=1):
            song = raw_data[idx]
            relative_score = (score - score_min) / score_span
            match = 55.0 + 37.0 * relative_score
            if rank > 1:
                match = max(20.0, match - (rank - 1) * 1.5)
            top_summary_lines.append(f"{rank}) {song['artist']} - {song['title']} ({match:.1f}%)")

        if top_summary_lines:
            print(f"RECOMMENDATION: Top-5: {' | '.join(top_summary_lines)}")

        for rank, (idx, score) in enumerate(display_recs[:20], start=1):
            song = raw_data[idx]
            relative_score = (score - score_min) / score_span
            match = 55.0 + 37.0 * relative_score
            if rank > 1:
                match = max(20.0, match - (rank - 1) * 1.5)
            bar = self.make_progress_bar(match)

            if match >= 85:
                info_str = "🔥 супер збіг"
                score_tag = "high"
            elif match >= 70:
                info_str = "✅ схоже"
                score_tag = "medium"
            elif match >= 55:
                info_str = "🤝 близько"
                score_tag = "medium"
            else:
                info_str = "❓ може сподобатися"
                score_tag = "low"

            reasons = {}
            if song['genre'] == top_genre:
                reasons["Жанр"] = 0.0
            reasons["Енергія"] = abs(song['energy'] - avg_energy)
            reasons["Танцювальність"] = abs(song['danceability'] - avg_dance)
            reasons["Настрій"] = abs(song['valence'] - avg_valence)
            reasons["Темп"] = abs(song['bpm'] - avg_bpm)
            best_reason = min(reasons, key=reasons.get)
            reason_str = f"Жанр: {song['genre']}" if best_reason == "Жанр" else f"Схожість: {best_reason}"

            self.tree.insert("", "end", tags=(score_tag,), values=(
                f"{song['artist']} – {song['title']}",
                f"{match:.1f}%",
                bar,
                info_str,
                reason_str
            ))

        self.show_brain_map(user_selected_indices, user_vector)

if __name__=="__main__":
    enable_windows_dpi_awareness()
    root = tk.Tk()
    app = MusicRecommenderApp(root)
    root.mainloop()
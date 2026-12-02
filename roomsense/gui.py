"""Windows desktop viewer for the local RoomSense pipeline."""

import json
import os
import subprocess
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

from .annotated import annotated_path
from .output import validate

ROOT = Path(__file__).resolve().parents[1]
NAV, PAPER, INK, MUTED, ACCENT = "#162c36", "#f3f6f5", "#132f38", "#435e66", "#006b5c"
LABELS = {
    "standing": "Đứng", "sitting": "Ngồi", "walking": "Đi lại", "lying": "Nằm",
    "unknown": "Chưa rõ", "not_visible": "Bị che / quá nhỏ",
    "short_sleeve": "Cộc tay", "long_sleeve": "Dài tay", "sleeveless": "Sát nách",
    "long_pants": "Quần dài", "shorts": "Quần ngắn", "skirt_dress": "Váy",
    "shoes": "Giày", "sandals_slippers": "Dép", "barefoot_socks": "Chân trần / tất",
}
WARNINGS = {
    "lost_track_at_snapshot": "Có người vừa mất dấu tại khung đại diện",
    "snapshot_count_mismatch": "Số người tại khung đại diện lệch với mức peak",
    "window_shorter_than_min_hold": "Video ngắn hơn thời gian giữ peak",
    "low_light": "Ánh sáng yếu", "missing_frames": "Thiếu khung hình",
}


def preview(path, seconds=0., people=()):
    import av
    from PIL import ImageDraw

    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        stream.codec_context.thread_count = 2
        first = next(movie.decode(stream))
        frame = first
        if seconds > 0:
            target = (first.time or 0.) + seconds
            movie.seek(int(target / stream.time_base), stream=stream)
            for frame in movie.decode(stream):
                if frame.time is not None and frame.time >= target - 1e-5:
                    break
        image = frame.to_image()
    w, h = image.size
    image.thumbnail((1000, 560))
    draw = ImageDraw.Draw(image)
    for person in people:
        x1, y1, x2, y2 = person["bbox_xyxy"]
        box = (x1*image.width/w, y1*image.height/h, x2*image.width/w, y2*image.height/h)
        draw.rectangle(box, outline="#5affc9", width=2)
        draw.text((box[0]+2, box[1]+2), str(person["person_id"]), fill="white", stroke_width=2, stroke_fill=NAV)
    return image


class Studio:
    def __init__(self, root):
        self.root = root
        root.title("RoomSense · Phân tích video")
        root.geometry("1120x800")
        root.minsize(840, 650)
        root.configure(bg=PAPER)
        self.source: Path | None = None
        self.result: Path | None = None
        self.video_result: Path | None = None
        self.job: subprocess.Popen | None = None
        self.picture = None
        self.photo = None
        self.run_dir: Path | None = None
        self.log = None
        self.video_name = tk.StringVar(value="Chưa chọn video")
        self.status = tk.StringVar(value="Chọn video để bắt đầu.")
        self.metrics = [tk.StringVar(value="—") for _ in range(3)]
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=28, background="white", fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), padding=5)
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 8))
        style.configure("Go.TButton", background=ACCENT, foreground="white", font=("Segoe UI", 11, "bold"))
        style.map("Go.TButton", background=[("disabled", "#52666c"), ("active", "#005348")])

        side = tk.Frame(root, bg=NAV, padx=18, pady=22, width=226)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="RoomSense", bg=NAV, fg="white", font=("Segoe UI", 22, "bold")).pack(anchor="w")
        tk.Label(side, text="Nguồn video", bg=NAV, fg="#c1d7d4", font=("Segoe UI", 11)).pack(anchor="w", pady=(30, 6))
        self.choose = ttk.Button(side, text="Chọn video…", command=self.browse)
        self.choose.pack(fill="x")
        self.examples = []
        clips = sorted((ROOT/"video_test").glob("*.mp4"))
        if clips:
            tk.Label(side, text="Video thử nghiệm", bg=NAV, fg="#c1d7d4", font=("Segoe UI", 11)).pack(anchor="w", pady=(22, 4))
        for path in clips:
            button = ttk.Button(side, text=path.name, command=lambda p=path: self.select(p))
            button.pack(fill="x", pady=2)
            self.examples.append(button)
        self.go = ttk.Button(side, text="Phân tích video", style="Go.TButton", command=self.start)
        self.go.pack(side="bottom", fill="x")
        self.go.state(["disabled"])

        main = tk.Frame(root, bg=PAPER, padx=20, pady=14)
        main.pack(fill="both", expand=True)
        tk.Label(main, text="Phân tích video", bg=PAPER, fg=INK, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(main, textvariable=self.video_name, bg=PAPER, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(0,8))
        self.canvas = tk.Canvas(main, background="#12212a", highlightthickness=0, height=210)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.paint())
        cards = tk.Frame(main, bg=PAPER)
        cards.pack(fill="x", pady=10)
        for i, (title, var) in enumerate(zip(("Số người tại peak", "Khung đại diện", "Số mẫu xử lý"), self.metrics)):
            cards.columnconfigure(i, weight=1, uniform="card")
            card = tk.Frame(cards, bg="white", padx=10, pady=4)
            card.grid(row=0, column=i, sticky="ew", padx=(0,5))
            tk.Label(card, text=title, bg="white", fg=MUTED, font=("Segoe UI",10)).pack(anchor="w")
            tk.Label(card, textvariable=var, bg="white", fg=INK, font=("Segoe UI",16,"bold")).pack(anchor="w")
        bar = tk.Frame(main,bg=PAPER)
        bar.pack(fill="x")
        tk.Label(bar, text="Người tại khung đại diện", bg=PAPER, fg=INK, font=("Segoe UI",12,"bold")).pack(side="left")
        self.open_video = ttk.Button(bar, text="Mở video đã đánh dấu", command=self.play)
        self.open_result = ttk.Button(bar, text="Mở thư mục kết quả", command=self.reveal)
        self.open_result.pack(side="right")
        self.open_video.pack(side="right", padx=(0, 8))
        self.open_result.state(["disabled"])
        self.open_video.state(["disabled"])
        frame = tk.Frame(main)
        frame.pack(fill="x", pady=5)
        cols = ("ID", "Tư thế", "Áo", "Quần / váy", "Giày dép")
        self.table = ttk.Treeview(frame, columns=cols, show="headings", height=5)
        scroll = ttk.Scrollbar(frame, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="x", expand=True)
        for c in cols:
            self.table.heading(c, text=c, anchor="w")
            self.table.column(c, width=35 if c=="ID" else 92, minwidth=32, anchor="w")
        self.progress = ttk.Progressbar(main, mode="indeterminate")
        self.progress.pack(fill="x")
        tk.Label(main, textvariable=self.status, bg=PAPER, fg=MUTED, anchor="w", wraplength=560, justify="left").pack(fill="x", pady=(5,0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        if clips:
            self.select(clips[0])

    def paint(self):
        from PIL import ImageTk
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.picture is None:
            self.canvas.create_text(w/2,h/2,text="Xem trước video",fill="white",font=("Segoe UI",12))
        elif min(w,h)>1:
            image = self.picture.copy()
            image.thumbnail((w,h))
            self.photo = ImageTk.PhotoImage(image)
            self.canvas.create_image(w/2,h/2,image=self.photo)

    def browse(self):
        path = filedialog.askopenfilename(title="Chọn video", filetypes=[("Video","*.mp4 *.mkv *.mov *.avi *.webm"),("Tất cả","*.*")])
        if path:
            self.select(Path(path))

    def select(self, path):
        self.source, self.result, self.video_result, self.picture = path, None, None, None
        self.video_name.set(path.name)
        self.table.delete(*self.table.get_children())
        for var in self.metrics:
            var.set("—")
        self.open_result.state(["disabled"])
        self.open_video.state(["disabled"])
        self.go.state(["!disabled"])
        try:
            self.picture = preview(path)
            self.status.set("Sẵn sàng phân tích.")
        except Exception as exc:
            self.status.set(f"Không đọc được video. {exc}")
            self.go.state(["disabled"])
        self.paint()

    def start(self):
        if self.job or not self.source:
            return
        self.run_dir = ROOT/"out"/"studio"/uuid4().hex
        try:
            self.run_dir.mkdir(parents=True)
            self.log = (self.run_dir/"analysis.log").open("w", encoding="utf-8")
            self.job = subprocess.Popen([sys.executable, "-s", "-u", "-m", "roomsense", str(self.source),
                                        "--out", str(self.run_dir)], cwd=ROOT, stdout=self.log,
                                       stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            if self.log:
                self.log.close()
            self.status.set(str(exc))
            return
        for button in [self.go, self.choose, *self.examples]:
            button.state(["disabled"])
        self.status.set("Đang nạp mô hình và phân tích video…")
        self.progress.start(18)
        self.root.after(250,self.poll)

    def poll(self):
        assert self.job and self.run_dir and self.source and self.log
        code = self.job.poll()
        if code is None:
            self.root.after(250,self.poll)
            return
        self.job = None
        self.log.close()
        self.progress.stop()
        for button in [self.go, self.choose, *self.examples]:
            button.state(["!disabled"])
        try:
            if code:
                raise RuntimeError(f"Xem nhật ký tại {self.log.name}")
            paths = list((self.run_dir/self.source.stem).glob("*.json"))
            if len(paths) != 1:
                raise ValueError("Thiếu tệp kết quả cho video.")
            self.display(paths[0])
        except Exception as exc:
            self.status.set(f"Phân tích thất bại. {exc}")

    def display(self,path):
        assert self.source is not None
        video = annotated_path(path.parent, self.source)
        if not video.is_file():
            raise ValueError("Thiếu video đã đánh dấu.")
        doc = json.loads(path.read_text(encoding="utf-8"))
        validate(doc)
        window, occ = doc["window"], doc["occupancy"]
        snap = occ["snapshot_time"]
        secs = (datetime.fromisoformat(snap)-datetime.fromisoformat(window["start"])).total_seconds() if snap else 0.
        for var,value in zip(self.metrics,(str(occ["peak_count"]),f"{secs:.2f} s" if snap else "—",str(window["frames_processed"]))):
            var.set(value)
        self.table.delete(*self.table.get_children())
        for person in doc["people"]:
            labels = [person["pose"]["label"], *(person["clothing"][g]["label"] for g in ("upper","lower","footwear"))]
            self.table.insert("", "end", values=[person["person_id"], *(LABELS.get(v,v) for v in labels)])
        self.result = path
        self.video_result = video
        self.open_result.state(["!disabled"])
        self.open_video.state(["!disabled"])
        warnings = [WARNINGS.get(v,v) for v in doc["quality"]["warnings"]]
        saved = "Đã lưu JSON và video MP4."
        self.status.set(" ".join([saved, *warnings]))
        try:
            self.picture = preview(self.source,secs,doc["people"])
        except Exception as exc:
            self.picture = None
            self.status.set(f"{saved} Không đọc được khung đại diện. {exc}")
        self.paint()

    def play(self):
        if self.video_result:
            try:
                os.startfile(self.video_result)
            except OSError as exc:
                self.status.set(f"Không mở được video đã đánh dấu. {exc}")

    def reveal(self):
        if self.result:
            os.startfile(self.result.parent)

    def close(self):
        if self.job and self.job.poll() is None:
            if not messagebox.askyesno("Đang phân tích","Dừng lượt phân tích và đóng RoomSense?"):
                return
            self.job.kill()
            self.job.wait()
        if self.log:
            self.log.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    Studio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
